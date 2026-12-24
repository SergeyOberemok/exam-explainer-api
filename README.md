# Exam Explainer API

A FastAPI backend for a Claude certification exam question bank, plus the Obsidian vault (study cards and roadmap) it grew out of. It:

- stores practice-exam questions in MongoDB and serves them through study routes (with answer key) and a game API (`/v2/game`, no answer key until answered) for a Unity client;
- turns an uploaded exam file into playable questions through an IBM Consulting Advantage (ICA) pipeline: learning objectives, a decomposition, its visual entities, background facts, analogy and briefing, the line that introduces the question, the pre-answer flow and the steps of each answer, composed into one game document per question;
- builds an Obsidian study vault from the database, with a search index (local embeddings) and an MCP server over it.

See [CLAUDE.md](CLAUDE.md) for the rules that hold everywhere and `.claude/rules/` for the design of each part.

## Requirements

- Python 3.13+ and [uv](https://docs.astral.sh/uv/)
- A MongoDB instance (local or Atlas)
- ICA credentials (only for the import pipeline; the API starts and serves the game without them)

## Getting started

```bash
uv sync
cp .env.example .env     # then fill in the values below
uv run fastapi dev       # entrypoint is set in pyproject.toml (claude_exam.api.main:app)
```

The API is then at <http://127.0.0.1:8000>; interactive docs at `/docs`.

> Don't edit `.py` files while a pipeline job runs under `fastapi dev`: the reload kills the job. Resume it with the backfill route.

### Configuration (`.env`)

| Variable | Required | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | yes | MongoDB connection string |
| `LLM_PROVIDER` | no | `ica` (default) or `claude`: Claude Code on this machine with its own login, for your own work while ICA is down. Needs `uv sync --extra claude`; check it with `scripts/claude_health.py`. |
| `ICA_API_KEY` | for the pipeline | ICA API key. Without it and `ICA_URL`, what asks the model answers 503 `llm_not_configured`. |
| `ICA_URL` | for the pipeline | ICA base URL |
| `ICA_ASSISTANT` | no | ICA assistant to use |
| `API_KEY` | no | When set, the study routes (`/questions`, `/examination`, `/ica`, `/v1/search/questions`) require an `X-API-Key` header. The game routes stay open. |
| `PIPELINE_CONCURRENCY` | no | Questions sent to ICA at once (default 3); lower it on rate limits |
| `PIPELINE_DISABLED_STEPS` | no | Optional pipeline steps to switch off (comma list; default none) |
| `VAULT_PATH` | no | Folder of the generated [Obsidian study vault](#obsidian-study-vault-generated-from-the-database) (default `../claude-exam-questions`); read by the vault scripts, not the API |
| `LOG_LEVEL` | no | `INFO` (default), or `DEBUG` to also log full prompts and cut-off replies |
| `LOG_FORMAT` | no | `text` (default) or `json` (one JSON object per line) |

Indexes are created at startup. An index whose options changed is logged, not fatal, and must be dropped by hand.

## API overview

| Prefix | Purpose |
| --- | --- |
| `/v2/game` | Game for the Unity client over composed questions: rounds, batches, answers, 50/50, browsing, story, objectives. Never reveals the answer before it is given. |
| `/v2/search` | The game's search (`/game-questions`, without the answer key). |
| `/v1/search` | Study text search over questions (`/questions`, with the answer key). |
| `/questions`, `/examination`, `/ica` | Study routes, import and pipeline jobs, ICA reference. |
| `/evaluate` | Prompt evaluation: UI at `/evaluate/ui/`, dry-run API behind the API key. |

Errors are `{"detail": "...", "code": "..."}`. Game responses are flat and null-free so Unity's `JsonUtility` can parse them.

## Testing the extraction pipeline (UI)

With the API running, open <http://127.0.0.1:8000/evaluate/ui/> to try a prompt or gate change on one question. Find a question by id or by its text, pick the steps to run, and see each result (steps, parts, entities, icons, decomposition, beat, flow, answer steps, game card, raw JSON). Runs are dry by default: nothing is written to the database unless "save to database" is ticked. If `API_KEY` is set, enter it in the page's key field.

The page is a Svelte 5 + Tailwind v4 app in `frontend/`, built into `src/claude_exam/api/static/evaluate/` (not tracked). Build it once before serving it locally: `cd frontend && npm ci && npm run build`. For live editing run `npm run dev` there (Vite proxies the API on `http://127.0.0.1:8000`, or set `API_URL`). The Docker image builds it in a Node stage.

## Adding questions

Upload a practice-exam JSON file to `POST /examination/import` (use `?dry_run=true` first to see the report: new, duplicates, unplayable, unknown scenarios/sections). The import starts a `full` job: `objectives → decompose → entities → background → background_check → analogy → analogy_payoff → briefing → frame → flow → option_flows → compose`. Re-uploading the same file is safe (duplicates are skipped).

To resume a broken import or apply a changed prompt or catalog, call `POST /examination/pipeline/backfill` (each step's input key notices what changed). The `ingest-exam` Claude Code skill runs this end to end.

Progress report:

```bash
uv run python scripts/pipeline_report.py [DATABASE_URL] [--source FILE] [--check]
```

After changing how the visual entities are derived from a decomposition (`entities.derive_entities`), bump `entities.CODE_VERSION` and rebuild the stored ones without asking the model (`POST /examination/entities/backfill`, mode `entities`).

Other scripts in `scripts/`: `objective_coverage.py`, `story_coverage.py`, `propose_objectives.py`, `propose_scenarios.py`, `load_story_seed.py`, `export_game_icons.py`, `run_pipeline.py`, `reset_db.py`.

### Clearing the local database

`scripts/reset_db.py` empties every collection except `examination` (the imported original questions), so the pipeline starts again from the questions alone: the pipeline records (`question_objectives`, `question_story`, `question_decomposition`, `game_question`), the jobs (`simplification_jobs`) and the game rounds (`game_rounds`). Documents are deleted but indexes are kept, so a running API needs no restart.

```bash
uv run python scripts/reset_db.py                  # dry run: lists what would be emptied
uv run python scripts/reset_db.py --yes            # do it
uv run python scripts/reset_db.py --yes --unhold   # also release questions held for manual processing
```

Options:

- `[DATABASE_URL]`: positional; defaults to `DATABASE_URL` from the environment or `.env`.
- `--keep NAME ...`: also keep these collections.
- `--force`: go on although a job is marked `running` (e.g. left behind by a killed server); otherwise the script refuses.

The story seed lives in `question_story`, so after a reset load it again and rebuild everything:

```bash
uv run python scripts/load_story_seed.py
uv run python scripts/load_campaign.py
# then, with the API running:
curl -X POST "http://127.0.0.1:8000/examination/pipeline/backfill?only_missing=true"
```

To remove the questions too, drop the database in `mongosh` (`use <db>; db.dropDatabase()`) and import the exam file again.

## Telling the story at another company

The game's setting (Copperline) is a theme, one file in `src/claude_exam/api/catalogs/themes/`. To swap it:

```bash
uv run python scripts/write_theme.py --key coffee-shop --brief "A chain of coffee shops with an ordering app"
# read the file it wrote and set each "status" to "approved", then:
uv run python scripts/load_campaign.py --theme coffee-shop
uv run python scripts/load_campaign.py --theme copperline   # and back
```

Questions, links, paths and progress stay as they are. Details: `.claude/rules/story.md`, **Themes**.

## Docker

Only the FastAPI service runs in the container; MongoDB is external.

```
cp .env.docker.example .env.docker   # fill in DATABASE_URL, ICA_API_KEY, ICA_URL
docker compose up --build            # host port 8000
API_PORT=9001 docker compose up      # choose the external port
```

Without compose: `docker build -t claude-exam-api .` then
`docker run -p 9001:8000 --env-file .env.docker claude-exam-api`.

- The container is named `exam-explainer-api` (`container_name` in `docker-compose.yml`), so `docker logs exam-explainer-api` works; compose commands still use the service name `api`. A fixed name allows one container per host: to run a second copy (another port), change the name or remove the line.
- The container always listens on 8000; only the host side of the mapping changes. Settings come from the environment, not from a `.env` file inside the image.
- `DATABASE_URL` must include the database name. `localhost` means the container itself: use `host.docker.internal` for a MongoDB on the host (it must accept connections beyond 127.0.0.1) or a remote/Atlas URI.
- Run a single worker: rate limits, the job lock and background jobs live in process memory. Stopping the container kills a running pipeline job; the next start marks it failed, and `POST /examination/pipeline/backfill?only_missing=true` resumes it.
- Behind Docker port forwarding clients may share one rate-limit bucket (they can appear as the gateway IP); a reverse proxy that sets `X-Forwarded-For` fixes that (`--proxy-headers` is on).

### Setting up the Docker host

On the machine that runs the container (Docker Engine and the Compose plugin installed):

```
git clone <repo> && cd exam-explainer-api
cp .env.docker.example .env.docker   # DATABASE_URL, ICA_API_KEY, ICA_URL; optionally API_KEY, LOG_LEVEL, LOG_FORMAT
docker compose up --build -d         # -d: run in the background; restarts unless stopped
docker compose ps                    # check it is up
curl http://localhost:8000/docs      # or the API_PORT you chose
```

To update: `git pull && docker compose up --build -d`. Recreating the container empties its logs (see below).

### Reading the logs

The app writes its logs to stdout only (no log file, no log endpoint: logs contain question text). Every line carries `job_id`, `question_id`, `stage` and `attempt` (the try number):

```
2026-11-30 10:12:03 WARNING claude_exam.api.pipeline.batch [job_id=… question_id=… stage=decompose attempt=1] step decompose failed: …
```

On the Docker host:

```bash
docker compose logs api --since 30m                      # recent lines
docker compose logs api --since 30m | grep job_id=<id>   # one job (with LOG_FORMAT=json grep '"job_id": "<id>"')
docker compose logs -f api                               # follow
docker logs exam-explainer-api --since 30m               # same, by container name
```

From another machine over SSH (once, then use `--context remote` on any docker command; needs the Docker CLI locally and SSH key access to the host):

```bash
docker context create remote --docker host=ssh://USER@HOST
docker --context remote ps                               # the container is named exam-explainer-api
docker --context remote logs exam-explainer-api --since 30m 2>&1 | grep <job_id>
```

Or without a context: `ssh USER@HOST "cd /path/to/exam-explainer-api && docker compose logs api --since 30m"`.

Logs are rotated by `docker-compose.yml` (`json-file`, 10 MB x 5 files). Recreating the container (`up --build`) drops them; what survives a redeploy is the job record: `GET /examination/jobs/{job_id}` (`errors[]`, with the stage, status and the model's reply). For a prompt-level look set `LOG_LEVEL=DEBUG` in `.env.docker` and run `docker compose up -d` again.

## Tests

```bash
uv run pytest
```

- `uv run pytest -n 8` runs them in parallel. `uv run ruff check` and `uv run ruff format` keep the style.
- `tests/test_architecture.py` checks which package may import which. Before and after a refactoring of the pipeline, `scripts/check_step_keys.py` (`--save FILE`, `--compare FILE`) shows whether any stored result would be outdated.
- Most tests use in-memory fakes and need no database.
- `tests/test_game_mongo.py` and the pipeline tests against a real MongoDB are opt-in: `TEST_MONGO_URL=mongodb://127.0.0.1:27017 uv run pytest`.
- After an intended contract change: `UPDATE_CONTRACT=1 uv run pytest tests/test_contract.py`, then commit both this repo and `../exam-cards-game`.

## Obsidian study vault (generated from the database)

The database can be turned into an Obsidian vault that works as a wiki about the questions, their learning objectives, the misconceptions behind wrong answers and the game story. It follows the pattern in [docs/llm-wiki.md](docs/llm-wiki.md). The vault is a folder of its own: `VAULT_PATH` when set, else the sibling `../claude-exam-questions`.

| Layer | Contents | Written by |
| --- | --- | --- |
| Raw sources | `raw/<question_id>.json`, `raw/_catalog.json` | `export_raw.py`. Never edit. |
| Wiki: facts | `Questions/`, `Wiki/Story`, `Wiki/Chapters`, `Wiki/Objectives`, `Wiki/Misconceptions.md`, `index.md` | the scripts |
| Wiki: synthesis | `## Synthesis` sections, `Wiki/Synthesis/` | Claude |
| Schema | the vault's `CLAUDE.md` | copied from `scripts/vault_skeleton/`, then yours to edit |

### Generate it

Run these from this repository. `export_raw.py` reads MongoDB (read-only) using `DATABASE_URL` from the environment or `.env`, or the URL given as its first argument. The other scripts need only Python.

```bash
python -I scripts/init_vault.py         # 1. create the vault folder and its template (safe to repeat)
uv run python scripts/export_raw.py     # 2. MongoDB -> raw/*.json
python -I scripts/new_from_raw.py       # 3. one note per new question under Questions/
python -I scripts/build_wiki.py         # 4. chapter, objective, story, misconception and index pages
```

Then in Obsidian choose **Open folder as vault** and pick the vault folder (`claude-exam-questions` by default). Start at `index.md`; `Wiki/Questions.base` has table views over the questions (needs the Bases core plugin).

Only questions the pipeline has processed have objectives, a story and a play-through; run the ingest or a backfill first (see [Adding questions](#adding-questions)). Questions held for manual processing are not exported unless you pass `--include-held` to `export_raw.py`.

### Choose another folder

Set `VAULT_PATH`, in `.env` or in the environment, and run the same commands:

```bash
VAULT_PATH=D:/vaults/exam
```

- An environment variable wins over `.env`. For one PowerShell session: `$env:VAULT_PATH = "D:/vaults/exam"`.
- A relative path is taken from this repository's folder. An empty value means the default.
- A folder given to a script wins over both: `python -I scripts/build_wiki.py D:/vaults/exam` (`export_raw.py` takes `--out D:/vaults/exam/raw`).

### Let Claude write the synthesis

The scripts produce the facts only. Open Claude Code in the vault folder, where its `CLAUDE.md` describes the workflows, and ask:

- **Ingest:** "ingest the new questions". Claude gives the new notes better titles, re-runs the scripts, updates the synthesis and appends to `log.md`.
- **Query:** any question about the material. Claude starts from `index.md`, answers with links, and can file a good answer under `Wiki/Synthesis/`.
- **Lint:** "health-check the wiki". Claude reports orphan pages, gaps and claims that no longer hold.

### Update it after new questions

Repeat steps 2-4, then ask Claude to ingest. All the scripts can be run again:

- `export_raw.py` rewrites only changed files. `--clean` also deletes the files of questions no longer exported (not together with `--section`, `--source` or `--limit`).
- `new_from_raw.py` creates notes only for new question ids and never overwrites one.
- `build_wiki.py` rewrites only the text between the `generated` markers, so the synthesis stays.
- Existing notes do not follow changed data by themselves: `python -I scripts/import_raw.py` re-renders them. It keeps titles, tags and ratings, and skips notes that are reviewed or have your Notes unless you pass `--force`, which keeps both.
- `init_vault.py` never overwrites, so copy a changed template or `CLAUDE.md` into an existing vault by hand.

`new_from_raw.py`, `build_wiki.py` and `import_raw.py` accept `--dry-run` to preview. All options are in [scripts/README_vault.md](scripts/README_vault.md).

## The older in-repo vault

- `Questions/<Topic>/<Title>.md`: Q&A cards (format in `.claude/rules/vault-export.md`); `Templates/` holds the card template.
- `public/roadmap.yaml` is the study roadmap. Regenerate the `roadmap/` notes with `uv run python -m claude_exam.roadmap_gen` (this wipes and rewrites `roadmap/`).
- Claude Code skills in `.claude/skills/`: `ingest-exam`, `problem-linker`, `duplicate-patterns`, `capability-map`, `entity-linker`, `relation-linker`, `question-links`, `vault-distances`.

## The vault MCP server

`.mcp.json` registers `claude-exam-vault`, an MCP server over the study vault and its search index, and a read-only `mongodb-local` server that reads `DATABASE_URL` from `.env` (needs Node/`npx`).

- **Starting it:** `uv run --extra rag python -m claude_exam.mcp_server [--allow-writes]`. It needs Ollama for meaning search; without it, searches fall back to keywords.
- **Tools:** `search`, `similar`, `groups`, `distances`, `graph`, `route`, `get_note`, `get_raw`, `catalog` and `index_status`. With `--allow-writes` it adds `update_note` (rating, status, a dated note on a question note) and `reindex`.
- **Who starts it:**
  - The vault's `.mcp.json` (from `scripts/vault_skeleton/`) starts it with `--allow-writes`.
  - This repo and `../exam-cards-game` start it read-only: those servers never write the index, they only report when it is behind.
- **Enabling it:** if Claude Code lists it as disabled, turn it on in `/mcp`. The project's `.claude/settings.local.json` may list it under `disabledMcpjsonServers`.

## Project layout

```
src/claude_exam/
  api/          FastAPI app, one package per feature; each imports only from those above it
    core/         settings, errors, database access, logging, security
    catalogs/     closed lists: objectives, chapters, icons, patterns, themes
    llm/          the model provider
    questions/    the question bank
    content/      what a question says, as pure functions: key-free view, leak rules, entity icons
    findings/     what the vault pushes: problems, tags, capability map, relations
    game/         /v2/game
    pipeline/     jobs and steps/, one module per step
    ingest/       uploading an exam file
    evaluation/   the prompt evaluation page
  knowledge/    the knowledge graph, routes and campaigns
  cli/          what the scripts share
  rag/, vault_mcp/, mcp_server.py    vault search index and its MCP server
  roadmap_gen.py, extract.py, ...    roadmap and one-off import helpers
frontend/       the evaluation page (Svelte)
scripts/        reports, loaders and the vault scripts (qlib/: what those share, standard library only)
tests/          pytest suite; contract/ holds pinned responses
data/           story seed, campaigns, reviewed corrections
```
