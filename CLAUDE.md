# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

The API, pipeline and game backend for a Q&A bank for a Claude Code / Claude API certification exam. MongoDB is the source of truth for the questions. The study vault lives in the sibling `../claude-exam-questions` (an Obsidian LLM wiki built from an export of the database; its own `CLAUDE.md` is versioned in `scripts/vault_skeleton/`), and the Unity game in `../exam-cards-game`. A uv-managed Python package, `src/claude_exam`, holds the FastAPI app (`api/`, one package per feature), the knowledge graph (`knowledge/`), what the scripts share (`cli/`), the vault search index (`rag/`) and the `claude-exam-vault` MCP server.

## Where the details are

Each area's reference lives in `.claude/rules/<topic>.md`, which loads when you work on files matching its `paths`. Read the file before changing an area you are not already working in, such as a script that touches pipeline records.

| Area | Rules file |
| --- | --- |
| Vault export, vault scripts, question note format | `vault-export.md` |
| `claude-exam-vault` MCP server and the vault search index (`rag/`) | `vault-mcp-rag.md` |
| Vault findings (problems, capability map, push) | `findings.md` |
| Game API `/v2/game`, rounds, players, the game document | `game-api.md` |
| Pipeline package, model provider, ingest job, input keys, holds | `pipeline.md` |
| Question bank, question kinds, `/v1/search` | `questions.md` |
| Prompt evaluation page (`/evaluate`, `frontend/`) | `evaluate.md` |
| Decomposition, briefing, entities, flow, resolution, leaks | `decomposition-briefing-flow.md` |
| The question in simple words, before and after answering (`explainer`), its grader | `explainer.md` |
| Quality scores of the texts read before answering, the documentation as evidence, the judge | `quality.md` |
| Answer steps, background facts, analogy | `option-flows.md`, `background.md`, `analogy.md` |
| Entity catalog and icons, learning objectives, the story and its themes (swapping the company) | `entity-catalog.md`, `objectives.md`, `story.md` |
| Knowledge graph, memory-palace layer, curated relations, `graph_report.py`, `propose_relations.py` | `knowledge-graph.md` |

## Rules that hold everywhere

- **The game is a wiki with simple tests.** Before answering, it explains what is happening and how the features involved work and why, even when that makes the answer easy to work out: the test is whether the player can put the pieces together. It never says which option is correct, judges an option or advises one, and when it explains a feature only one option uses, it also explains what the competing options rely on. It names the settings the options rely on and says what each does, so the player need not look them up elsewhere. Those texts (`problem`, `fact` and `analogy` of the explainer, `explainer.md`) are written with the key in view and pass a grader (`steps/grade.py`) before they are stored.
- **The key itself is sent only with a scored answer**: the correct index, the verdict per option, what is said of each option, the trap, the rule. The one deliberate exception is the Reveal of a secret crate, paid for with a charge (`game-api.md`); the `pattern/*` tags name a question's shape, not its fix, and by the user's decision the card shows them before answering (`GameCard.patterns`, `catalogs/patterns.py`); the classifier's per-question `options` and `why` never reach the game. The answer key (`key` on the game document: outcomes, resolution, rule, story win/fail, analogy payoff, full highlights) is sent only in an answer result. The study routes (`/questions`, `/examination`, `/ica`, `/v1/search/questions`) do serve the key; keep them apart from the game's.
- **The other pre-answer steps are written without the key in view.** They (decompose, entities, background, analogy setup, briefing, frame, flow, option_flows) build their messages from `KeyFreeQuestion` only, and their output goes through the leak gates in `api/content/leaks.py`. These are code gates, not only prompt rules: a key-free model still solves the question from what it knows. `tests/test_key_free.py` and `tests/test_compose.py` check it with sentinels.
- **Do not edit `.py` files while a pipeline job runs under `fastapi dev`**: the reload kills the job (a backfill with `only_missing` then picks up the rest).
- **The game contract is versioned by prefix.** Game routes exist only under `/v2`; a breaking change goes to a new prefix. Responses are flat, null-free objects with lists wrapped in `items` (Unity's `JsonUtility` can't read a top-level array or null). Game routes stay open (no auth).
- **Questions are never updated or deleted through the API.** The only paths that change the bank are `scripts/correct_questions.py` (reviewed corrections) and `scripts/delete_questions.py` (whole obsolete sources); see `questions.md`. Question text is cleaned through `questions/normalization.py` only: changing what it returns outdates every stored step and the `text_hash` index.
- **The vault is improved first, then pushed.** Titles, tags, problem hubs, the capability map and the entity catalog are curated in the vault and pushed with `scripts/push_findings.py`; there are no write routes for them. Only the vault's own MCP server (`--allow-writes`) writes the search index; the servers this repo and the game start are read-only.
- **Features and layers**: a feature owns its `router.py`, `schemas`, `dependencies.py`, `service.py` and `repository.py` under `api/<feature>/`; routers → services → repositories, and each collection has one repository, the only code touching it. A package imports only from those before it (`ORDER` in `tests/test_architecture.py`): put what two features need into the earlier one, never a cycle. Import from the module; packages re-export nothing. Scripts take the database, the model and their common arguments from `claude_exam/cli/`; the vault scripts (`scripts/qlib/` and those on it) use the standard library only, since they run with `python -I`.
- **No version fields on stored results**: a step is current when its stored input key equals the key of the messages it would send today. Bump a module's `CODE_VERSION` only when its gate or parsing changes what is stored from the same reply (`pipeline.md`).

## Tests

- `uv run pytest` runs the suite over in-memory fakes (`tests/fakes.py`). `TEST_MONGO_URL=mongodb://127.0.0.1:27017` opts in to `tests/test_game_mongo.py` against a real MongoDB. Add `-n 8` to run in parallel. The `rag` tests need `--extra rag`. pytest, Hypothesis and ruff come with the `dev` group; run `uv run ruff check` and `uv run ruff format` before a commit.
- After a refactoring that touches a prompt, a gate or what a step reads: `scripts/check_step_keys.py` (`--save FILE` before, `--compare FILE` after) must show every key unchanged, else stored results are outdated.
- After an intended game contract change: `UPDATE_CONTRACT=1 uv run pytest tests/test_contract.py`. Add `UNITY_CONTRACT=1` to also check or write the Unity copy in `../exam-cards-game/Assets/Tests/EditMode/Contract/` (only when the client follows; then commit both repos).

## Logging

`api/core/logging_config.py`: `configure_logging(level, fmt)` (called by `main.lifespan` and `scripts/run_pipeline.py`) puts one stdout handler on the `claude_exam` logger (`propagate=False`; uvicorn's loggers are untouched). `LOG_LEVEL` (default `INFO`) and `LOG_FORMAT` (`text`, or `json` for one JSON object per line) are in `Settings`. Every line carries `job_id`, `question_id`, `stage` and `attempt` from context variables (`bind(...)`, set per question in `batch.run_simplification_job` and per step and try in `batch._process` / `_with_retry`; each question runs in its own task, so they do not mix). Use `clip()` for any reply or body in a log line.

What is logged, by level: INFO job queued/running/finished (counts, duration), each step stored (seconds), each ICA call (model, format, schema, `max_tokens`, `finish_reason`, prompt/completion/total tokens, seconds), each gate rejection with its faults; WARNING a failed step (code, status, `retryable`, reply length), each retry (try n of N, delay), a cut-off or JSON-less reply, a parser rejection, an ICA non-2xx or timeout, the `json_schema` to `json_object` fallback, stale jobs failed at startup or when a job is read (a job whose process died); DEBUG skipped steps, full user prompts and cut-off replies; ERROR (`logger.exception`) a step or job that raised something other than an `ApiError`. Never log headers, `API_KEY` or `ICA_API_KEY`. The job document still holds the outcome (`errors[]`, with `reply`); the log holds the path to it. **Reading the logs of the Docker container (it runs on another machine).** There is deliberately no log route: a buffer in the process dies with it (the case that matters), `API_KEY` is optional, and logs carry question text. Read them over SSH instead: `docker context create remote --docker host=ssh://USER@HOST` once, then `docker --context remote logs exam-explainer-api --since 30m 2>&1 | grep job_id=<id>`. `docker-compose.yml` rotates them (`json-file`, 10m x 5); recreating the container (`up --build`) drops them, so after a redeploy only the job document (`GET /examination/jobs/{id}`, `errors[]`) is left. If SSH is ever unavailable, the option is a bounded per-question trail pushed with `jobs.record_question` and served by that same route, not a new one; Loki/Alloy only when several services need searchable logs.

Tests: `tests/test_jobs.py` (the logging tests at the end).

## Vault and card skills

The skills in `.claude/skills/` carry their own runbooks. After an upload the order is `ingest-exam` → vault ingest (the vault's `CLAUDE.md`) → `problem-linker` → `duplicate-patterns` → `capability-map` → `entity-linker` → `relation-linker` (relations of new hubs) → `scripts/classify_patterns.py` (the `pattern/*` tags of new questions) → push → export; `vault-distances` measures the groupings. None of them hand-edits question notes.
