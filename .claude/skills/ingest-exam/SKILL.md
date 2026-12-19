---
name: ingest-exam
description: Use when the user wants to add practice-exam questions to the game's question bank, asks to import or upload a practice-exam JSON file, to process, classify, simplify or "adapt to the game" new questions, to resume or check an import job, or to apply a changed prompt or catalog to stored questions. Runs the ingest end to end through the local API (dry run, import, job, report) and says what to do for each kind of finding. Not for looking up or explaining a question (use the `claude-exam-vault` MCP server).
---

# Ingest practice-exam questions

One upload does everything for a new question: learning objectives, its place in the
game's story, its decomposition and what is built on it (visual entities, background
facts, an analogy, the briefing), the story line shown before it (the beat, written
without the key), the flow shown before answering and each answer's steps, the
resolution shown after (with a story consequence and an impact per answer), the
strategies played out (what the player lives through when trying each answer), the
keyword highlights, and last the game document the game serves (`compose`: the
question as briefing, ask, tools, map and outcomes, put together in code, every icon
drawn from the entity catalog). Your job is
to run it, read the report, and fix what the report names. Do not hand-write
records for questions: if the pipeline cannot do something, the fix is a catalog or a
prompt, so the next upload needs no hand work either.

The API must be running (`uv run fastapi dev`, `http://127.0.0.1:8000`). If `API_KEY`
is set in `.env`, add `-H "X-API-Key: <key>"` to every call below.

Do not edit any `.py` file of this repository while a job runs: `fastapi dev` reloads
on a change and the job dies with the process. (Nothing is lost: step 5 resumes it.)

Before an import or a backfill, check that ICA takes the key (one call, no model asked):

```
curl -s http://127.0.0.1:8000/ica/health
```

`"ok": true` (200) means go. A 503 names why in `status`: `key_rejected` (an expired or
unknown `ICA_API_KEY`: the user renews it in `.env` and restarts the API; a new key may
take a few minutes to become active), `rate_limited`, `timeout` / `unreachable`. Every
step of a job fails while the key is rejected, so do not start one.

## 1. Dry run

```
curl -s -X POST "http://127.0.0.1:8000/examination/import?dry_run=true" -F "file=@<path to file>.json"
```

The exam (`kind`: `architect` or `developer`) is taken from the file name when it
contains exactly one of those words; otherwise the upload is refused (400) and you add
`&kind=architect` or `&kind=developer` to this call and to the import below. It is never
guessed from the questions' shape: developer files may carry `SCENARIO:` paragraphs. When
the name and the user disagree, the user's word goes in `kind`. Check `kinds` in the
result says the exam you expect.

Nothing is stored. Read the result before going on:

| Field | Meaning | What to do |
|---|---|---|
| `new` / `duplicates` | Questions that would be stored / that the bank already holds (same text and answers) | Nothing. Uploading a file twice is safe. |
| `unplayable` | Questions the game cannot serve: no valid answer key, or more answers than the game lays out (`game.domain.is_playable`) | Nothing. They are stored for the study routes; the game leaves them out. Tell the user the count. |
| `chapters`, `without_scenario` | New questions per chapter, and how many have no `SCENARIO:` paragraph | Nothing. The story step picks a chapter for those without a paragraph. |
| `unknown_scenarios` | Scenario paragraphs no chapter claims | Step 2 before importing, or import now and do step 2 afterwards. |
| `unknown_sections` | Sections without learning objectives | Step 3, same choice. |

## 2. A new scenario (only when `unknown_scenarios` is not empty)

After the import (the script reads stored questions): `uv run python scripts/propose_scenarios.py`
prints each unclaimed paragraph, its question count, sample questions and a
`ScenarioDef(...)` skeleton. Add a chapter to `src/claude_exam/api/scenario_catalog.py`:
a team of the same company wanting that system, an intro in the company's words, an
empty `cast` (chapters get people only once characters are designed; a cast puts names
into the story, beat and resolution prompts and outdates that chapter's records), and a
`marker` (lower-case words of the paragraph found in no
other). Show the user the new chapter; it is theirs to approve. Other chapters are not
redone.

## 3. A new section (only when `unknown_sections` is not empty)

`uv run python scripts/propose_objectives.py "<section>"` asks the model for objectives
from the section's questions and prints `ObjectiveDef(...)` lines. Add the ones that
hold up to `src/claude_exam/api/objective_catalog.py` and show the user. Changing the
catalog makes the next backfill tag every question again (one call per question).

## 4. Import

```
curl -s -X POST "http://127.0.0.1:8000/examination/import" -F "file=@<path to file>.json"
```

### Manual mode: import now, process question by question

When the user wants the questions stored but processed by hand (one at a time, from the
evaluation page), import with `manual=true` instead:

```
curl -s -X POST "http://127.0.0.1:8000/examination/import?manual=true" -F "file=@<path to file>.json"
```

No job starts (`job_id` is null, `manual` is true). The questions are stored **held**
(`pipeline_mode: "manual"`): the game does not play them and the backfills of step 5
skip them (add `?include_manual=true` to a backfill to take them after all). Then tell
the user to open `http://127.0.0.1:8000/evaluate/ui/`: "Waiting for the pipeline"
lists the held questions with the steps each one needs. Clicking one loads it, "Select
missing steps" ticks them and turns on "save to database", and "Run and save" runs them.
A question is released into the game by itself once no step is missing (the last one
composes its game document, which needs all the others), or by hand with "Release to game"
(`POST /evaluate/questions/<id>/release`; `/hold` holds it again). In manual mode, skip
the job polling below; the report of step 6 counts the held questions.

### The job

It returns `job_id`. Poll `GET /examination/jobs/<job_id>` until `status` is `completed`
or `failed` (about 25 seconds per question with the default three at a time; about a
dozen model calls each, more when a gate asks for a repair; entities, briefing and compose make none). In the job: `succeeded`, `failed`, `stages_failed` (failures per step) and
`errors` (question, step, status, detail).

- 422 errors are the catalog gaps of steps 2 and 3. Fix the catalog, then step 5. A 422
  of the `compose` step says what the question still lacks ("not ready for the game,
  missing: ..."); it follows from an earlier step's failure and goes away with it.
- 502 errors are replies the gates rejected three times (the detail says which rule).
  A few are normal; step 5 tries them again. The same question failing twice is worth
  reading: the rule may be wrong for it, which is a change to `exam_terms.py` or the
  prompt, not a hand-written text.
- 429 errors: lower `PIPELINE_CONCURRENCY` in `.env`, restart the API, then step 5.

## 5. Resume or apply a change

```
curl -s -X POST "http://127.0.0.1:8000/examination/pipeline/backfill"
```

Starts a job for every stored question that lacks a step or has one written from other
inputs (another prompt, catalog, chapter or upstream result: each step stores a key of
the messages it sent, so there is nothing to bump), and runs only those steps. Use it
after a crash, after fixing a catalog, and after changing a prompt.
`{"job_id": null, "total": 0}` means nothing is left. `?source=<file name>` limits it
to one upload; `?limit=N` to a few questions for a trial. Questions held for manual
processing are skipped unless `?include_manual=true` (which also releases each one
whose required steps the job completes).

To add only the play-outs of the strategies to questions that are already resolved,
without redoing anything upstream:

```
curl -s -X POST "http://127.0.0.1:8000/examination/playout/backfill?limit=5"
```

Read a few on `/evaluate/ui/` ("Strategies"), then run it without `limit`. It composes
the game documents itself.

## 6. Report

```
uv run python scripts/pipeline_report.py --source <file name> --check
```

Exit status 0 means done. Otherwise it names what is left:

- **game steps to run**: step 5.
- **not composed for the game, missing ...**: what keeps questions out of the game.
  Usually the steps step 5 runs. "resolution with a consequence per answer" is a
  resolution written before the resolve step wrote consequences; step 5 writes it again.
- **section without objectives / scenario no chapter claims**: steps 3 and 2.
- **wrong strategies that may point at the correct answer** (for reading; does not fail
  `--check`): redo one with `POST /examination/<id>/playout`, or tighten the prompt in
  `playout.py`.
- **pre-answer flows that may point at the correct answer**: the flow shown before
  answering shares clearly more words with the correct answer than with the others.
  Look at one with `uv run python scripts/run_pipeline.py <id> --stages flow --dry-run --mermaid`;
  redo it with `POST /examination/<id>/flow` (then `/resolve`), or, when it repeats,
  tighten the flow prompt in `flow.py` (the next backfill redoes the flows).

To look at or redo one question step by step, use
`uv run python scripts/run_pipeline.py <id> --show --mermaid` (add `--dry-run` to write
nothing, `--stages a,b` for some steps, `--force` to redo current ones). `--show` ends
with the game card the compose step makes (briefing, ask, tools with what they are made
of, outcomes); `--dry-run --stages resolve,compose --show` tries a resolve prompt change
on the card without writing anything.

Then `uv run python scripts/story_coverage.py` and `uv run python scripts/objective_coverage.py`
show how the new questions spread over chapters, stages and objectives.

## Into the study vault (the next turn of the loop)

The ingest is one turn of a loop: import → pipeline → vault → improvement pass → push →
export. Once the job is done, bring the new questions into the study vault
(`../claude-exam-questions`):

1. `uv run python scripts/export_raw.py`: the new questions go into `raw/`. Questions no
   pass has named yet have `title: null`, so they get a title made from the stem.
2. Follow the vault's own `CLAUDE.md`, the **Ingest** workflow: `new_from_raw.py`,
   `build_wiki.py`, then the `problem-linker` skill to put the new questions into problems,
   then the `duplicate-patterns` skill (near-duplicates, recurring wrong beliefs, what sets
   the siblings in a hub apart), then `capability-map` (place new or renamed hubs) and
   `entity-linker` (link the new cards' cast and actions to the entity catalog).
3. The pass ends with `push_findings.py` (dry run first) and `export_raw.py` again. That
   stores the titles, tags and problems (with the hubs' synthesis) in the database, so the next import starts from
   them.

Questions imported with `manual=true` stay held, and `export_raw` skips them until
they are released.

## What to tell the user at the end

How many questions were stored and how many were duplicates; how many have everything;
what is left and whose decision it is (a new chapter or new objectives are theirs to
approve); and how many questions have a game document (served by `/v2/game`).
