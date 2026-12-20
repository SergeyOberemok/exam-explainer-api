---
name: keyword-highlighter
description: Use when the user wants a question's keywords highlighted, re-highlighted or checked, in the game or in the study vault's notes (../claude-exam-questions), after new questions were ingested, or when the `highlights` step's report shows missing, outdated, generic or one-place keywords. The keywords are one list of phrases per question, picked by the pipeline's `highlights` step (ICA Sonnet, sees the key) from the question as a whole and the vault's problem hubs, stored in MongoDB, served by the game (before answering only the ones that add context, all of them after) and written into the notes as `==highlight==` by `scripts/apply_highlights.py`. Claude pilots and audits with the claude-exam-vault MCP server; it never hand-edits `==` marks in notes, which the next re-render would drop.
---

# Keyword highlighter

> **Switched off since 2026-12-20** (`PIPELINE_DISABLED_STEPS`, default `highlights`; `.claude/rules/highlights.md`): no job runs the step, its routes answer 409 `step_disabled` and the game shows no keywords. Run this skill only after the user turns the step back on (`PIPELINE_DISABLED_STEPS=` in `.env`, restart the API). Later that day the stored phrases were removed too (`scripts/prune_step_data.py`, backup kept), so turning it back on means a full highlights backfill, and the resolution and play-out it reads are off as well.

A question's **keywords** are the few phrases that tie its decisive fact (the defect,
constraint, observed state or value the correct answer turns on) to what resolves it (the
mechanism or setting in the explanation, feedback, resolution or correct answer). They are
stored once, as a plain list of strings, and every reader finds them in its own text by
one matching rule: the game in what it shows, the vault in the notes.

- **Picked by** the pipeline step `highlights` (`src/claude_exam/api/pipeline/highlights.py`):
  one ICA call per question that reads the question as a whole (scenario, stem, briefing,
  answers with the key, feedback, explanation, resolution, play-out, analogy payoff, the
  wrong answers' misconceptions) plus what the vault found: the problem hubs'
  `### What sets each one apart` lines (`problems.synthesis`, by the note's title). A code
  gate checks every reply.
- **Stored** on `question_decomposition` (`highlights.phrases`), composed into the game
  document's `key.highlights`.
- **Game**: `GET /v2/game/rounds/{round_id}/highlights/{question_id}` → `{question_id,
  phrases, scope}` at any time, the game deciding when to show them. Before the round
  scored the question `scope` is `context`: only phrases the card already shows that
  mark no answer card (never the answer); after, `full`. The client highlights every
  match in what it shows.
- **Vault**: `export_raw.py` writes `game.highlights`; `apply_highlights.py` wraps every
  match in the note in `==...==`; `new_from_raw.py` / `import_raw.py` render them too, so
  a re-render keeps them.

**The matching rule** (`highlights.find_spans`, mirrored in `scripts/qlib.py`, the
`GameHighlights` docstring for Unity): case-insensitive; a phrase's words match with any
whitespace between them; a match starts and ends at a word boundary; longer phrases
first; a match overlapping one already taken is skipped.

## When to run this

- After an ingest (the `full` job already runs the step; check the report), or when the
  user asks to (re)highlight questions.
- When `pipeline_report.py` lists highlights missing or outdated (a changed briefing,
  resolution, play-out, objectives, hub synthesis or vault title outdates them), generic
  keywords, or many keyword warnings.
- After `problem-linker` / `duplicate-patterns` rewrote hubs' "What sets each one
  apart" (that outdates the questions they name).

## Step 1: health and state

```
uv run python scripts/ica_health.py          # or GET /ica/health; stop if not ok
uv run python scripts/pipeline_report.py     # "highlights" row, "questions with keywords"
```

## Step 2: pilot (Claude, on a varied sample)

Pick 15-20 questions that differ, with the vault MCP rather than by hand:
`catalog` for kinds and chapters, `distances --by problem` or `groups` for a spread over
hubs. Include single answers, multi-select ("Select TWO"), developer questions (no
chapter, feedback split from the explanation) and questions with an analogy. Then:

```
PYTHONIOENCODING=utf-8 uv run python scripts/run_pipeline.py ID --stages highlights --dry-run --show --out FILE
```

`--show` prints the hub contrast the step read and, per phrase, every text it occurs in.
Read each list as a learner would after answering:

- Does one phrase sit in the question (or briefing) **and** in the explanation or
  resolution? That is the link the highlight exists for.
- Is the decisive fact the hub's contrast names among them?
- Generic topic words ("agent", "Claude Code", "tool") are noise unless the question
  turns on them; so are phrases that occur in one text only (the warnings).

Fix what the pilot shows in the prompt or gate of `highlights.py` (bump `CODE_VERSION`
only when the gate or parsing changes what is stored from the same reply) and dry-run the
pilot again. Do not edit the stored phrases by hand.

## Step 3: bulk (ICA Sonnet)

```
POST /examination/highlights/backfill?limit=50        # mode highlights = highlights, compose
GET  /examination/jobs/{job_id}
```

Read that batch (`pipeline_report.py`, plus `run_pipeline.py ID --stages highlights --show`
without `--dry-run` reads the stored ones), then run the backfill without `limit`. A
failed question holds nothing up (the step is optional); retry it with
`POST /examination/{id}/highlights`.

## Step 4: audit with the vault (Claude)

- **Generic keywords**: `pipeline_report.py` lists keywords shared by 5 or more
  questions. For each, decide with `search` (text mode) whether the phrase is the
  decisive fact of those questions or only their topic; redo the noisy ones after a
  prompt fix.
- **Consistency across a hub**: for a hub with 3+ questions, read its questions' phrases
  side by side (`get_raw` → `game.highlights` after the export, or the report) with
  `similar` siblings: the same concept should be marked in the same words, and each
  question's contrast phrase should differ from its siblings'.
- Redo outliers with `POST /examination/{id}/highlights` (or a backfill after a prompt
  change). Never hand-edit stored phrases or note markup.

## Step 5: export to the vault

```
uv run python scripts/export_raw.py
python -I scripts/apply_highlights.py --dry-run     # CHANGE lines; WORDING means a bug
python -I scripts/apply_highlights.py
python -I scripts/apply_highlights.py --check       # exits 0: every note up to date
uv run --extra rag python -m claude_exam.rag index  # re-chunks, embeds nothing
```

`apply_highlights.py` only adds and removes `==` marks, in the note's text: never the
frontmatter, headings, callout titles, fenced blocks (Mermaid's `==>` included), inline
code, `**bold**` labels, links, References or Notes. It refuses a note whose words would
change (`WORDING`). The search index drops the marks, so highlighting changes no chunk.

## Verification

- `pipeline_report.py`: the `highlights` row current for the questions run, the keyword
  warnings read.
- `apply_highlights.py --check` exits 0, and a second run reports `changed=0`.
- `index_status` (MCP) or `rag status`: nothing pending after the index run.
- In the game: an answered question's `GET .../highlights/{question_id}` returns all its
  phrases (`scope` `full`), and before answering the context ones only (`context`).
