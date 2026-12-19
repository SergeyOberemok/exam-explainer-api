---
paths:
  - "src/claude_exam/api/pipeline/objectives.py"
  - "src/claude_exam/api/objective_catalog.py"
  - "scripts/objective_coverage.py"
  - "scripts/propose_objectives.py"
  - "tests/test_objectives.py"
---

## Learning objectives of questions

A separate ICA step (`api/pipeline/objectives.py`) tags each question with learning objectives. It reads the ORIGINAL question with its answer key, feedback and explanation, and writes its own collection, `question_objectives` (one record per `question_id`, unique index; model `QuestionObjectives`): `objectives` (keys, the main one first, at most two more), `level` (`remember`/`understand`/`apply`/`analyze`), `tempting` (indices of the wrong answers that would partly work), `difficulty` (1-3, derived by `objectives.difficulty_of` from `level` and the number of tempting answers; the model's own estimate came out as 2 for nearly every question), `distractors` (one per answer: `null` for a correct answer, else `{misconception, confused_with}`: what a learner who picks it wrongly believes, and the objective that answer would be right for), `input_key`, `ica`.

- **Catalog:** `api/objective_catalog.py` is a closed, hand-approved list `ObjectiveDef(key, section, title, statement)`; `section` is the question section without its `Domain N: ` prefix (`normalize_section`). The model reads `statement`; a client shows `title`. This file is where objectives are enforced: edit it by hand. `scripts/propose_objectives.py "<section>"` asks ICA for a proposal from the section's questions and prints `ObjectiveDef` lines to review; it changes nothing.
- **Gates:** `parse_objectives` rejects (502, retried by a job) an unknown main objective, a bad level, a `tempting` that is no list, a wrong number of distractors, a misconception on a correct answer and a wrong answer without one. The model returns its distractors keyed by answer letter (wrong answers only), because a position in a list proved easy to get wrong; the stored list is still index-aligned. Nothing is repaired with a guess; only an unknown secondary key or `confused_with` is dropped. The main objective may belong to another section than the question's (the source's sections overlap). A question whose section has no objectives, or without an answer key, is 422 and not retried.
- **Outdated:** the section's objectives (keys, sections, statements) are in the tagging prompt, so editing the catalog or the prompt changes the input key of the questions that read it, and the next backfill tags those again (a title change doesn't count).
- **Running it:** `POST /examination/objectives/backfill` (`only_missing=true`, optional `section`, `limit`; job `mode="objectives"`, tracked like the other jobs) and `POST /examination/{id}/objectives` for one question. It is also the first step of the import's `full` job; a question whose section has no objectives fails that step only (the import's dry run lists such sections as `unknown_sections`).
- **Report:** `uv run python scripts/objective_coverage.py [DATABASE_URL] [--min N] [--check]` prints questions per objective by difficulty, sections without objectives, thin objectives, untagged and outdated questions and the most frequent `confused_with` pairs; `--check` exits 1 when something needs work.
- **Game:** `GameCard.objectives` (keys still in the catalog; `[]` when untagged) and `difficulty` (0 when untagged), also top level on the game document for the filters; `GameRoundRequest.objective` keeps only questions tagged with that key (stored in the round's `filters`, so batches keep it); `GET /v2/game/objectives` lists the catalog with served counts. The misconceptions are part of the answer key: compose puts them in `key.outcomes[].misconception`, and only the outcome of the answer given is ever sent. `confused_with` is not sent yet.

Tests: `tests/test_objectives.py`, `tests/test_jobs.py` (job mode, versions, routes), `tests/test_compose.py`, `tests/test_game_v2.py`.
