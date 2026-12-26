---
paths:
  - "src/claude_exam/api/pipeline/quality/**"
  - "src/claude_exam/api/pipeline/steps/needs.py"
  - "src/claude_exam/api/pipeline/steps/measure.py"
  - "src/claude_exam/rag/docs.py"
  - "scripts/quality.py"
  - "scripts/calibrate_judge.py"
  - "evals/explainer_quality/**"
---

## How good the texts read before answering are (`quality/`)

Measures the explainer's `problem` ("What is going on") and `fact` ("What you need to know") in numbers, each verdict with its source. By the user's decision (2026-12-25) this replaces reviews by hand. It rewrites nothing; prompts, the facts catalog and texts change only after the user approved.

- **Evidence** (`rag/docs.py`, `scripts/quality.py docs` and `evidence`): the official pages the questions and `feature_facts.json` cite, saved under the vault's `.rag/docs` and searched by keywords (`NoVectors`: embedding them all takes over an hour). The passages of a question are stored in `question_evidence`; the API reads only those, so it needs no `rag` extra.
- **Sources** (`quality/sources.py`): numbered live by code: `Q` question, `F` feedback, `X` explanation, `C` catalog, `D` documentation. An answer option is no source.
- **`needs`** (step, `question_needs`): the facts a reader must know to judge the options, the parts of the situation, the exact names. It never sees our texts. `evidence_recall` is the share of needed facts that C or D supports: a low one blames the evidence, not the writer.
- **`measure`** (step, `question_quality`): the texts taken apart into claims, each `supported`, `contradicted`, `not_found` or `general` (everyday computing knowledge, not counted; refused for a claim about a product). Code checks that every quote stands in its source and every sentence has a claim, then computes the scores.
- **Judged is what the player sees** (`quality/texts.py`): an old explainer without `problem` is judged on the case's `cause`.
- **The judge** (`quality/judge.py`) is another model than the writer.
- **Limits and fault routing**: `quality/scores.py`, the one place for both. Pass or fail is computed from the stored scores when read, so a changed limit needs no new measurement. By the user's decision (2026-12-26) consistency passes at 0.65 (trouble and goal always told), and `fact_missing` only warns (`WARNINGS`) until the needed facts are stable: agreement 37 of 57, and a list written again can turn the verdict. A stored list stays until the question, its passages or the prompt change, so change that prompt rarely.
- **Names** (`quality/names.py`): of the names the options rely on only those count that a documentation source of the question has (a team's own tool or file does not) and flags; the common tools (`Bash`, `Edit`, ...) never do; an example (`/foldername`, `docs/x.md`) is no invented name. After a change of this check or a formula run `quality.py rescore`: it computes the stored scores again and asks no model.
- **Improvement loop** (`write_explainers.py --failing`, `cli/rewrite_failing.py`): each text that misses a limit is written again with its reasons (`quality/repair.py`), at most twice, measured, and stored only when fewer gates fail, none new, no more vital facts are missing and the pass/fail grader (`grade.py`) still passes it: the scores do not see a sentence that is hard to read; then composed. The first text stays the start of the rewrite, so the good lines stay. `--out` holds every text before and after.
- **Fact drafts** (`evals/explainer_quality/fact_drafts.json`): facts for `feature_facts.json` with the quote of their page and the questions that need them. No step reads them; they go into the catalog only after the user approved, and then outdate the explainers they name. Each name may stand in one entry only. Then `quality.py measure` those questions first: most texts pass as they are (18 of 23 on 2026-12-26); rewrite only what still fails (`--failing`), and `--regrade` the rest.
- Both steps are optional and only in the job mode `measure`. All of it is part of the answer key.

**Can the judge be trusted**: `evals/explainer_quality/reference.json` holds 60 questions (40 development, 20 held out) with labels per metric; `open` ones wait for the user; Claude wrote the labels, the user accepted them. `scripts/calibrate_judge.py` damages passing texts (`quality/planted.py`) and counts what the judge catches. Goals: 90% of planted faults caught, at most 10% false alarms, 95% the same result twice, 90% agreement with the labels. Change the judge's prompt on the development questions only. Result of 2026-12-26: 29 of 32 planted faults caught, 0 of 8 false alarms, 8 of 8 the same twice (with the same needed facts); labels: precision 51 of 55, kept back 51 of 55, consistency 57 of 59, missing 37 of 57. The held-out questions alone: 17, 18 and 18 of 20.

Tests: `tests/test_quality.py`, `tests/test_rag_docs.py`.
