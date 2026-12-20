---
paths:
  - "src/claude_exam/api/pipeline/playout.py"
  - "tests/test_playout.py"
---

## Strategies played out (`playout.py`)

**Switched off since 2026-12-20** (the user's choice: barely read after answering): no job runs it (`PIPELINE_DISABLED_STEPS`), compose leaves `beats`, `finding` and `next_move` empty, and `scripts/prune_step_data.py` removes the stored play-outs. What follows describes it as it was.

The game treats the four answers as strategies the player tries ("discovery first"). The step `playout` (after `resolve`, one call, sees the key) writes `Playout`: per answer 2-4 `beats` (`action|effect|signal`; the first an action, at least one signal), a `finding` (what the attempt taught about the problem) and a `next_move` (a wrong answer: what to look for next, never the fix; the correct one: what the team can do now). It continues the stored resolution (verdicts, impacts, consequences) and does not rewrite it. Stored on the decomposition record as `playout`, `playout_ica`, `playout_input_key`; `decompose.NO_PLAYOUT` clears it with every decomposition, flow and resolution written.

- **Gate** `playout_errors`: one item per answer, beat count and kinds, word limits (beats 24, lines 35; the prompt asks for 15 and 20), no answer letters, no invented number, and **no spoiler in a wrong strategy** (`spoiler_errors`: it may not repeat the correct answer or its mechanism, nor name an entity only the correct answer names; the scenario's, the stem's and its own answer's words are fine). On a multi-select question (`playout.MULTI_PLAYOUT_NOTE`, appended only there) a correct strategy is one piece of the fix and may not hand over the other correct answer(s) either: the player finds them one by one. Names only, not paraphrases: `playout_warnings` is the soft check (dry run, `pipeline_report.py`, never fails `--check`).
- **Optional for the game**: compose uses a play-out when there (`GameOutcome.beats`, `finding`, `next_move`, in `key`; empty without one) and never requires it, and a held question does not wait for it (`hold.OPTIONAL_STAGES`).
- **Running it**: part of `full`; `POST /examination/playout/backfill` (`only_missing`, `source`, `limit`; mode `playout` = `playout, compose`) adds play-outs to stored questions without asking anything upstream again; `POST /examination/{id}/playout` rewrites one. The evaluation page's "Strategies" panel lets you try them.
- **Client contract** (no new route or round rule: the first answer already returns every outcome, and only that first pick is scored; the client reveals strategies one by one): per tried strategy show `impact`, `beats`, `consequence`, `finding`, `next_move`; hold `reason`, `gaps`, `misconception`, `rule`, `review`, `resolution_flow` and `story_line` of a win until the player has found the correct one or gives up (several of those name what the correct answer proposes).

Tests: `tests/test_playout.py`.
