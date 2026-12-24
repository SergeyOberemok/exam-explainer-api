---
paths:
  - "src/claude_exam/api/pipeline/steps/analogy.py"
  - "src/claude_exam/api/pipeline/steps/analogy_payoff.py"
  - "tests/test_analogy.py"
---

## Analogy (`analogy.py`, `analogy_payoff.py`)

An everyday picture of the problem makes a question click. The reference case is `6b1c2947…5f333` (claude.ai project instructions that a Messages API call does not see): "an assistant keeps the house rulebook on their desk; a new assistant gets only the task; the rulebook stays on the old desk". As first told it ended "…so you have to give it to them", which is the correct answer. So, by the user's choices (2026-12-13), it is split by what a player may see, and a question gets 0 or 1:

- **`analogy`** (after `background`, one **key-free** call): `Analogy {setup, mapping: [{element, entity_id}]}`, an empty `setup` meaning none.
  - The model reads `KeyFreeQuestion`, the `scenario_view` entities and the stored background facts, which the picture usually mirrors. They are in its messages, so a new background outdates it.
  - Gate `analogy_errors`, structural because an analogy is a paraphrase by design:
    - at most `MAX_WORDS` (45) words;
    - 1-5 mapping items, each an element in the setup's words and a scenario entity id (never an answer-only one);
    - no name or alias of a non-actor entity and no identifier, so it stays in everyday words and cannot name a mechanism;
    - no resolving phrase ("have to", "need to", "must", "should", "instead", "so you", ...), whatever the stem says;
    - plus `background.fact_errors` (leaks, answer-only words, verdicts, numbers, letters).
  - Stored as `analogy`, `analogy_ica`, `analogy_input_key`. `decompose.NO_ANALOGY` clears it with every decomposition, and writing it clears the payoff.
- **`analogy_payoff`** (right after, one call that **sees the key**, `flow.key_block`): `AnalogyPayoff {text}`, one line finishing the same picture and naming the correct mechanism.
  - Gate: at most 32 words, reuses a mapping element, no answer letter or invented number.
  - Without a setup it stores `{text: ""}` with no call. It is `chained` on `analogy`.
  - Stored as `analogy_payoff`, `analogy_payoff_ica`, `analogy_payoff_input_key`.
- **Briefing**: `briefing.parts_from(..., background, analogy)` adds one `analogy` part (`entity_ids` from the mapping) after the background, before the goal. It sits outside the caps and is dropped when it leaks. `briefing.input_key` covers it only when there is a setup, so the stored briefings stayed current. `compose.BRIEFING_ORDER` puts `analogy` after `background`.
- **Game**: compose puts the payoff into `key.analogy` only while the composed briefing shows the setup it finishes (not when the briefing dropped it as a leak or is older than the analogy), dumped only when not empty, so documents without one kept their key. `GameCardAnswerResult.analogy` carries it once scored (held back before a multi-select question's scoring pick), an additive contract change. The Unity client still has to give the `analogy` part a look of its own and show the payoff.
- **Optional** (`switches.OPTIONAL_STAGES`), both. No word-based soft check: read the setups of a backfill run (`pipeline_report.py` counts them).
- **Running it**: part of `full` and `decompose`.
  - `POST /examination/{id}/analogy` and `POST /examination/{id}/analogy-payoff`.
  - `POST /examination/analogy/backfill` (`only_missing`, `source`, `limit`, `include_manual`; mode `analogy` = `analogy, analogy_payoff, briefing, compose`).
  - The dry run (`run_pipeline.py --stages analogy,analogy_payoff,briefing --dry-run --show`; the evaluation page's "Analogy" panel).
  - `export_raw.py` writes `game.analogy`; the note template shows it under **Rule**.

Tests: `tests/test_analogy.py`.
