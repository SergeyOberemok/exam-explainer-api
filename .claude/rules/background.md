---
paths:
  - "src/claude_exam/api/pipeline/background.py"
  - "tests/test_background.py"
---

## Background facts (`background.py`)

A question is easy to understand when its briefing plus one or two general facts it takes for granted are enough to judge every option. The reference case is `6b15763c…`, a pack-4 question deleted with packs 1-7, still in the vault's `raw/` until the next `--clean` export. The briefing states that the guideline site has no public address and that every fetch errors. It does not state that `web_fetch` is a server tool and so runs on Anthropic's platform. With that fact, a reader sees why a retry, a prompt or `allowed_domains` leaves the request where it is.

The decomposition may not write such facts (it records only what the question says). So the step `background` (after `decompose`, one **key-free** call) writes 0 to `MAX_FACTS` (3) facts about how the components the scenario or stem names work: where they run, what they can reach, what a named setting controls. These are the user's choices (2026-12-12): general facts only, never a lever or verdict per answer; always shown in the briefing; a step of its own, so nothing upstream is asked again.

- **Input**: `KeyFreeQuestion` (scenario, stem, answers as neutral candidates, "never write about them") and the entities of `decompose.scenario_view` only. `tests/test_key_free.py` checks it with sentinels.
- **Gate** `background_errors`:
  - at most 3 facts of at most `MAX_WORDS` (25) words each (the prompt asks for 20);
  - each fact lists scenario entity ids, and only those;
  - no `leaks.leak` with the wide set (an entity no scenario text names is what an answer proposes);
  - no `leaks.answer_words`: a distinctive word an answer uses and the scenario and stem do not, meaning an identifier ("allowed_domains", "PreToolUse") or the one-word name or alias of an answer-only entity ("backoff"). A longer name is refused whole by `leak`. Plain words found only in the answers ("message", "read", "session") pass: counting them refused 18 of 270 developer replies on the first backfill (2026-12-12), since no rewording avoids them;
  - no `option_flows.verdict_words` and no advice ("should", "instead") the scenario does not use;
  - no invented number and no answer letter;
  - no repeat of the scenario or of an earlier fact (`briefing.restates`: three quarters of the fact's own content words, at least three, in one of them; measured on the fact, not on the shorter text as `_repeats` does, so a short stem whose components a fact names does not refuse it).

  No facts at all is a valid reply.
- **Soft check** `background_warnings(doc, background, correct)` (dry run, `pipeline_report.py`): `leaks.points_at_correct` over the facts. It catches only shared words. A paraphrase of the correct mechanism passes both it and the gate. On `6b1d6e68…e99` (code execution, no internet), "no outbound network" and "packages already installed" restate answer C's own justification, and the check stays silent. The real guard is reading the facts of a backfill run with `limit` (the evaluation page, `run_pipeline.py --show`).
- **Stored** on the decomposition record as `background` (`Background {facts: [{text, entity_ids}]}`), `background_ica` and `background_input_key`. `decompose.NO_BACKGROUND` clears it with every decomposition. Optional (`hold.OPTIONAL_STAGES`): a failure holds nothing up.
- **Briefing**: `briefing.parts_from(..., background)` adds the facts as role `background` parts, before the goal. They sit outside `FILL_PARTS`/`MAX_PARTS`, so they never push out a scenario fact. A fact that leaks or restates a part shown (`restates`) is dropped. `briefing.input_key` covers the background only when it has facts, so the bank's briefings stayed current when the step came in. `compose.BRIEFING_ORDER` puts `background` after `consequence`, before `goal`. `GamePart.role` is a plain string, so the contract did not change, but the Unity client should give the new role a look of its own.
- **Running it**:
  - `POST /examination/{id}/background`;
  - `POST /examination/background/backfill` (`only_missing`, `source`, `limit`, `include_manual`; mode `background`);
  - the dry run (`run_pipeline.py --stages background,briefing --dry-run --show`; the evaluation page's "Background" panel).

Tests: `tests/test_background.py`.
