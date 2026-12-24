---
paths:
  - "src/claude_exam/api/pipeline/steps/background.py"
  - "src/claude_exam/api/pipeline/steps/background_check.py"
  - "tests/test_background.py"
---

## Background facts (`background.py`)

A question is easy to understand when its briefing plus one or two general facts it takes for granted are enough to judge every option. The reference case is `6b15763c…`, a pack-4 question deleted with packs 1-7, still in the vault's `raw/` until the next `--clean` export. The briefing states that the guideline site has no public address and that every fetch errors. It does not state that `web_fetch` is a server tool and so runs on Anthropic's platform. With that fact, a reader sees why a retry, a prompt or `allowed_domains` leaves the request where it is.

The decomposition may not write such facts (it records only what the question says). So the step `background` (after `decompose`, one **key-free** call) writes 0 to `MAX_FACTS` (3) facts about how the components the scenario or stem names work: where they run, what they can reach, what a named setting controls. These are the user's choices (2026-12-12): general facts only, never a lever or verdict per answer; always shown in the briefing; a step of its own, so nothing upstream is asked again.

- **Input**: `KeyFreeQuestion` (scenario, stem, answers as neutral candidates, "never write about them") and the entities of `content/source.py` `scenario_view` only. `tests/test_key_free.py` checks it with sentinels.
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
- **Stored** on the decomposition record as `background` (`Background {facts: [{text, entity_ids}]}`), `background_ica` and `background_input_key`. `decomposed.NO_BACKGROUND` clears it with every decomposition. Optional (`switches.OPTIONAL_STAGES`): a failure holds nothing up.
- **Briefing**: `briefing.parts_from(..., background)` adds the facts as role `background` parts, before the goal. They sit outside `FILL_PARTS`/`MAX_PARTS`, so they never push out a scenario fact. A fact that leaks or restates a part shown (`restates`) is dropped. `briefing.input_key` covers the background only when it has facts, so the bank's briefings stayed current when the step came in. `compose.BRIEFING_ORDER` puts `background` after `consequence`, before `goal`. `GamePart.role` is a plain string, so the contract did not change, but the Unity client should give the new role a look of its own.
- **Running it**:
  - `POST /examination/{id}/background`;
  - `POST /examination/background/backfill` (`only_missing`, `source`, `limit`, `include_manual`; mode `background`);
  - the dry run (`run_pipeline.py --stages background,briefing --dry-run --show`; the evaluation page's "Background" panel).

## The check (`background_check.py`, its own optional step, sees the key)

The background is written key-free from what the model knows, which can be stale for the model the question names. On `6b1d6e68…e8d` (Opus 5.5) it said forcing a tool is unsupported "when thinking is enabled" and that temperature is "not compatible with thinking": on Opus 5.5 both are rejected on every request, and the player picked "turn thinking off" (2026-12-19). The user's choices (2026-12-19): a code rule plus a key-seeing check; the explanation is used to **verify only**, so the step only drops facts and never writes text.

- **Code rule** `version_fault`: a fact that claims a version-sensitive setting (forced `tool_choice`, temperature/`top_p`/`top_k`, `budget_tokens`, prefill, thinking on/off) is supported, rejected or incompatible, or that describes a setting current models no longer take (`budget_tokens`, thinking `type: enabled`), without naming the models it holds for is dropped (`code: ...`). On the bank (2026-12-19) it hits exactly the 4 known stale facts (`…292e8d` x2, `…a60188`, `…ebf562`); prefill is left out of the second form, since its hits were a definition and a mechanism fact.
- **Model check**: the facts the code rule kept, numbered, with `flow.key_block` (key, feedback, explanation) and `named_models(doc)`; the reply is keep/drop per fact number with a reason (`model: ...`). Drop rules: contradicts the explanation; wrong for the named model (in a migration, the model it moves to); a premise the explanation refutes; a setting described as usable that the explanation says the model rejects; true only under a left-out condition an option turns on ("unless temperature is set low"). Gate `check_errors`: one verdict per fact, a reason for each drop, at most 30 words. No call when no fact is left to ask about. A random sample of 36 facts dropped none; it kept `…ebf562`'s "With thinking type enabled, budget_tokens sets…" (conditional, read as true), which is why the code rule covers retired settings.
- **Stored** on the decomposition record: `background_check` (`BackgroundCheck {verdicts: [{text, keep, reason}]}`, one per fact, with its text), `background_check_ica` (None without a call), `background_check_input_key`. Writing a background clears it (`decomposed.NO_BACKGROUND_CHECK`), and so does a decomposition.
- **Applied** by `content/stored.py` `read_background(record)` (`checked=True` by default): the briefing, the analogy and their input keys read only the kept facts, so a question where nothing is dropped keeps its keys. Without a check of the same facts (none yet, a malformed one, a failed check (the stage is optional), or a background rewritten since), it still drops the facts the code rule flags (`content/version_facts.py`, where `version_fault` lives so the briefing can import it); on the bank (2026-12-19) every background has its check, so this changed no stored key. `read_background(record, checked=False)` is the background as written (what the check reads).
- **Running it**: `POST /examination/{id}/background-check`; `POST /examination/background-check/backfill` (mode `background_check`: `background_check, analogy, analogy_payoff, briefing, compose`; with `only_missing` the analogy is asked again only where a drop changed its input). In `full`, `decompose` and `background` modes it runs right after `background`. Optional (`switches.OPTIONAL_STAGES`). Dry run: `run_pipeline.py ID --stages background_check,briefing --dry-run --show` (drops listed as warnings). `pipeline_report.py` lists every dropped fact with its reason.

Tests: `tests/test_background.py`.
