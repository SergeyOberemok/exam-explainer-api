---
paths:
  - "src/claude_exam/api/pipeline/option_flows.py"
  - "tests/test_option_flows.py"
---

## Answer steps (`option_flows.py`)

The player sees the problem's diagram before answering (`public.map`) and the solution after (`key.resolution_flow`). The step `option_flows` runs after `flow` as one **key-free** call. For each answer it draws a small diagram of the steps that answer would have the team take, and the game shows it on the answer card **before answering**. The diagram describes the steps and never judges them: it may not say or imply which answer is correct.

- **Input**: `KeyFreeQuestion` (scenario, stem, and the answers as neutral candidates) plus the decomposition's `answer_options` and entities. It never gets the key, feedback or explanation (`tests/test_key_free.py`).
  - One call draws every answer, so the level of detail stays even.
  - The messages are the same for every kind of question; there is no multi-select note.
  - It reads the decomposition only, so only writing a decomposition clears it (`decompose.NO_OPTION_FLOWS`). Flow, resolve and playout writes leave it.
- **Shape**: `OptionFlows {options: [OptionFlow {index, trigger, nodes: FlowNode[], edges: FlowEdge[]}]}`, stored on the decomposition record as `option_flows`, `option_flows_ica` and `option_flows_input_key`.
  - `option_flows.as_flow` turns one into a `DecisionFlow` for `flow.graph_errors`, `flow.mermaid` and `game.domain.game_flow`.
  - Its view is `decision_flow` when it branches, else `process_flow`.
- **Gate** `option_flows_errors`:
  - One item per answer.
  - The flow checklist, `flow.graph_errors(..., option=True)`:
    - one start node;
    - edges resolve;
    - every node is reachable;
    - every path reaches an end node;
    - decisions have labelled branches;
    - labels stay within their limits;
    - icons are catalog keys;
    - entity ids resolve;
    - no number that the scenario, the stem and its own answer do not give, so a diagram cannot quote another answer's threshold;
    - no question node and nothing `added`;
    - a decision is the answer's own check, so the explicit-condition rule does not apply.
  - `MIN_NODES`..`MAX_NODES` (3..7) nodes each, and at most `MAX_SPREAD` (2) nodes between the largest and the smallest diagram.
  - No single diagram longer than all the others: the largest size is shared by at least two. A detailed correct answer next to thin wrong ones would point at it, and this rule is the same for every answer, so the gate never needs the key.
  - No `VERDICT_WORDS` (correct, best, fixes, solves, fails, effective, reliable, guaranteed, ...) unless the scenario, the stem or that answer itself uses the word. `verdict_words` (shared with the background and analogy gates) lets "fixed" before a noun ("a fixed checklist": unchanging) and a "pass or fail" grade through; "fixed" as a verb or predicate ("is fixed", "fixed it") and "fail" alone still judge.
  - No entity only another answer names, neither in a label nor in a node's `entity_ids` (which reach the card as cast icons), and no other answer's text or mechanism (`cross_answer_errors`: `spoiler_errors`' rule applied to every answer).
  - No answer letter.

  Before the gate, `_repaired` decodes `options` sent as a JSON string and blanks unknown icons. It also clears `is_question` / `added`: they mean nothing here, and models tend to mark a decision as the question. `option_flows_warnings(flows, correct)` is the soft check (dry run, `pipeline_report.py`): it flags a correct answer's diagram that is the longest, or the only one with a decision.
- **Optional for the game** (`hold.OPTIONAL_STAGES`): compose puts each diagram into `public.tools[i].steps` when there and composes without them.
  - `read_option_flows` returns `{}` unless there is one per answer.
  - Adding `GameTool.steps` changed every composed document's hash, so run the backfill after deploying; its mode ends with compose.
- **Running it**:
  - It is part of `full` and `decompose`.
  - `POST /examination/option-flows/backfill` (`only_missing`, `source`, `limit`, `include_manual`; mode `option_flows` = `option_flows, compose`).
  - `POST /examination/{id}/option-flows` (404 without a decomposition, 409 while a job runs).
  - The evaluation page's "Answer steps" panel shows them (dry run `mermaid.options`), and `run_pipeline.py --show/--mermaid` prints them.
  - `export_raw.py` writes each answer's `steps_mermaid` under `game.outcomes`. The vault's question note draws it first in that answer's collapsed strategy callout (the template's `<!-- steps -->` block, nested per outcome through `qlib` `_blocks`); the search index drops it from the `option` chunk.

Tests: `tests/test_option_flows.py`.
