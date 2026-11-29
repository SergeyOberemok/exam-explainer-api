"""The question pipeline: from an imported question to its game document.

The steps run in the order of `stages.STAGES["full"]`:
objectives → story → decompose → beat → icons → flow → resolve → compose.

Every step that asks a model follows one convention instead of a base class, because
the steps differ too much in their inputs (key-free or not, decomposition, flow, place):

- `CODE_VERSION`: bumped only when the gate or parsing changes what is stored from the
  same reply.
- `messages(...) -> (system, user)`: the exact messages. A step that may show its result
  before the answer builds them from `question_view.KeyFreeQuestion`.
- `input_key(...)`: `step_key.step_key(CODE_VERSION, *messages(...))`, which is what
  `keys.is_current` compares.
- `*_item(llm, ...)`: the call (`llm.ask.ask_json` / `ask_validated`) plus parsing; it
  writes nothing (used by `preview.run_dry`).
- `*_and_store(llm, store, doc, ...)`: the item, then one write through `records`.

Models are reached only through `llm.service.InterrogationService`; no module here names
a provider. Failures are `ApiError`s (`errors.py`, `llm.errors`), which `batch` retries
by status code and the routes render as `{"detail", "code"}`.
"""
