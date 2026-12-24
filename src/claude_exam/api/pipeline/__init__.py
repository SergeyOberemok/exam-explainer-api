"""The question pipeline: from an imported question to its game document.

The steps run in the order of `stages.STAGES["full"]`.

Every step that asks a model follows one convention instead of a base class, because
the steps differ too much in their inputs (key-free or not, decomposition, records):

- `CODE_VERSION`: bumped only when the gate or parsing changes what is stored from the
  same reply.
- `messages(...) -> (system, user)`: the exact messages. A step that may show its result
  before the answer builds them from `content.question_view.KeyFreeQuestion`.
- `input_key(...)`: `step_key.step_key(CODE_VERSION, *messages(...))`, which is what
  `keys.is_current` compares.
- `*_item(llm, ...)`: the call (`model_step.ask_step`) plus parsing; it writes nothing
  (a dry run uses it too).
- `*_and_store(llm, store, doc, ...)`: the item, then one write through `records`.
- `STEP`: the module's entry in the step table (`step.Step`, `step_table.STEPS`), which the
  jobs, the input keys and the dry run read.

Models are reached only through `llm.service.InterrogationService`; no module here names
a provider. Failures are `ApiError`s (`errors.py`, `llm.errors`), which `batch` retries
by status code and the routes render as `{"detail", "code"}`.
"""
