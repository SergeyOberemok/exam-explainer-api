---
paths:
  - "src/claude_exam/api/pipeline/**"
  - "src/claude_exam/api/content/**"
  - "src/claude_exam/api/ingest/**"
  - "src/claude_exam/api/llm/**"
  - "src/claude_exam/cli/**"
  - "scripts/run_pipeline.py"
  - "scripts/pipeline_report.py"
  - "scripts/check_step_keys.py"
  - "scripts/reset_db.py"
  - "tests/test_services.py"
  - "tests/test_steps.py"
  - "tests/test_jobs.py"
  - "tests/test_pipeline.py"
  - "tests/test_key_free.py"
  - "tests/test_leaks.py"
  - "tests/test_resilience.py"
---

## The pipeline package (`api/pipeline/`)

- **Steps** (`steps/<name>.py`, one module per step): each declares its `STEP` (`step.py` `Step`): what it `needs`, where its result and input key are stored (`record`, `key_path`, `result`), the key it would have today (`expected`; `chained` for the analogy's payoff, compared only while the analogy is current), how it runs (`run`, on a `StepCall`), whether the game can do without it (`optional`) and its dry form (`dry`, on a `Draft`). `step.model_step` and `step.code_step` build the usual ones.
- **Adding a step**: the module with its `STEP`, its place in `step_table.STEPS`, its name in `schemas/jobs.py` `JobStage`, its place in `stages.STAGES`, and its row in `step_routes.py`. Everything else (`batch`, `keys`, `switches.OPTIONAL_STAGES`, `evaluation/preview.py`) reads the table; `tests/test_steps.py` checks they agree.
- **The convention of a model step** is in `pipeline/__init__.py` (`CODE_VERSION`, `messages`, `input_key`, `*_item`, `*_and_store`). Asking, the gate's repairs and the call's record go through `model_step.ask_step`.
- **Results on the decomposition record** go through `decomposed.py`: `decomposed_record` (what a step starts from), `store_result` (conditional on `updated_at`), and the `NO_*` fields that clear what is built on a rewritten decomposition.
- **Flows** (`flow`, `option_flows`): `flowchart.py` has their checklist (`graph_errors`), icons and Mermaid form.
- **What a prompt is written from** is in `api/content/`: `source.py` (question blocks, the key block, `scenario_view`), `question_view.py` (`KeyFreeQuestion`), `leaks.py`, `numbers.py`, `exam_terms.py`, `stored.py` (safe readers of a decomposition record), `records.py` (what a story, case or explainer record says).
- **Records**: `records.py` has one repository per derived collection, the only code that touches it: `ObjectivesRepository` (`question_objectives`), `StoryRepository` (`question_story`), `DecompositionRepository` (`question_decomposition`; `current(doc)` is the record written for the question's text as it is, else 404 `missing_input`), `GameQuestionRepository` (`game_question`, as compose writes it; the game reads it through `game/card_repository.py`), `CaseRepository`, `ExplainerRepository`. They share `core/repository.py` `RecordRepository` (`get`, `question_ids`, `upsert`, `set_if_unchanged`: 409 `record_changed`, `delete`). `records_service.py` `QuestionRecords.load(question_id)` is the read side; `stores.py` `Stores.from_db(db)` holds every repository a run needs.
- **Jobs**: `jobs.py` `JobRepository` owns `simplification_jobs`. `batch.run_simplification_job(stores, jobs, llm, lock, job_id, ids, model, mode, only_missing, concurrency, stages)` runs one; `batch.run_step` runs one step, for a job and a route alike.
  - A job refreshes its heartbeat every `batch.HEARTBEAT_SECONDS` (30), waiting for the lock or running. One silent for `jobs.STALE_JOB_SECONDS` (5 minutes) belongs to a dead process: it is failed at startup and whenever a job is read (`fail_stale`), so a client that polls it sees it end. A job cancelled by a shutdown records `failed` itself.
- **Services** (`dependencies.py` builds them over the one `DatabaseDep`): `service.py` `PipelineService` (`start_job`, `run_job_now`, `backfill`, `run_step`, `get_job`), `hold_service.py` `HoldService` (the only code that changes a hold), `ingest/service.py` `IngestService` (an upload: read, store, start the job; the one place where storing questions starts the pipeline), `evaluation/service.py` `EvaluationService` (`evaluate.md`).
- **Routes**: `router.py` (jobs, holds, stored records) and `step_routes.py`: one table row per single-step route and per backfill, since they differ only in the step, texts and filters. `ExclusiveRunDep` holds the job lock for a single-question route and answers 409 `job_running` while a job runs.
- **Scripts** share `claude_exam/cli/`: `session.py` (`open_database`, `sync_database`, `open_llm`, `run(main)`), `arguments.py`, `questions.py` (`section_docs`, `load_questions`), `write_step.py` (one step over chosen questions: `write_cases.py`, `write_explainers.py`). `scripts/reset_db.py` empties the derived collections and clears holds, but keeps the curated findings and the players' data.
- **Fakes**: tests replace `get_database` (`tests/fakes.py` `DB`); `fakes.run_job(db, llm, ids, mode)` runs a job over fake or real collections; fakes of ICA subclass `fakes.OverIca`, which answers through the real ICA adapter.

## The model provider (`api/llm/`)

- The pipeline never names a provider: it asks an `InterrogationService` (`llm/service.py`: `complete(ChatRequest) -> ChatReply`, `aclose()`). `ask.py` (`ask_json`, `ask_validated`, `repair_note`), `json_reply.py` and `prompting.py` (`schema_skeleton`) are provider-neutral; `types.py` holds `ModelId` (the models a route accepts) and `CallMeta` (stored under the `ica`, `semantic_ica`, `flow_ica`, `frame_ica`, ... fields).
- `providers.build_llm(settings)` picks the implementation from the `llm_provider` setting (`ica`, the default, or `claude`); `main.lifespan` puts it on `app.state.llm` (`LlmDep`). To add one: a package next to `providers/ica/` and a branch in `build_llm`. Input keys cover neither provider nor model, so switching outdates nothing.
- **The default model follows the provider** (`types.DEFAULT_MODELS`: `ica` Sonnet 5.5, `claude` Sonnet 5.6), read at import: change `LLM_PROVIDER`, then restart. `strict_schema.py` is the schema form ICA gets.
- **Claude** (`providers/claude/service.py`): the stand-in while ICA is down. The Claude Agent SDK runs Claude Code on this machine with its user's login (a subscription, so for the owner's own work, not for the Docker deployment). Needs `uv sync --extra claude`. There is no automatic fallback.
  - A session must stay isolated (no tools, settings, CLAUDE.md, memory or MCP servers: the vault's server holds the answer key). `_options` turns them off, `_check_session` stops a session that has any or that would bill an API key; `verbatim_prompts` keeps "@file" and "/command" in a question as text.
  - It sends no reply schema: Claude Code would take the reply only as a tool call, and a model told to answer with bare JSON at times wrote it as text first and had to send everything twice (31% of the explainers). The prompt describes the object and the step's gate checks it.
  - Each call runs in a thread with its own event loop: the one of `fastapi dev` on Windows cannot start a subprocess.
  - A reached usage limit is `LlmUsageLimit` (429, not retried): calls for that model fail at once until it resets, so the job ends and a backfill with `only_missing` goes on later. Work in small batches, with `PIPELINE_CONCURRENCY` 1 or 2.
  - `scripts/claude_health.py [-v]` makes one tiny call: run it before a backfill. `/ica/*` answers 503 `provider_not_ica`.
- **ICA is optional.** Without `ICA_API_KEY` and `ICA_URL` the API starts and serves the game; what asks the model answers 503 `llm_not_configured`.
- **ICA** (`providers/ica/`): `client.py` `IcaClient` (raw HTTP), `service.py` (the OpenAI-shaped reply, `strict_schema`, and the `json_schema` request with a fallback to `json_object`, remembered per model and schema name). `GET /ica/health` makes one call that asks no model and answers `IcaHealth {ok, status, upstream_status, detail, seconds}` (200 or 503; `status` is `ok`, `key_rejected`, `rate_limited`, `timeout`, `unreachable` or `error`): run it before a backfill.
- **Errors** are `ApiError`s, rendered as `{"detail", "code"}`. Model failures (`llm/errors.py`): `llm_rate_limited` (429), `llm_timeout` (504), `llm_unavailable` (502, also a 200 that is not JSON), `llm_bad_reply` (502: unfinished or no JSON object), `llm_reply_rejected` (502: still failing its gate after the last repair), `llm_not_found` (404), `llm_not_configured` (503). Step refusals (`pipeline/errors.py`): `not_processable` (422), `missing_input` (404), `record_changed` (409), `job_not_found` (404), `job_running` (409), `step_disabled` (409), `needs_step` (409, dry run).
- **Retries** go by status (`batch.RETRIES_BY_STATUS`: 429, 502, 504) unless the error sets `retryable = False`: `LlmRejected` (the provider refused the request), `LlmUsageLimit` and `LlmCutOff` (cut off at the token limit).
- An error about a reply carries it (`ApiError.reply`); the job stores it (`errors[].reply`, at most `batch.MAX_REPLY_CHARS`), so a failed step can be read afterwards.

## Ingest: from an uploaded file to a playable question

One upload does everything for a new question. The runbook is the `ingest-exam` skill.

- **Import** (`POST /examination/import`, `ingest/router.py` → `IngestService.import_file`): `questions/mappers.to_documents` maps each item to the stored structure (`questions.md`), `questions/normalization.normalize_result` strips HTML and stores `text_hash` (`scenarios.text_hash`; unique sparse index). A question whose hash the bank holds, or that occurs earlier in the file, is left out, so a file can be uploaded again. `questions/import_plan.plan_import` builds the report in `ImportResult`: `new`, `duplicates`, `unplayable`, `chapters`, `without_scenario`, `unknown_scenarios`, `unknown_sections`. `?dry_run=true` stores nothing; `?simplify=false` stores without starting the job.
- **Manual mode** (`questions/hold.py`): `?manual=true` stores the new questions **held** (`pipeline_mode: "manual"`) and starts no job; they are processed one by one on the evaluation page. A held question is not playable, its game document has `held: true` and is never served (adding it to a round is 422 `question_not_playable`); the study routes still show it. Backfills skip held questions unless `include_manual=true`. `HoldService.release_if_ready`, called at the end of every question of a job, releases it once nothing required is missing (optional steps may be). `POST /evaluate/questions/{id}/release` and `/hold` set it by hand.
- **The job**: mode `full` runs `objectives → decompose → entities → background → background_check → analogy → analogy_payoff → briefing → frame → flow → option_flows → compose` (`stages.STAGES`, with the reason for the order).
  - A failed step is recorded (`errors`, `stages_failed`) and the question goes on with the steps that do not need it; compose always runs, and answers 422 naming what is missing.
  - `PIPELINE_CONCURRENCY` (3) questions run at once; the steps of one question stay in order.
  - Every model step asks through `ask_step`: the reply, its gate, and up to 3 replies with a repair note. Most also pass a reply schema; objectives does not (its keys are per-question answer letters). The schema is not part of an input key.
- **Other job modes** (`stages.STAGES`): one per step, followed by what reads its result and usually `compose`; `case`, `explainer` and `grade` are modes of their own, not in `full`. After a mode that does not compose (`decompose`, `flow`, `objectives`) the game document is outdated until the next full backfill. Stored jobs of removed modes still read (`SimplificationJob.mode` is a plain string).
- **No answer key in pre-answer content** (`content/question_view.py`): every step whose output a player sees before answering, except the explainer (`problem`, `fact` and `analogy`, written with the key and graded: `explainer.md`), builds its messages from `KeyFreeQuestion` (`key_free(doc)`), which has no field for the correct answer, the feedback or the explanation. Only objectives, the background check, the payoff, the case, the explainer and its grader read the key. `tests/test_key_free.py` puts sentinels in the key and checks no pre-answer prompt carries them.
- **No answer given away in pre-answer text** (`content/leaks.py`, the one definition): a text leaks when it names an entity only an answer option names or contains an answer's text (at least `MIN_ANSWER_CHARS`, 20, and not already in the scenario or stem).
  - `answer_only(question, decomposition=None)` computes the terms once (`AnswerOnly`: `entities`, `answers`, and `proposed`, the entities an answer actually names); `leak` tests one text, `leak_errors` makes gate messages.
  - Texts written from the raw question test against `AnswerOnly.narrow()` (only `proposed`): the decomposition gate, the briefing, the frame. The flow gate keeps the wide set, since the flow is drawn from `scenario_view`, where those entities are gone.
  - `points_at_correct` is the soft check behind `flow.leak_warning`; the caller passes the correct index, so the module never reads the key.
- **Input keys** (what decides whether a step is done): a hash of the exact messages the step sent (repair notes and the reply format are not in it) plus its `CODE_VERSION` (`step_key.py`); the frame's also covers the terms its leak gate tested. The game document's key is a hash of the composed document itself (`compose.key_of`).
  - `keys.is_current` compares the stored key with the one the step would have today, so a changed prompt, catalog or upstream result outdates exactly the steps that read it. There are no version fields. Bump `CODE_VERSION` only when a gate or parsing changes what is stored from the same reply.
  - **A refactoring must change no key**: `uv run python scripts/check_step_keys.py --save FILE` before, `--compare FILE` after (read-only, every question and step). It does not see an output change behind the same key (briefing, entities, gates).
  - Consistency is kept by clearing on write: writing a decomposition clears everything built on it. Readers only check that it was written for the question's text as it is (`content.records.matches`).
- **Switching steps off**: `PIPELINE_DISABLED_STEPS` (comma list, default none; optional steps only, `switches.parse_disabled`). A switched-off step is left out of every mode, is never missing, shows as `off` in the report, and its routes answer 409 `step_disabled`.
- **Removed steps** (off since 2026-12-20 by the user's choice after a play-through, deleted 2026-12-24): story, beat, resolve, playout, highlights. Their names in `PIPELINE_DISABLED_STEPS` are ignored with a warning. The game document keeps their fields empty, so the contract did not change (`game-api.md`). The frame step writes the beat and the place in the story; `objectives` stays because the knowledge graph reads it (TEACHES, CONFUSED_WITH).
- **Resume**: `POST /examination/pipeline/backfill` (`only_missing=true`, `source`, `limit`) starts a `full` job for the questions that lack something, so it resumes a broken import and applies a changed prompt. Do not edit `.py` files while a job runs under `fastapi dev`.
- **Report**: `uv run python scripts/pipeline_report.py [DATABASE_URL] [--source FILE] [--check]` prints, per step, how many questions are current, outdated or missing, and what needs work; `--check` exits 1 when something does.
- **One question**: `uv run python scripts/run_pipeline.py QUESTION_ID [--stages decompose,flow] [--mode full] [--model ...] [--force] [--dry-run] [--show] [--mermaid] [--out FILE]`. A real run is a one-question job; `--dry-run` chains the steps in memory and writes nothing. The API's job lock does not cover the script (a concurrent write answers 409). `scripts/probe_ica_schema.py` checks whether ICA follows a `json_schema` reply format.

`tests/test_architecture.py` pins the import order of the packages (`ORDER`): each imports only from those before it.
