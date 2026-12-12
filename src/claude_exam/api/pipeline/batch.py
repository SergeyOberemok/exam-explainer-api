import asyncio
import logging
import time

from bson import ObjectId

from claude_exam.api.clock import utc_now
from claude_exam.api.errors import ApiError
from claude_exam.api.game.domain import difficulty_of, story_of
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId
from claude_exam.api.logging_config import bind, clip
from claude_exam.api.pipeline.background import background_and_store
from claude_exam.api.pipeline.beat import beat_and_store
from claude_exam.api.pipeline.briefing import briefing_and_store
from claude_exam.api.pipeline.compose import compose_and_store
from claude_exam.api.pipeline.decompose import decompose_and_store, read_decomposition
from claude_exam.api.pipeline.errors import MissingInput
from claude_exam.api.pipeline.flow import flow_and_store, resolve_and_store
from claude_exam.api.pipeline.hold_service import HoldService
from claude_exam.api.pipeline.icons import assign_and_store
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.objectives import tag_and_store
from claude_exam.api.pipeline.option_flows import option_flows_and_store
from claude_exam.api.pipeline.playout import playout_and_store
from claude_exam.api.pipeline.stages import (
    STAGES,
    is_current,
    load_records,
)
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.story import story_and_store
from claude_exam.api.schemas.jobs import JobMode, JobStage

logger = logging.getLogger(__name__)

# Transient model failures worth retrying: rate limit, bad gateway / unparsable
# model output, timeout. Value = max retries. An error with `retryable = False` is
# not retried whatever its status.
RETRIES_BY_STATUS = {429: 3, 502: 2, 504: 2}
BACKOFF_SECONDS = 5.0
# How much of a failed reply is kept on the job's error (a job document holds many).
MAX_REPLY_CHARS = 8000
# A running job refreshes `heartbeat_at` before every model attempt. Must exceed
# the model call timeout plus the longest backoff sleep.
STALE_JOB_SECONDS = 15 * 60
# Questions a job works on at the same time, unless the caller says otherwise
# (`PIPELINE_CONCURRENCY` in the settings). The steps of one question stay in order.
DEFAULT_CONCURRENCY = 3
# A step that needs what another step of the same job stores: when that one fails (or
# could not run), this one is not tried. Steps not listed here run whatever happened
# before them, so a question without objectives still gets its decomposition.
_NEEDS: dict[JobStage, JobStage] = {
    "beat": "story",
    "briefing": "decompose",
    "icons": "decompose",
    "flow": "decompose",
    "option_flows": "decompose",
    "background": "decompose",
    "resolve": "flow",
    "playout": "resolve",
}
# A counter kept from before "full" existed: questions whose earlier steps were stored
# but whose icon step failed.
_LEGACY_COUNTER = {"icons": "icons_failed"}


async def _with_retry(operation, jobs: JobRepository, job_id: ObjectId) -> None:
    """Run `operation()`, retrying transient model failures with backoff."""
    attempt = 0
    while True:
        await jobs.heartbeat(job_id)
        try:
            with bind(attempt=attempt + 1):
                await operation()
            return
        except ApiError as exc:
            limit = RETRIES_BY_STATUS.get(exc.status_code, 0)
            if not exc.retryable or attempt >= limit:
                raise
            delay = BACKOFF_SECONDS * 2**attempt
            logger.warning(
                "retrying after %s (%s, status %s) in %.0fs: try %d of %d failed",
                exc.code,
                clip(str(exc.detail), 200),
                exc.status_code,
                delay,
                attempt + 1,
                limit + 1,
            )
            await asyncio.sleep(delay)
            attempt += 1


async def _story(stores: Stores, doc: dict) -> dict:
    """Where the question stands in the story today (chapter, stage, beat)."""
    return story_of(doc, await stores.story.get(str(doc["_id"])))


async def _decomposition(stores: Stores, doc: dict):
    """The question's current decomposition (None without one), for the leak checks."""
    return read_decomposition(await stores.decomposition.get(str(doc["_id"])), doc)


async def release_if_ready(stores: Stores, doc: dict) -> bool:
    """Release a held question whose steps are all done (`HoldService.release_if_ready`)."""
    return await HoldService(stores).release_if_ready(doc)


async def run_step(
    stage: JobStage,
    llm: InterrogationService,
    stores: Stores,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
):
    """Run one pipeline step for one question and return what it stored. The inputs a
    step takes from the other records (the difficulty for the story, the place in the
    story for the resolution, the decomposition for the beat's leak check, every record
    for compose) are read here, so a job and a single-step route run the same code."""
    question_id = str(doc["_id"])
    if stage == "objectives":
        return await tag_and_store(llm, stores.objectives, doc, model_id, max_tokens)
    if stage == "story":
        tags = await stores.objectives.get(question_id)
        return await story_and_store(
            llm, stores.story, doc, model_id, max_tokens, difficulty=difficulty_of(tags)
        )
    if stage == "beat":
        return await beat_and_store(
            llm, stores.story, doc, model_id, max_tokens, await _decomposition(stores, doc)
        )
    if stage == "decompose":
        return await decompose_and_store(llm, stores.decomposition, doc, model_id, max_tokens)
    if stage == "background":
        return await background_and_store(llm, stores.decomposition, doc, model_id, max_tokens)
    if stage == "briefing":
        return await briefing_and_store(stores.decomposition, doc)
    if stage == "icons":
        return await assign_and_store(llm, stores.decomposition, doc, model_id, max_tokens)
    if stage == "flow":
        return await flow_and_store(llm, stores.decomposition, doc, model_id, max_tokens)
    if stage == "option_flows":
        return await option_flows_and_store(llm, stores.decomposition, doc, model_id, max_tokens)
    if stage == "resolve":
        return await resolve_and_store(
            llm, stores.decomposition, doc, model_id, max_tokens, place=await _story(stores, doc)
        )
    if stage == "playout":
        return await playout_and_store(
            llm, stores.decomposition, doc, model_id, max_tokens, place=await _story(stores, doc)
        )
    if stage == "compose":
        records = await load_records(stores, doc)
        return await compose_and_store(
            stores.game_question, doc, records.objectives, records.story, records.decomposition
        )
    raise ValueError(f"unknown stage {stage!r}")


async def _process(
    object_id: ObjectId,
    llm: InterrogationService,
    stores: Stores,
    jobs: JobRepository,
    job_id: ObjectId,
    model_id: ModelId,
    mode: JobMode,
    only_missing: bool,
    stages: tuple[JobStage, ...] | None = None,
) -> bool:
    """Run the steps of `mode` for one question and record the outcome on the job.
    Never raises. Returns whether anything was stored or was already there."""
    question_id = str(object_id)
    stages = stages or STAGES[mode]
    stored = skipped = 0
    blocked: set[JobStage] = set()
    errors: list[dict] = []

    def failed(
        stage: JobStage,
        status_code: int,
        detail: str,
        reply: str | None = None,
        code: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        logger.warning(
            "step %s failed: %s status=%s retryable=%s reply_chars=%d: %s",
            stage,
            code or "-",
            status_code,
            retryable,
            len(reply or ""),
            clip(detail, 500),
        )
        blocked.add(stage)
        error = {
            "question_id": question_id,
            "stage": stage,
            "status_code": status_code,
            "detail": detail,
        }
        if reply:
            error["reply"] = reply[:MAX_REPLY_CHARS]
        errors.append(error)

    stage: JobStage = stages[0]
    try:
        doc = await stores.examination.get(object_id)
        if doc is None:
            raise MissingInput("question not found")
        for stage in stages:
            if _NEEDS.get(stage) in blocked:
                logger.warning(
                    "step %s not tried: %s did not finish", stage, _NEEDS[stage]
                )
                blocked.add(stage)
                continue
            try:
                with bind(stage=stage):
                    if only_missing and await is_current(stage, stores, doc):
                        logger.debug("step %s skipped: already current", stage)
                        skipped += 1
                        continue
                    started = time.monotonic()
                    await _with_retry(
                        lambda stage=stage: run_step(stage, llm, stores, doc, model_id),
                        jobs,
                        job_id,
                    )
                    logger.info("step %s stored in %.1fs", stage, time.monotonic() - started)
                stored += 1
            except ApiError as exc:
                with bind(stage=stage):
                    failed(
                        stage,
                        exc.status_code,
                        str(exc.detail),
                        exc.reply,
                        exc.code,
                        exc.retryable,
                    )
        await release_if_ready(stores, doc)
    except ApiError as exc:
        with bind(stage=stage):
            failed(stage, exc.status_code, str(exc.detail), exc.reply, exc.code, exc.retryable)
    except Exception as exc:  # keep the batch going on any per-question failure
        with bind(stage=stage):
            logger.exception("step %s crashed", stage)
        failed(stage, 500, f"{type(exc).__name__}: {exc}")

    update: dict = {"$inc": {"processed": 1}, "$set": {"heartbeat_at": utc_now()}}
    if errors:
        update["$inc"]["failed"] = 1
        update["$push"] = {"errors": {"$each": errors}}
        for error in errors:
            key = f"stages_failed.{error['stage']}"
            update["$inc"][key] = update["$inc"].get(key, 0) + 1
            legacy = _LEGACY_COUNTER.get(error["stage"])
            if legacy and stored:
                update["$inc"][legacy] = 1
    elif stored:
        update["$inc"]["succeeded"] = 1
    else:
        update["$inc"]["skipped"] = 1
    await jobs.record_question(job_id, update)
    # Nothing left to do is not a failure.
    return bool(stored or skipped)


async def run_simplification_job(
    stores: Stores,
    jobs: JobRepository,
    llm: InterrogationService,
    lock: asyncio.Semaphore,
    job_id: ObjectId,
    question_ids: list[ObjectId],
    model_id: ModelId,
    mode: JobMode = "full",
    only_missing: bool = False,
    concurrency: int = 1,
    stages: tuple[JobStage, ...] | None = None,
) -> None:
    """
    Process the given examination questions (see `JobMode` and `STAGES`), `concurrency`
    of them at a time; the steps of one question run in order (`run_step`). Each step
    updates only its own fields or its own collection; the job's progress goes to `jobs`.

    With `only_missing`, a step is skipped for a question that has its result by the
    time the job reaches it (`is_current`), and a question whose every step was skipped
    counts as `skipped`. So a repeated backfill, one queued behind an import job, or a
    "full" job run again after a crash costs model calls only for what is left.

    The steps retry separately. A failure is recorded on the job with the step it comes
    from (`stage`) and the question goes on with the steps that do not need the failed
    one (`_NEEDS`); what was stored is kept. Progress is written after every question.
    Jobs in this process run one at a time (`lock`) so concurrent imports do not
    multiply model load. The job fails only when no question got anything stored.

    `stages` replaces the steps of `mode` (in the order given): how
    `scripts/run_pipeline.py` and the evaluation page run chosen steps for one question.
    """
    status = "completed"
    job_started = time.monotonic()
    try:
        with bind(job_id=job_id):
            logger.info(
                "job queued: mode=%s questions=%d model=%s only_missing=%s concurrency=%d stages=%s",
                mode,
                len(question_ids),
                model_id,
                only_missing,
                concurrency,
                ",".join(stages or STAGES[mode]),
            )
        async with lock:
            with bind(job_id=job_id):
                logger.info("job running")
            await jobs.mark_running(job_id)
            slots = asyncio.Semaphore(max(1, concurrency))

            async def one(object_id: ObjectId) -> bool:
                async with slots:
                    # Each question runs in its own task, so its context is its own.
                    with bind(job_id=job_id, question_id=object_id, stage=None):
                        return await _process(
                            object_id,
                            llm,
                            stores,
                            jobs,
                            job_id,
                            model_id,
                            mode,
                            only_missing,
                            stages,
                        )

            results = await asyncio.gather(*(one(i) for i in question_ids))
        # Every question failing (bad key, provider down) is a failed job, not a completed one.
        if question_ids and not any(results):
            status = "failed"
    except Exception:
        logger.exception("simplification job %s crashed", job_id)
        status = "failed"

    logger.info(
        "job %s finished: status=%s questions=%d in %.1fs",
        job_id,
        status,
        len(question_ids),
        time.monotonic() - job_started,
    )
    try:
        await jobs.finish(job_id, status)
    except Exception:
        # Mongo itself may be the reason we crashed; the stale-job sweep will catch it.
        logger.exception("could not record final status for job %s", job_id)
