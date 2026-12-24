"""What the API does with the pipeline: queue a job for questions, choose the questions
a backfill works on, run one step for one question, and read a job back.

The routes call this; it calls the job runner (`batch`) and the repositories (`Stores`,
`JobRepository`). Starting the pipeline after an import is explicit: the ingest
(`ingest/service.py`) calls `start_job`.
"""

import asyncio
from collections.abc import AsyncIterator

from bson import ObjectId
from fastapi import BackgroundTasks

from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.pipeline import switches
from claude_exam.api.pipeline.batch import run_simplification_job, run_step
from claude_exam.api.pipeline.errors import StepDisabled
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.schemas.jobs import BackfillStarted, JobMode, JobStage, SimplificationJob
from claude_exam.api.pipeline.stages import missing_stages
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions import hold


class PipelineService:
    def __init__(
        self,
        stores: Stores,
        jobs: JobRepository,
        llm: InterrogationService,
        lock: asyncio.Semaphore,
        concurrency: int = 1,
        background_tasks: BackgroundTasks | None = None,
    ) -> None:
        self.stores, self.jobs, self.llm, self.lock = stores, jobs, llm, lock
        self.concurrency, self.background_tasks = concurrency, background_tasks

    async def start_job(
        self,
        source: str,
        question_ids: list[ObjectId],
        model_id: ModelId,
        mode: JobMode,
        only_missing: bool = False,
    ) -> str | None:
        """Queue a job for `question_ids`, run after the response is sent; returns its
        id (None when there are no questions)."""
        if not question_ids:
            return None
        if self.background_tasks is None:
            raise RuntimeError("start_job needs the request's BackgroundTasks")
        job_id = await self.jobs.create(source, model_id, len(question_ids), mode, only_missing)
        self.background_tasks.add_task(
            run_simplification_job,
            self.stores,
            self.jobs,
            self.llm,
            self.lock,
            job_id,
            question_ids,
            model_id,
            mode,
            only_missing,
            self.concurrency,
        )
        return str(job_id)

    async def run_job_now(
        self,
        source: str,
        question_ids: list[ObjectId],
        model_id: ModelId,
        mode: JobMode = "full",
        only_missing: bool = False,
        stages: tuple[JobStage, ...] | None = None,
    ) -> SimplificationJob:
        """Run a job to its end (the evaluation page's saving run, `run_pipeline.py`) and
        return it as stored."""
        job_id = await self.jobs.create(source, model_id, len(question_ids), mode, only_missing)
        await run_simplification_job(
            self.stores,
            self.jobs,
            self.llm,
            self.lock,
            job_id,
            question_ids,
            model_id,
            mode,
            only_missing,
            1,
            stages,
        )
        return await self.jobs.read(job_id)

    async def get_job(self, job_id: str) -> SimplificationJob:
        """The job; 404 `job_not_found` for an unknown or malformed id."""
        return await self.jobs.read(job_id)

    async def run_step(
        self,
        stage: JobStage,
        doc: dict,
        model_id: ModelId = DEFAULT_MODEL,
        max_tokens: int | None = None,
        restage: bool = False,
    ):
        """Run one step for one question now (the single-step routes) and return what it
        stored. The caller holds the job lock. A step built in code (entities, briefing,
        compose) ignores the model arguments; only the frame reads `restage`. 409
        `step_disabled` for a step switched off (`switches.DISABLED`)."""
        if switches.is_disabled(stage):
            raise StepDisabled(f"step {stage!r} is switched off (PIPELINE_DISABLED_STEPS)")
        return await run_step(stage, self.llm, self.stores, doc, model_id, max_tokens, restage)

    async def backfill(
        self,
        mode: JobMode,
        model_id: ModelId,
        *,
        label: str,
        only_missing: bool = True,
        include_manual: bool = False,
        query: dict | None = None,
        limit: int | None = None,
        decomposed_only: bool = False,
    ) -> BackfillStarted:
        """Start a `mode` job for the stored questions matching `query` (held ones only
        with `include_manual`; with `decomposed_only`, only questions with a
        decomposition record). With `only_missing`, only those that still need a step of
        `mode` (`missing_stages`). At most `limit` questions. A mode named after a step
        switched off (`switches.DISABLED`) is 409 `step_disabled`."""
        if switches.is_disabled(mode):
            raise StepDisabled(f"step {mode!r} is switched off (PIPELINE_DISABLED_STEPS)")
        question_ids: list[ObjectId] = []
        async for doc in self._candidates(query or {}, include_manual, decomposed_only):
            if only_missing and not await missing_stages(mode, self.stores, doc):
                continue
            question_ids.append(doc["_id"])
            if limit is not None and len(question_ids) >= limit:
                break
        job_id = await self.start_job(label, question_ids, model_id, mode, only_missing)
        return BackfillStarted(job_id=job_id, total=len(question_ids))

    async def _candidates(
        self, query: dict, include_manual: bool, decomposed_only: bool
    ) -> AsyncIterator[dict]:
        if not decomposed_only:
            async for doc in self.stores.examination.find(hold.with_hold(query, include_manual)):
                yield doc
            return
        # Here `query` can only be plain field equality (such as a `source`).
        async for question_id in self.stores.decomposition.question_ids():
            object_id = object_id_or_none(question_id)
            doc = await self.stores.examination.get(object_id) if object_id else None
            if doc is None or any(doc.get(k) != v for k, v in query.items()):
                continue
            if hold.is_held(doc) and not include_manual:
                continue
            yield doc
