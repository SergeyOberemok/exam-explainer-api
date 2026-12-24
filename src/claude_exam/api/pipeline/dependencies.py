"""The pipeline's services over the request's database, and the lock its jobs share."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import BackgroundTasks, Depends, Request

from claude_exam.api.core.dependencies import DatabaseDep
from claude_exam.api.llm.dependencies import LlmDep
from claude_exam.api.pipeline.errors import JobRunning
from claude_exam.api.pipeline.hold_service import HoldService
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.records_service import QuestionRecords
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stores import Stores


async def get_simplification_lock(request: Request) -> asyncio.Semaphore:
    return request.app.state.simplification_lock


SimplificationLockDep = Annotated[asyncio.Semaphore, Depends(get_simplification_lock)]


def refuse_while_a_job_runs(lock: asyncio.Semaphore) -> None:
    """A route that asks the model on its own shares the job lock, so it never adds model
    load on top of a running job: while one runs it answers 409 instead of waiting."""
    if lock.locked():
        raise JobRunning()


async def hold_job_lock(lock: SimplificationLockDep) -> AsyncIterator[None]:
    """Holds the job lock for the route's body (409 while a job runs)."""
    refuse_while_a_job_runs(lock)
    async with lock:
        yield


# `scope="function"`: the lock is released when the route returns, before the response
# is sent.
ExclusiveRunDep = Annotated[None, Depends(hold_job_lock, scope="function")]


async def get_pipeline_concurrency(request: Request) -> int:
    """Questions a pipeline job works on at the same time (`PIPELINE_CONCURRENCY`)."""
    return getattr(request.app.state, "pipeline_concurrency", 1)


async def get_stores(db: DatabaseDep) -> Stores:
    """Every repository a pipeline job reads and writes (`pipeline/stores.py`)."""
    return Stores.from_db(db)


StoresDep = Annotated[Stores, Depends(get_stores)]


async def get_question_records(stores: StoresDep) -> QuestionRecords:
    """Reads what the pipeline stored for a question (`pipeline/records_service.py`)."""
    return stores.records


QuestionRecordsDep = Annotated[QuestionRecords, Depends(get_question_records)]


async def get_pipeline_service(
    db: DatabaseDep,
    stores: StoresDep,
    llm: LlmDep,
    lock: SimplificationLockDep,
    concurrency: Annotated[int, Depends(get_pipeline_concurrency)],
    background_tasks: BackgroundTasks,
) -> PipelineService:
    """Jobs, backfills and single steps (`pipeline/service.py`)."""
    return PipelineService(stores, JobRepository.from_db(db), llm, lock, concurrency, background_tasks)


PipelineServiceDep = Annotated[PipelineService, Depends(get_pipeline_service)]


async def get_hold_service(stores: StoresDep) -> HoldService:
    """Holding and releasing questions (`pipeline/hold_service.py`)."""
    return HoldService(stores)


HoldServiceDep = Annotated[HoldService, Depends(get_hold_service)]
