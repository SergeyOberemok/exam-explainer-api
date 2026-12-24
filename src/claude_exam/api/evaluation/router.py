"""The prompt evaluation page's API: read one question with its stored records, and run
pipeline steps on it, a dry run by default (nothing written) or, with `persist`, a real one
(`evaluation/service.py`). It also lists the questions held for manual processing
(an import with `manual=true`, see `hold.py`) and releases or holds one by hand
(`pipeline/hold_service.py`).

The page itself is the build of `frontend/` (Svelte + Tailwind, `npm run build` writes it to
`api/static/evaluate/`, not tracked), served at `/evaluate/ui/`.
"""

from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from claude_exam.api.core.security import require_api_key
from claude_exam.api.evaluation.dependencies import EvaluationServiceDep
from claude_exam.api.evaluation.service import (
    EvaluationEvent,
    EvaluationOptions,
    EvaluationRunRequest,
    EvaluationService,
    EvaluationView,
)
from claude_exam.api.pipeline.dependencies import (
    HoldServiceDep,
    SimplificationLockDep,
    refuse_while_a_job_runs,
)
from claude_exam.api.pipeline.schemas.jobs import HeldQuestionList, HoldState
from claude_exam.api.questions.dependencies import ExaminationDocDep

router = APIRouter(prefix="/evaluate", tags=["evaluate"], dependencies=[Depends(require_api_key)])


@router.get("/options")
async def get_options() -> EvaluationOptions:
    """The steps (in pipeline order) and the models the page offers."""
    return EvaluationService.options()


@router.get("/questions")
async def list_held_questions(
    holds: HoldServiceDep,
    source: Annotated[
        str | None, Query(max_length=300, description="Only questions imported from this file")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> HeldQuestionList:
    """The questions held for manual processing (imported with `manual=true`), oldest
    first, each with the steps of the full pipeline it still needs."""
    return await holds.held_questions(source, limit)


@router.get("/questions/{question_id}")
async def get_evaluation(doc: ExaminationDocDep, evaluation: EvaluationServiceDep) -> EvaluationView:
    """The original question (with its key, whether it is held for manual processing and
    the steps it still needs) and what the pipeline stored for it."""
    return await evaluation.view(doc)


@router.post("/questions/{question_id}/release")
async def release_question(doc: ExaminationDocDep, holds: HoldServiceDep) -> HoldState:
    """Releases a held question into the game (and the backfills) as it is, whatever
    steps it still lacks. A real run releases it by itself once its steps are done."""
    return await holds.set(doc, False)


@router.post("/questions/{question_id}/hold")
async def hold_question(doc: ExaminationDocDep, holds: HoldServiceDep) -> HoldState:
    """Holds a question for manual processing: the game no longer plays it and the
    backfills skip it. A real run that leaves none of its required steps missing
    releases it again."""
    return await holds.set(doc, True)


def _refuse_persist_while_a_job_runs(body: EvaluationRunRequest, lock: SimplificationLockDep) -> None:
    """A real run shares the job lock, so it answers 409 instead of waiting (checked before
    the stream starts: an error inside it could no longer change the status)."""
    if body.persist:
        refuse_while_a_job_runs(lock)


@router.post(
    "/questions/{question_id}/run",
    dependencies=[Depends(_refuse_persist_while_a_job_runs)],
)
async def run_evaluation(
    body: EvaluationRunRequest, doc: ExaminationDocDep, evaluation: EvaluationServiceDep
) -> AsyncIterable[EvaluationEvent]:
    """Runs `stages` in order; streams JSON Lines, one per step as it finishes.

    By default a dry run from the stored records: writes nothing. With `persist` it is a
    real run that writes the records (any step of the `full` job; 409 while a job runs)."""
    async for event in evaluation.run(doc, body):
        yield event
