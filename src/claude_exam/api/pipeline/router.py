from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from claude_exam.api.content.schemas import DecompositionRecord
from claude_exam.api.core.ids import OBJECT_ID_PATTERN
from claude_exam.api.core.security import require_api_key
from claude_exam.api.llm.dependencies import MaxTokensQuery, ModelIdQuery
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.pipeline.dependencies import ExclusiveRunDep, PipelineServiceDep, QuestionRecordsDep
from claude_exam.api.pipeline.schemas.jobs import BackfillStarted, SimplificationJob
from claude_exam.api.pipeline.schemas.records import QuestionStory
from claude_exam.api.pipeline.step_routes import IncludeManualQuery, LimitQuery, add_routes
from claude_exam.api.questions.dependencies import ExaminationDocDep, QuestionObjectIdDep

# Study/admin routes: they need the API key when one is configured. Each route is one
# call of a service: `PipelineService` (jobs, backfills, single steps) or `QuestionRecords`
# (reading what the pipeline stored). The upload is `ingest/router.py`.
router = APIRouter(prefix="/examination", tags=["examination"], dependencies=[Depends(require_api_key)])
add_routes(router)


@router.get("/{question_id}/decomposition")
async def get_question_decomposition(
    question_id: QuestionObjectIdDep, records: QuestionRecordsDep
) -> DecompositionRecord:
    """The stored decomposition of one question and what is built on it (404
    `missing_input` when it has none, or only one of an older shape). Includes what was
    written with the answer key (the analogy's payoff)."""
    return await records.decomposition_record(str(question_id))


@router.post("/objectives/backfill", status_code=202)
async def backfill_objectives(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions already tagged with the current catalog and prompt"),
    ] = True,
    section: Annotated[
        str | None, Query(max_length=200, description="Only questions of this section")
    ] = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job that tags questions with learning objectives (by default
    only those not tagged yet, or tagged before the objective catalog or the prompt
    last changed, so running it again after editing the catalog redoes everything);
    track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "objectives",
        model_id,
        label="objectives-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"section": section} if section else None,
        limit=limit,
    )


@router.post("/{question_id}/frame")
async def write_question_frame(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
    restage: Annotated[
        bool,
        Query(description="Let the key-free frame re-place a model-written stage (never a seed's)"),
    ] = False,
) -> QuestionStory:
    """
    (Re)frame one question through the model, key-free: the beat shown before it and,
    without a usable story record (or with `restage`, for one a model wrote), its stage
    (and chapter), on its `question_story` record (`frame.py`). The leak gate reads the
    decomposition when there is one. Compose the question afterwards for the game to see
    a new stage. 422 for a scenario paragraph no chapter claims; 409 while a job runs.
    """
    return await pipeline.run_step("frame", doc, model_id, max_tokens, restage)


@router.get("/jobs/{job_id}")
async def get_simplification_job(
    job_id: Annotated[str, Path(pattern=OBJECT_ID_PATTERN, description="The job's id")],
    pipeline: PipelineServiceDep,
) -> SimplificationJob:
    """A job's progress (404 `job_not_found`; 422 for an id that is not 24 hex digits)."""
    return await pipeline.get_job(job_id)
