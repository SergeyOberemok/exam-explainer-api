from typing import Annotated

from fastapi import APIRouter, Depends, Query, UploadFile

from claude_exam.api.catalogs.kinds import QuestionKind
from claude_exam.api.core.security import require_api_key
from claude_exam.api.ingest.service import IngestService
from claude_exam.api.llm.dependencies import ModelIdQuery
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.pipeline.dependencies import PipelineServiceDep
from claude_exam.api.questions.dependencies import QuestionServiceDep
from claude_exam.api.questions.schemas import ImportResult

router = APIRouter(prefix="/examination", tags=["examination"], dependencies=[Depends(require_api_key)])


async def get_ingest_service(questions: QuestionServiceDep, pipeline: PipelineServiceDep) -> IngestService:
    """An upload: store the questions, then start their job (`ingest/service.py`)."""
    return IngestService(questions, pipeline)


IngestServiceDep = Annotated[IngestService, Depends(get_ingest_service)]


@router.post("/import")
async def import_practice_exam(
    file: UploadFile,
    ingest: IngestServiceDep,
    simplify: Annotated[bool, Query(description="Start the background pipeline job after import")] = True,
    manual: Annotated[
        bool,
        Query(
            description="Store the questions held for manual processing: no job starts, "
            "the game does not play them and the backfills skip them until each is "
            "processed from the evaluation page (or released by hand)"
        ),
    ] = False,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    dry_run: Annotated[
        bool,
        Query(description="Store nothing and start no job: only report what an import would do"),
    ] = False,
    kind: Annotated[
        QuestionKind | None,
        Query(
            description="Which exam the file's questions belong to. Left out, the file "
            "name must name it (architect or developer in it), else the upload is refused"
        ),
    ] = None,
) -> ImportResult:
    """
    Import a practice-exam JSON file. A question the bank already holds (same question
    text and answers) is left out, so the same file can be uploaded again. Unless
    `simplify=false`, a background job then runs the whole pipeline for each new
    question (job mode "full", `stages.STAGES`); track it via `GET /examination/jobs/{job_id}`.

    Every question of the file is stored as the exam `kind` says, or the file name
    names; it is never guessed from the questions' shape (both exams may carry a
    `SCENARIO:` paragraph). A file whose name names neither exam needs `kind` (400
    `invalid_import` otherwise).

    The result also says what the pipeline cannot do for the new questions until a
    catalog is extended (`unknown_scenarios`, `unknown_sections`). Call it with
    `dry_run=true` first to see that before anything is stored.

    With `manual=true` no job starts whatever `simplify` says: the questions are stored
    held (`pipeline_mode: "manual"`, see `hold.py`) and processed one by one from the
    evaluation page; a question is released into the game once its steps are done.
    """
    return await ingest.import_file(
        await file.read(),
        file.filename or "unknown",
        model_id=model_id,
        simplify=simplify,
        manual=manual,
        dry_run=dry_run,
        kind=kind,
    )
