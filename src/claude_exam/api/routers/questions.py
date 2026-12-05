"""The question bank: list, read and create questions (`questions/service.py`). There is no
update or delete. The text search of the bank is `/v1/search/questions`
(`routers/search.py`)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from claude_exam.api.dependencies import (
    PaginationDep,
    QuestionFiltersDep,
    QuestionServiceDep,
)
from claude_exam.api.schemas.questions import Question, QuestionCreate, QuestionPage
from claude_exam.api.security import require_api_key

# Returns the answer key and feedback, so it needs the API key when one is configured.
router = APIRouter(
    prefix="/questions", tags=["questions"], dependencies=[Depends(require_api_key)]
)


@router.get("/")
async def list_questions(
    service: QuestionServiceDep, pagination: PaginationDep, filters: QuestionFiltersDep
) -> QuestionPage:
    """Questions in id order, filtered, one page at a time."""
    return await service.page(filters, pagination.offset, pagination.limit)


@router.get("/{question_id}")
async def get_question(question_id: str, service: QuestionServiceDep) -> Question:
    """One question with its answer key, feedback and explanation (404
    `question_not_found`)."""
    return await service.get(question_id)


@router.post("/", status_code=201)
async def create_question(
    body: QuestionCreate,
    service: QuestionServiceDep,
    manual: Annotated[
        bool,
        Query(
            description="Store it held for manual processing: the game does not play it "
            "and the backfills skip it until it is processed from the evaluation page"
        ),
    ] = False,
) -> Question:
    """Store one question as an import of it would (HTML stripped, `text_hash` set); 409
    `question_duplicate` when the bank holds one with the same text and answers. No
    pipeline job starts: run the pipeline backfill, or process it from the evaluation
    page."""
    return await service.create(body, manual)
