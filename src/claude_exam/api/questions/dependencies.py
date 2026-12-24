"""The question bank's service, the question a path names, and the list's parameters."""

from dataclasses import dataclass
from typing import Annotated

from bson import ObjectId
from fastapi import Depends, Query

from claude_exam.api.core import collections
from claude_exam.api.core.dependencies import DatabaseDep
from claude_exam.api.core.ids import object_id
from claude_exam.api.questions.errors import QuestionNotFound
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.service import QuestionFilters, QuestionService


async def get_question_service(db: DatabaseDep) -> QuestionService:
    """The question bank: read, search, create (`questions/service.py`)."""
    return QuestionService(QuestionRepository(db[collections.EXAMINATION]))


QuestionServiceDep = Annotated[QuestionService, Depends(get_question_service)]


async def get_question_object_id(question_id: str) -> ObjectId:
    """Path `question_id` as an ObjectId; a malformed id is a 404, not a 422."""
    return object_id(question_id, QuestionNotFound)


QuestionObjectIdDep = Annotated[ObjectId, Depends(get_question_object_id)]


async def get_examination_doc(question_id: QuestionObjectIdDep, service: QuestionServiceDep) -> dict:
    """The `examination` document of the path's `question_id` (404 `question_not_found`
    when there is none)."""
    return await service.get_document(question_id)


ExaminationDocDep = Annotated[dict, Depends(get_examination_doc)]


@dataclass
class Pagination:
    offset: int
    limit: int


async def get_pagination(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> Pagination:
    return Pagination(offset=offset, limit=limit)


PaginationDep = Annotated[Pagination, Depends(get_pagination)]


async def get_question_filters(
    source: str | None = None,
    section: str | None = None,
    assessment_type: str | None = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
) -> QuestionFilters:
    return QuestionFilters(source=source, section=section, assessment_type=assessment_type, q=q)


QuestionFiltersDep = Annotated[QuestionFilters, Depends(get_question_filters)]
