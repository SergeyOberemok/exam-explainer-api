"""What the API does with the question bank: read a question, list and search them, and
store new ones (one by one, or an imported file's). The study routes serve the answer
key, so these models carry it; the game never reads them (`game/`).
"""

import re
from dataclasses import dataclass

from bson import ObjectId

from claude_exam.api.ids import object_id
from claude_exam.api.kinds import kind_of
from claude_exam.api.pipeline import hold
from claude_exam.api.questions.errors import DuplicateQuestion, QuestionNotFound
from claude_exam.api.questions.import_plan import plan_import
from claude_exam.api.questions.mappers import to_documents
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.search import build_filter, to_hit
from claude_exam.api.schemas.questions import (
    Question,
    QuestionCreate,
    QuestionPage,
    QuestionSummary,
    SearchResponse,
)


@dataclass
class QuestionFilters:
    """Exact filters of a question list; `q` is a case-insensitive substring of the
    question text."""

    source: str | None = None
    section: str | None = None
    assessment_type: str | None = None
    q: str | None = None

    def to_mongo(self) -> dict:
        query: dict = {}
        if self.source:
            query["source"] = self.source
        if self.section:
            query["section"] = self.section
        if self.assessment_type:
            query["assessment_type"] = self.assessment_type
        if self.q:
            query["prompt.question"] = {"$regex": re.escape(self.q), "$options": "i"}
        return query


def to_summary(doc: dict) -> QuestionSummary:
    return QuestionSummary(
        id=str(doc["_id"]),
        kind=kind_of(doc),
        section=doc.get("section", ""),
        assessment_type=doc.get("assessment_type", ""),
        source=doc.get("source", ""),
        question=(doc.get("prompt") or {}).get("question", ""),
    )


def to_question(doc: dict) -> Question:
    prompt = doc.get("prompt") or {}
    return Question(
        **to_summary(doc).model_dump(),
        answers=prompt.get("answers", []),
        feedbacks=prompt.get("feedbacks", []),
        correct_response=doc.get("correct_response", []),
        explanation=prompt.get("explanation", ""),
        related_lectures=doc.get("related_lectures", []),
    )


class QuestionService:
    def __init__(self, questions: QuestionRepository) -> None:
        self.questions = questions

    async def get_document(self, question_id: str | ObjectId) -> dict:
        """The stored document; `QuestionNotFound` for an unknown or malformed id."""
        doc = await self.questions.get(object_id(question_id, QuestionNotFound))
        if doc is None:
            raise QuestionNotFound()
        return doc

    async def get(self, question_id: str) -> Question:
        return to_question(await self.get_document(question_id))

    async def page(self, filters: QuestionFilters, offset: int, limit: int) -> QuestionPage:
        docs, total = await self.questions.page(filters.to_mongo(), offset, limit)
        return QuestionPage(
            items=[to_summary(doc) for doc in docs], total=total, offset=offset, limit=limit
        )

    async def search(
        self, q: str, *, section: str = "", assessment_type: str = "", limit: int = 5
    ) -> SearchResponse:
        """Questions matching `q` by the weighted text index, best first, with their key."""
        docs = await self.questions.ranked(build_filter(q, section, assessment_type), limit)
        items = [to_hit(d) for d in docs]
        return SearchResponse(items=items, total=len(items))

    async def import_documents(
        self, documents: list[dict], manual: bool = False
    ) -> tuple[list[ObjectId], dict]:
        """Store the normalized `documents` the bank does not hold yet (by `text_hash`;
        the first of each hash in the list). Returns the inserted ids and the report of
        `ingest.plan_import`. With `manual` they are stored held (`hold.py`)."""
        stored = await self.questions.stored_hashes([d["text_hash"] for d in documents])
        new, report = plan_import(documents, stored)
        if manual:
            new = [{**doc, hold.FIELD: hold.MANUAL} for doc in new]
        return await self.questions.insert_many(new), report

    async def plan(self, documents: list[dict]) -> dict:
        """The report an import of `documents` would give, storing nothing."""
        stored = await self.questions.stored_hashes([d["text_hash"] for d in documents])
        return plan_import(documents, stored)[1]

    async def create(self, body: QuestionCreate, manual: bool = False) -> Question:
        """Store one question, as an import of it would; `DuplicateQuestion` when the bank
        holds one with the same text and answers. No pipeline job starts."""
        doc = to_documents([body.as_item()], body.source, body.kind)[0][0]
        inserted, _ = await self.import_documents([doc], manual)
        if not inserted:
            raise DuplicateQuestion()
        return to_question({**doc, "_id": inserted[0]})
