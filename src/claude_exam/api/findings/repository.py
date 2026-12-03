"""MongoDB access to the vault's findings: the only code that touches `problems` and
`question_findings`.

A problem (`problems`, unique `key`, and title where it is a string):

    {
      "_id": ObjectId,
      "key": str,               # stable slug, made from the first title; never changes
      "title": str,             # the hub's page name in the vault
      "order": int,             # position in the vault's Wiki/problems.json
      "summary": str,
      "question_ids": [str],    # examination ids; a question may be in several problems
      "see": [str],             # related vault pages, by name
      "synthesis": str,         # the hub's `## Synthesis` (markdown, without the heading)
      "created_at", "updated_at": datetime,
    }

A question's findings (`question_findings`, one per `question_id`, unique title):

    {"question_id": str, "title": str, "tags": [str], "created_at", "updated_at"}
"""

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.clock import utc_now
from claude_exam.api.pipeline.records import RecordRepository, upsert_fields


class QuestionFindingsRepository(RecordRepository):
    """`question_findings`: a question's title and tags from the vault."""

    async def all(self) -> dict[str, dict]:
        """Every record, by question id."""
        return {r["question_id"]: r async for r in self.find()}

    async def clear_titles(self, question_ids: list[str]) -> None:
        """Remove these records' titles (the first step of a push that renames, so titles
        can swap without a unique-index clash); the push then sets the new ones."""
        if question_ids:
            await self.collection.update_many({"question_id": {"$in": question_ids}}, {"$unset": {"title": ""}})


class ProblemRepository:
    """`problems`: the problem groups of the vault."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def all(self) -> list[dict]:
        """Every problem, in the vault's order."""
        docs = [d async for d in self.collection.find({})]
        return sorted(docs, key=lambda d: (d.get("order", 0), d.get("key", "")))

    async def get(self, key: str) -> dict | None:
        return await self.collection.find_one({"key": key})

    async def with_question(self, question_id: str) -> list[dict]:
        """The problems listing `question_id`, in the vault's order."""
        docs = [d async for d in self.collection.find({"question_ids": question_id})]
        return sorted(docs, key=lambda d: (d.get("order", 0), d.get("key", "")))

    async def upsert(self, key: str, fields: dict) -> dict:
        return await self.collection.find_one_and_update(
            {"key": key},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def set_order(self, key: str, order: int) -> None:
        """Move a problem without counting it as changed (`updated_at` is kept)."""
        await self.collection.update_one({"key": key}, {"$set": {"order": order}})

    async def clear_titles(self, keys: list[str]) -> None:
        """Remove these problems' titles before a push renames them (see
        `QuestionFindingsRepository.clear_titles`)."""
        if keys:
            await self.collection.update_many({"key": {"$in": keys}}, {"$unset": {"title": ""}})

    async def delete(self, keys: list[str]) -> None:
        if keys:
            await self.collection.delete_many({"key": {"$in": keys}})
