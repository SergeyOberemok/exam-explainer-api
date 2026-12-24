"""The bases of the repositories: one record per question, keyed by `question_id` (the
examination `_id` as a string), and a collection of one document."""

from collections.abc import AsyncIterator
from datetime import datetime

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.errors import RecordChanged


def upsert_fields(fields: dict, now: datetime) -> dict:
    """The update that stores `fields` on a record, stamping `updated_at` (and
    `created_at` when the record is new)."""
    return {"$set": {**fields, "updated_at": now}, "$setOnInsert": {"created_at": now}}


class RecordRepository:
    """One collection of per-question records."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self, question_id: str) -> dict | None:
        return await self.collection.find_one({"question_id": question_id})

    async def find(self, query: dict | None = None) -> AsyncIterator[dict]:
        """The records matching `query` (all by default)."""
        async for record in self.collection.find(query or {}):
            yield record

    async def question_ids(self, query: dict | None = None) -> AsyncIterator[str]:
        """The question ids of the records matching `query` (all by default); a record
        without one is left out."""
        async for record in self.collection.find(query or {}, {"question_id": 1}):
            if record.get("question_id"):
                yield record["question_id"]

    async def upsert(self, question_id: str, fields: dict) -> dict:
        """Write `fields` on the record of `question_id`, creating it when there is
        none; returns the record as stored."""
        return await self.collection.find_one_and_update(
            {"question_id": question_id},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def set_if_unchanged(self, record: dict, fields: dict, conflict: str) -> dict:
        """Write `fields` on `record` unless it was rewritten since it was read (then
        `RecordChanged` with `conflict` as its detail); returns the record as stored."""
        stored = await self.collection.find_one_and_update(
            {"question_id": record["question_id"], "updated_at": record["updated_at"]},
            {"$set": {**fields, "updated_at": utc_now()}},
            return_document=ReturnDocument.AFTER,
        )
        if stored is None:
            raise RecordChanged(conflict)
        return stored

    async def delete(self, question_id: str) -> None:
        await self.collection.delete_one({"question_id": question_id})


class SingleDocumentRepository:
    """A collection that holds one document, under a fixed `key`."""

    KEY = "claude"
    # What `replace` stores and a push compares.
    FIELDS: tuple[str, ...] = ()

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self) -> dict | None:
        return await self.collection.find_one({"key": self.KEY})

    async def replace(self, fields: dict) -> dict:
        """Store the document's `FIELDS`, keeping `created_at`."""
        return await self.collection.find_one_and_update(
            {"key": self.KEY},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
