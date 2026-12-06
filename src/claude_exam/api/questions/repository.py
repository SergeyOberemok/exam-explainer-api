"""MongoDB access to the question bank, the `examination` collection.

A question document (as `mappers.to_documents` stores an imported item; validated as
`schemas.questions.ExamQuestion`):

    {
      "_id": ObjectId,
      "kind": "architect" | "developer",      # the discriminator (`kinds.py`); absent on
                                              # documents older than it: "architect"
      "source": str,                          # the imported file, or "api"
      "section", "assessment_type": str,
      "prompt": {"question": str, "answers": [str], "feedbacks": [str], "explanation": str},
      "correct_response": [str],              # answer letters: "a", "b", ...
      "related_lectures": [...],
      "text_hash": str,                       # unique (sparse): question text and answers
      "pipeline_mode": "manual",              # only while held (`pipeline/hold.py`)
    }
"""

from collections.abc import AsyncIterator

from bson import ObjectId
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import BulkWriteError, DuplicateKeyError

from claude_exam.api.ids import object_id_or_none
from claude_exam.api.pipeline import hold
from claude_exam.api.questions.errors import DuplicateQuestion

# MongoDB's relevance score of a `$text` match.
SCORE = {"$meta": "textScore"}
_DUPLICATE_KEY = 11000


class QuestionRepository:
    def __init__(self, examination: AsyncCollection) -> None:
        self.examination = examination

    async def get(self, object_id: ObjectId) -> dict | None:
        return await self.examination.find_one({"_id": object_id})

    async def exists(self, question_id: str) -> bool:
        object_id = object_id_or_none(question_id)
        if object_id is None:
            return False
        found = await self.examination.find_one({"_id": object_id}, {"_id": 1})
        return found is not None

    async def existing_ids(self, question_ids: list[str]) -> set[str]:
        """Which of `question_ids` the bank holds (a malformed id is not held)."""
        object_ids = [o for o in map(object_id_or_none, question_ids) if o is not None]
        cursor = self.examination.find({"_id": {"$in": object_ids}}, {"_id": 1})
        return {str(doc["_id"]) async for doc in cursor}

    async def page(self, query: dict, offset: int, limit: int) -> tuple[list[dict], int]:
        """The matching questions in id order, `offset` and `limit` applied, and how many
        match in all."""
        cursor = self.examination.find(query).sort("_id", 1).skip(offset).limit(limit)
        docs = await cursor.to_list()
        return docs, await self.examination.count_documents(query)

    async def ranked(self, flt: dict, limit: int) -> list[dict]:
        """The questions of a `$text` filter, best match first, each with its `score`."""
        cursor = self.examination.find(flt, {"score": SCORE}).sort({"score": SCORE}).limit(limit)
        return await cursor.to_list()

    async def find(self, query: dict, limit: int | None = None) -> AsyncIterator[dict]:
        """The matching questions in id order (at most `limit`)."""
        cursor = self.examination.find(query).sort("_id", 1)
        if limit is not None:
            cursor = cursor.limit(limit)
        async for doc in cursor:
            yield doc

    async def count(self, query: dict) -> int:
        return await self.examination.count_documents(query)

    async def stored_hashes(self, hashes: list[str]) -> set[str]:
        """Which of `hashes` (`text_hash`) the bank already holds."""
        cursor = self.examination.find({"text_hash": {"$in": hashes}}, {"text_hash": 1})
        return {doc["text_hash"] async for doc in cursor}

    async def insert_many(self, docs: list[dict]) -> list[ObjectId]:
        """Insert new questions; one whose `text_hash` was stored meanwhile (the unique
        index) is `DuplicateQuestion`."""
        if not docs:
            return []
        try:
            return list((await self.examination.insert_many(docs)).inserted_ids)
        except DuplicateKeyError as exc:
            raise DuplicateQuestion() from exc
        except BulkWriteError as exc:
            if any(e.get("code") == _DUPLICATE_KEY for e in exc.details.get("writeErrors", [])):
                raise DuplicateQuestion() from exc
            raise

    async def without_text_hash(self) -> AsyncIterator[dict]:
        """The questions stored before the import kept a `text_hash` (their `prompt` only)."""
        async for doc in self.examination.find({"text_hash": None}, {"prompt": 1}):
            yield doc

    async def set_text_hash(self, object_id: ObjectId, value: str) -> None:
        """`DuplicateKeyError` when another stored question has the same hash."""
        await self.examination.update_one({"_id": object_id}, {"$set": {"text_hash": value}})

    async def correct_prompt(
        self, object_id: ObjectId, prompt: dict, text_hash: str, expected_hash: str
    ) -> bool:
        """Replace a question's `prompt` (and its `text_hash`) after a reviewed correction
        (`scripts/correct_questions.py`, the one caller): the only change to a stored
        question's text. Conditional on the stored hash still being `expected_hash`, so a
        correction applies once; False when it did not apply. `DuplicateKeyError` when
        another question has the new hash. A changed hash outdates every record written
        for the old text; the pipeline writes them again."""
        before = await self.examination.find_one_and_update(
            {"_id": object_id, "text_hash": expected_hash},
            {"$set": {"prompt": prompt, "text_hash": text_hash}},
        )
        return before is not None

    async def set_missing_kinds(self, kind: str) -> int:
        """Give `kind` to every question stored before the field existed; how many."""
        result = await self.examination.update_many(
            {"kind": {"$exists": False}}, {"$set": {"kind": kind}}
        )
        return result.modified_count

    async def set_hold(self, object_id: ObjectId, held: bool) -> None:
        """Hold a question for manual processing, or release it (`pipeline/hold.py`)."""
        update = {"$set": {hold.FIELD: hold.MANUAL}} if held else {"$unset": {hold.FIELD: ""}}
        await self.examination.update_one({"_id": object_id}, update)

    async def release(self, object_id: ObjectId) -> None:
        """Release a held question (a no-op for one that is not held)."""
        await self.examination.update_one(
            {"_id": object_id, **hold.HELD}, {"$unset": {hold.FIELD: ""}}
        )
