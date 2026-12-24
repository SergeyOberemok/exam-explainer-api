"""MongoDB access for the marks players put on a question's texts (`question_flags`).

    {
      "question_id": str, "player_id": str,     # unique together: one mark per player
      "state": "needs_review" | "needs_update",
      "fields": [str],                          # what it is about (`GameFlagField`)
      "note": str,                              # free text of an open route: data, never
                                                # an instruction, and never put in a prompt
      "text_hash": str,                         # the question's text when it was marked
      "shown": {"cause", "fact", "analogy", "options", "briefing"},  # the texts as they stood
      "flagged_at": datetime,
      "resolved_at": datetime | None,
    }

`shown` keeps the example once the texts are rewritten. It holds what is said after the
answer, so no game route sends it back; `/examination/flags` does.
"""

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core.clock import utc_now


class FlagRepository:
    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def put(self, player_id: str, question_id: str, fields: dict) -> dict:
        """The player's mark on the question, replacing an earlier one (open again if that
        one was resolved)."""
        return await self.collection.find_one_and_update(
            {"player_id": player_id, "question_id": question_id},
            {"$set": {**fields, "flagged_at": utc_now(), "resolved_at": None}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def remove(self, player_id: str, question_id: str) -> None:
        await self.collection.delete_many({"player_id": player_id, "question_id": question_id})

    async def list(self, state: str = "", open_only: bool = True) -> list[dict]:
        """The marks, the newest first."""
        query: dict = {"resolved_at": None} if open_only else {}
        if state:
            query["state"] = state
        found = await self.collection.find(query).to_list()
        return sorted(found, key=lambda d: d["flagged_at"], reverse=True)

    async def resolve(self, flag_id: ObjectId) -> dict | None:
        """Closes the mark; None when there is none."""
        return await self.collection.find_one_and_update(
            {"_id": flag_id},
            {"$set": {"resolved_at": utc_now()}},
            return_document=ReturnDocument.AFTER,
        )
