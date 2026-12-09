"""MongoDB access for the questions a player has learned (`learned_questions`).

A player is anonymous: the game makes up a random id on its first launch and sends it
with each round (`GameRoundRequest.player_id`). A question is learned when a round of
that player records a correct scored answer for it (`CardService.answer`); a "new only"
round then leaves it out, until the player resets what they learned.

A `learned_questions` document:

    {
      "player_id": str,            # the game's id (`PLAYER_ID_PATTERN`)
      "question_id": str,          # unique per player
      "kind": str,                 # the question's exam, for the counts and a reset by exam
      "learned_at": datetime,      # the first correct answer
    }

It never expires: only the player's reset removes it. A reset also records when it
happened (`learned_resets`: `{player_id, kind, reset_at}`, `kind` "" for every exam), so
a repeat of an answer given before it (a retry, a read-back) doesn't mark the question
again (`CardService._mark_learned`).
"""

from datetime import datetime

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.clock import utc_now
from claude_exam.api.kinds import KINDS


class LearnedRepository:
    def __init__(self, learned: AsyncCollection, resets: AsyncCollection | None = None) -> None:
        self.learned = learned
        self.resets = resets

    async def mark(self, player_id: str, question_id: str, kind: str) -> None:
        """Marks a question learned; marking it again changes nothing (an upsert keyed by
        player and question, so a retried answer can't make a second record)."""
        await self.learned.find_one_and_update(
            {"player_id": player_id, "question_id": question_id},
            {"$setOnInsert": {"kind": kind, "learned_at": utc_now()}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def ids(self, player_id: str) -> list[str]:
        """Every question the player has learned, of any exam."""
        cursor = self.learned.find({"player_id": player_id}, {"question_id": 1})
        return [str(d["question_id"]) for d in await cursor.to_list()]

    async def counts(self, player_id: str) -> dict[str, int]:
        """How many questions the player has learned per exam (every exam listed)."""
        counts = dict.fromkeys(KINDS, 0)
        cursor = self.learned.find({"player_id": player_id}, {"kind": 1})
        for doc in await cursor.to_list():
            kind = doc.get("kind") or ""
            if kind in counts:
                counts[kind] += 1
        return counts

    async def clear(self, player_id: str, kind: str = "") -> None:
        """Forgets what the player learned: every exam, or only `kind`. The time is kept
        first, so an answer repeated while the marks are deleted is already too old."""
        if self.resets is not None:
            await self.resets.find_one_and_update(
                {"player_id": player_id, "kind": kind or ""},
                {"$set": {"reset_at": utc_now()}},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        query: dict = {"player_id": player_id}
        if kind:
            query["kind"] = kind
        await self.learned.delete_many(query)

    async def last_reset(self, player_id: str, kind: str) -> datetime | None:
        """When the player last forgot what they learned of `kind` (by a reset of that exam
        or of every exam); None if never."""
        if self.resets is None:
            return None
        cursor = self.resets.find({"player_id": player_id}, {"kind": 1, "reset_at": 1})
        times = [
            d["reset_at"]
            for d in await cursor.to_list()
            if (d.get("kind") or "") in ("", kind) and d.get("reset_at") is not None
        ]
        return max(times, default=None)
