"""MongoDB access for the questions a player has learned (`learned_questions`).

A player is anonymous: the game makes up a random id on its first launch and sends it
with each round (`GameRoundRequest.player_id`). A question is learned when a round of
that player records a correct scored answer for it (`AnswerService.answer`); a "new only"
round then leaves it out, until the player resets what they learned.

A `learned_questions` document:

    {
      "player_id": str,            # the game's id (`PLAYER_ID_PATTERN`)
      "question_id": str,          # unique per player
      "kind": str,                 # the question's exam, for the counts and a reset by exam
      "text_hash": str,            # the question's text when it was learned ("" or missing
                                   # in marks made before: taken as the current text)
      "learned_at": datetime,      # the first correct answer
    }

A mark counts only while its question has the text it was learned on
(`learned_repository.current_learned`): a corrected question is new again, and answering it
correctly marks it for the new text.

It never expires: only the player's reset removes it. A reset also records when it
happened (`learned_resets`: `{player_id, kind, reset_at}`, `kind` "" for every exam), so
a repeat of an answer given before it (a retry, a read-back) doesn't mark the question
again (`PlayerService.mark_learned`).
"""

from datetime import datetime

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core.clock import utc_now


class LearnedRepository:
    def __init__(self, learned: AsyncCollection, resets: AsyncCollection | None = None) -> None:
        self.learned = learned
        self.resets = resets

    async def mark(self, player_id: str, question_id: str, kind: str, text_hash: str = "") -> None:
        """Marks a question learned for the text `text_hash`; marking it again only brings
        the text up to date (an upsert keyed by player and question, so a retried answer
        can't make a second record; `learned_at` stays the first time)."""
        await self.learned.find_one_and_update(
            {"player_id": player_id, "question_id": question_id},
            {"$set": {"kind": kind, "text_hash": text_hash}, "$setOnInsert": {"learned_at": utc_now()}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def marks(self, player_id: str) -> list[dict]:
        """Every mark of the player, of any exam: `question_id`, `kind`, `text_hash`.
        Whether each still counts is the caller's (`learned_repository.current_learned`)."""
        cursor = self.learned.find(
            {"player_id": player_id}, {"_id": 0, "question_id": 1, "kind": 1, "text_hash": 1}
        )
        return [
            {
                "question_id": str(d["question_id"]),
                "kind": d.get("kind") or "",
                "text_hash": d.get("text_hash") or "",
            }
            for d in await cursor.to_list()
        ]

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


async def current_learned(learned: LearnedRepository, cards, player_id: str) -> dict[str, str]:
    """The player's marks that still count, as question id -> exam: the question has a
    game document whose text is the one learned (a mark or a document without a hash
    counts, like a round's entry). `cards` is a `CardRepository` (its `texts`)."""
    marks = await learned.marks(player_id)
    if not marks:
        return {}
    texts = await cards.texts([m["question_id"] for m in marks])
    return {
        m["question_id"]: m["kind"]
        for m in marks
        if m["question_id"] in texts
        and (not m["text_hash"] or not texts[m["question_id"]] or m["text_hash"] == texts[m["question_id"]])
    }
