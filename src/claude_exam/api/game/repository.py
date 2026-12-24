"""MongoDB access for the game rounds. The service decides; this class only reads and writes.

A `game_rounds` document:

    {
      "created_at": datetime,
      "touched_at": datetime,                 # last write or resume; TTL index: dropped
                                              # ROUND_TTL_SECONDS after it
      "filters": {"section": str, "assessment_type": str, "objective": str,
                  "scenario": str, "stage": str, "ordered": bool,
                  "walk": "story" | "route", "problem": str,
                  "problems": [str], "domain": str, "tag": str, "kind": str,
                  "max_answers": int,
                  "ids": [question_id, ...]},     # only with a problem, a domain or a tag
                                              # an empty round (freeflow) has only
                                              # {"empty": true, "kind": "", "max_answers"};
                                              # older rounds lack the later fields;
                                              # "player" (the anonymous player id, "" for
                                              # none) and "new_only" (leave out what the
                                              # player learned) too, and "guide" (send
                                              # the cards' guides)
      "questions": {question_id: {correct, correct_indices, count, key, text_hash}},
                                              # never sent before answering; `text_hash`:
                                              # the text the key belongs to (rounds made
                                              # before it have none); `correct` is the first
                                              # correct answer, `correct_indices` all of them
                                              # (entries made before it have only `correct`)
      "question_ids": [question_id, ...],     # every question in the round, in the order added
      "batches": [[question_id, ...], ...],   # batch 0 is the start; each later one is one /batches call
      "answers": {question_id: answer_index}, # the scored answer; for a multi-select
                                              # question its first pick, set by the pick
                                              # that scores it
      "picks": {question_id: [index, ...]},   # multi-select questions only: every pick, in
                                              # order (the first `len(correct_indices)` scored)
      "eliminated": {question_id: [index, index]},
      "fifty_fifty_remaining": int,
      "correct_streak": int,                  # correct answers in a row, towards the next charge
      "secrets": [question_id, ...],          # the board's secret crates (none in freeflow);
                                              # older rounds lack the four Reveal fields
      "secrets_earned": [question_id, ...],   # secret crates whose skill was earned
      "reveal_remaining": int,                # Reveal charges (one per skill earned)
      "revealed": {question_id: index},       # the correct answer a Reveal showed
      "device": str,                          # the device's board save (`BoardProgress`
                                              # JSON), opaque; only once a device saved it
      "device_saved_at": datetime,            # when it was saved
    }

A player's saved rounds are listed by `filters.player` and `device_saved_at` (index), so a
reinstalled game (same player id) finds its boards again.

`question_id` keys are validated ObjectId hex strings (`GameQuestionId`), so they are safe
inside field paths.
"""

from datetime import datetime

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core.clock import utc_now
from claude_exam.api.game.domain import (
    FIFTY_FIFTY_CHARGES,
    MAX_ROUND_QUESTIONS,
    STREAK_FOR_CHARGE,
)

# The round's 50/50 charges and streak, and its Reveal charges and secret crates, as
# every answer result reports them.
# What a result says of the round beside the question: `guide` decides what it leaves out
# (`cards.told_by_guide`).
RESULT_FIELDS = {"filters.guide": 1}

CHARGE_FIELDS = {
    "fifty_fifty_remaining": 1,
    "correct_streak": 1,
    "reveal_remaining": 1,
    "secrets": 1,
    "secrets_earned": 1,
}


class RoundRepository:
    """Reads and writes `game_rounds`. Every write is one conditional update, so concurrent
    requests for the same round can't both apply; `None`/`False` means the condition failed
    and the caller reads the round to find out why."""

    def __init__(self, rounds: AsyncCollection) -> None:
        self.rounds = rounds

    async def create(self, filters: dict, entries: dict[str, dict], secrets: list[str] | None = None) -> str:
        ids = list(entries)
        now = utc_now()
        result = await self.rounds.insert_one(
            {
                "created_at": now,
                "touched_at": now,
                "filters": filters,
                "questions": entries,
                "question_ids": ids,
                "batches": [ids],
                "answers": {},
                "picks": {},
                "eliminated": {},
                "fifty_fifty_remaining": FIFTY_FIFTY_CHARGES,
                "correct_streak": 0,
                "secrets": list(secrets or []),
                "secrets_earned": [],
                "reveal_remaining": 0,
                "revealed": {},
            }
        )
        return str(result.inserted_id)

    async def resume(self, round_id: ObjectId) -> dict | None:
        """The whole round, keys included (the service sends only the answered ones),
        marked as played now so it doesn't expire; None if no round."""
        return await self.rounds.find_one_and_update(
            {"_id": round_id},
            {"$set": {"touched_at": utc_now()}},
            return_document=ReturnDocument.AFTER,
        )

    async def save_device(self, round_id: ObjectId, progress: str) -> datetime | None:
        """Keeps the device's board save on the round (replacing the last one); saving
        counts as playing, so the round doesn't expire. The time saved; None if no round."""
        now = utc_now()
        doc = await self.rounds.find_one_and_update(
            {"_id": round_id},
            {"$set": {"device": progress, "device_saved_at": now, "touched_at": now}},
            projection={"_id": 1},
        )
        return None if doc is None else now

    async def forget_device(self, round_id: ObjectId) -> bool:
        """Drops the device's board save (a finished or deleted game), so a reinstalled
        game doesn't list it; the round itself stays. False if no round."""
        doc = await self.rounds.find_one_and_update(
            {"_id": round_id},
            {"$unset": {"device": "", "device_saved_at": ""}},
            projection={"_id": 1},
        )
        return doc is not None

    async def saved_for_player(self, player_id: str, limit: int) -> list[dict]:
        """The player's rounds a device saved, the most recently saved first: `_id`,
        `device`, `device_saved_at`."""
        cursor = (
            self.rounds.find(
                {"filters.player": player_id, "device": {"$exists": True}},
                {"device": 1, "device_saved_at": 1},
            )
            .sort([("device_saved_at", -1)])
            .limit(limit)
        )
        return await cursor.to_list()

    async def get_for_question(self, round_id: ObjectId, question_id: str) -> dict | None:
        """The round's state for one question (and the 50/50 charges and streak); None if
        no round."""
        return await self.rounds.find_one(
            {"_id": round_id},
            {
                f"questions.{question_id}": 1,
                f"answers.{question_id}": 1,
                f"picks.{question_id}": 1,
                f"eliminated.{question_id}": 1,
                f"revealed.{question_id}": 1,
                **RESULT_FIELDS,
                **CHARGE_FIELDS,
            },
        )

    async def get_layout(self, round_id: ObjectId) -> dict | None:
        """Which questions the round holds, its batches, filters and creation time, without
        the answer keys."""
        return await self.rounds.find_one(
            {"_id": round_id},
            {"question_ids": 1, "batches": 1, "filters": 1, "created_at": 1, "revealed": 1},
        )

    async def get_entries(self, round_id: ObjectId, question_ids: list[str]) -> dict | None:
        """The stored entries of some questions; None if there is no round."""
        doc = await self.rounds.find_one(
            {"_id": round_id}, {f"questions.{i}": 1 for i in question_ids} or {"_id": 1}
        )
        return None if doc is None else (doc.get("questions") or {})

    async def record_answer(
        self,
        round_id: ObjectId,
        question_id: str,
        answer_index: int,
        correct: bool,
        counts: bool = True,
    ) -> dict | None:
        """Records the answer if the question is in the round, unanswered, the index is in
        range and not eliminated, and in the same write counts it into the streak (a wrong
        one restarts it; one that doesn't `counts`, after a Reveal, leaves it). Returns the
        question's entry, answer, charges and streak, or None."""
        if not counts:
            streak: dict = {}
        elif correct:
            streak = {"$inc": {"correct_streak": 1}}
        else:
            streak = {"$set": {"correct_streak": 0}}
        answer = {f"answers.{question_id}": answer_index}
        return await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                f"questions.{question_id}.count": {"$gt": answer_index},
                f"answers.{question_id}": {"$exists": False},
                f"eliminated.{question_id}": {"$ne": answer_index},
                # `counts` was decided on whether a Reveal was used: a Reveal since then
                # makes the write miss (409 `round_changed`, and the retry decides again).
                f"revealed.{question_id}": {"$exists": not counts},
            },
            {**streak, "$set": {**answer, **streak.get("$set", {}), "touched_at": utc_now()}},
            projection={
                f"questions.{question_id}": 1,
                f"answers.{question_id}": 1,
                f"revealed.{question_id}": 1,
                **RESULT_FIELDS,
                **CHARGE_FIELDS,
            },
            return_document=ReturnDocument.AFTER,
        )

    async def record_pick(
        self,
        round_id: ObjectId,
        question_id: str,
        answer_index: int,
        before: list[int],
        *,
        completes: bool,
        correct: bool,
        counts: bool = True,
    ) -> dict | None:
        """Records one pick on a multi-select question if its picks are still exactly
        `before` (so of two concurrent picks only one applies) and the index is in range
        and not eliminated. When it `completes` the scored picks, the same write sets
        `answers` to the first pick and counts the result into the streak (a wrong one
        restarts it; one that doesn't `counts`, after a Reveal, leaves it). Returns the
        question's entry, picks, charges and streak, or None."""
        path = f"picks.{question_id}"
        update: dict = {"$push": {path: answer_index}, "$set": {"touched_at": utc_now()}}
        if completes:
            update["$set"][f"answers.{question_id}"] = (before or [answer_index])[0]
            if counts and correct:
                update["$inc"] = {"correct_streak": 1}
            elif counts:
                update["$set"]["correct_streak"] = 0
        return await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                f"questions.{question_id}.count": {"$gt": answer_index},
                f"eliminated.{question_id}": {"$ne": answer_index},
                # An equality match on [] would not match a missing field.
                path: before if before else {"$exists": False},
                # As in `record_answer`: a Reveal since `counts` was decided misses.
                f"revealed.{question_id}": {"$exists": not counts},
            },
            update,
            projection={
                f"questions.{question_id}": 1,
                path: 1,
                f"answers.{question_id}": 1,
                f"revealed.{question_id}": 1,
                **RESULT_FIELDS,
                **CHARGE_FIELDS,
            },
            return_document=ReturnDocument.AFTER,
        )

    async def grant_charge(self, round_id: ObjectId) -> dict | None:
        """For a streak of `STREAK_FOR_CHARGE`: one more 50/50 charge and the streak starts
        over; a full round only starts over (nothing is saved up). Returns the charges and
        streak, or None if nothing was due."""
        due = {"_id": round_id, "correct_streak": {"$gte": STREAK_FOR_CHARGE}}
        doc = await self.rounds.find_one_and_update(
            {**due, "fifty_fifty_remaining": {"$lt": FIFTY_FIFTY_CHARGES}},
            {
                "$inc": {"fifty_fifty_remaining": 1, "correct_streak": -STREAK_FOR_CHARGE},
                "$set": {"touched_at": utc_now()},
            },
            projection=CHARGE_FIELDS,
            return_document=ReturnDocument.AFTER,
        )
        if doc is not None:
            return doc
        return await self.rounds.find_one_and_update(
            {**due, "fifty_fifty_remaining": {"$gte": FIFTY_FIFTY_CHARGES}},
            {"$set": {"correct_streak": 0, "touched_at": utc_now()}},
            projection=CHARGE_FIELDS,
            return_document=ReturnDocument.AFTER,
        )

    async def spend_fifty_fifty(
        self, round_id: ObjectId, question_id: str, eliminated: list[int]
    ) -> int | None:
        """Stores `eliminated` and uses a charge if the question is unanswered, not yet
        50/50'd and a charge is left. Returns the charges left, or None."""
        doc = await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                f"questions.{question_id}": {"$exists": True},
                f"answers.{question_id}": {"$exists": False},
                f"picks.{question_id}": {"$exists": False},
                f"eliminated.{question_id}": {"$exists": False},
                "fifty_fifty_remaining": {"$gt": 0},
            },
            {
                "$set": {f"eliminated.{question_id}": eliminated, "touched_at": utc_now()},
                "$inc": {"fifty_fifty_remaining": -1},
            },
            projection={"fifty_fifty_remaining": 1},
            return_document=ReturnDocument.AFTER,
        )
        return None if doc is None else doc["fifty_fifty_remaining"]

    async def grant_reveal(self, round_id: ObjectId, question_id: str) -> dict | None:
        """One Reveal charge for a secret crate answered correctly, once per crate, and
        never for one a Reveal was used on. Returns the round's Reveal fields, or None if
        nothing was due."""
        return await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                "secrets": question_id,
                "secrets_earned": {"$ne": question_id},
                f"revealed.{question_id}": {"$exists": False},
            },
            {
                "$inc": {"reveal_remaining": 1},
                "$push": {"secrets_earned": question_id},
                "$set": {"touched_at": utc_now()},
            },
            projection={"reveal_remaining": 1, "secrets_earned": 1},
            return_document=ReturnDocument.AFTER,
        )

    async def spend_reveal(
        self, round_id: ObjectId, question_id: str, index: int, picks: list[int]
    ) -> int | None:
        """Stores the revealed `index` and uses a Reveal charge if the question is not
        scored, not revealed yet, its picks are still `picks` (so the index stays unpicked)
        and a charge is left. Unlike the 50/50 it works on a multi-select question already
        picked. Returns the charges left, or None."""
        path = f"picks.{question_id}"
        return_doc = await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                f"questions.{question_id}": {"$exists": True},
                f"answers.{question_id}": {"$exists": False},
                f"revealed.{question_id}": {"$exists": False},
                "reveal_remaining": {"$gt": 0},
                path: picks if picks else {"$exists": False},
            },
            {
                "$set": {f"revealed.{question_id}": index, "touched_at": utc_now()},
                "$inc": {"reveal_remaining": -1},
            },
            projection={"reveal_remaining": 1},
            return_document=ReturnDocument.AFTER,
        )
        return None if return_doc is None else return_doc["reveal_remaining"]

    async def add_question(self, round_id: ObjectId, question_id: str, entry: dict) -> bool:
        """Adds one question if the round doesn't have it and isn't full."""
        doc = await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                f"questions.{question_id}": {"$exists": False},
                f"question_ids.{MAX_ROUND_QUESTIONS - 1}": {"$exists": False},
            },
            {
                "$set": {f"questions.{question_id}": entry, "touched_at": utc_now()},
                "$push": {"question_ids": question_id},
            },
            projection={"_id": 1},
        )
        return doc is not None

    async def add_batch(self, round_id: ObjectId, batch_index: int, entries: dict[str, dict]) -> bool:
        """Adds `entries` as batch `batch_index` if that is the next batch, none of them is in
        the round yet and they fit."""
        ids = list(entries)
        doc = await self.rounds.find_one_and_update(
            {
                "_id": round_id,
                "batches": {"$size": batch_index},
                "question_ids": {"$nin": ids},
                f"question_ids.{MAX_ROUND_QUESTIONS - len(ids)}": {"$exists": False},
            },
            {
                "$set": {
                    **{f"questions.{i}": e for i, e in entries.items()},
                    "touched_at": utc_now(),
                },
                "$push": {"question_ids": {"$each": ids}, "batches": ids},
            },
            projection={"_id": 1},
        )
        return doc is not None
