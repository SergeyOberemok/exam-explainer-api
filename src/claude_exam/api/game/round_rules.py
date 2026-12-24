"""Round rules shared by every version of the game routes. Raises `ApiError`s from
`game.errors`; never builds HTTP.

No response here carries a question's answer key before that question is answered in a
round: the key stays in the round document, and answering returns it, once.
"""

import random
from typing import NoReturn

from bson import ObjectId

from claude_exam.api.game import errors
from claude_exam.api.game.domain import FIFTY_FIFTY_ELIMINATES, STREAK_FOR_CHARGE
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.schemas import GameFiftyFiftyResult, GameRevealResult


def correct_set(entry: dict) -> list[int]:
    """The correct answers of a round entry. Entries stored before multi-select questions
    were played have only `correct`."""
    stored = entry.get("correct_indices")
    if isinstance(stored, list) and stored:
        return sorted(stored)
    return [entry["correct"]]


def picks_needed(entry: dict) -> int:
    """How many picks answer the question: 1, or its number of correct answers."""
    return len(correct_set(entry))


def eliminates(entry: dict) -> int:
    """How many wrong answers the 50/50 removes: `FIFTY_FIFTY_ELIMINATES` for a single
    answer, half the wrong ones (rounded down) on a multi-select question, so the
    correct ones are never all that is left."""
    wrong = entry["count"] - len(correct_set(entry))
    if picks_needed(entry) == 1:
        return FIFTY_FIFTY_ELIMINATES if wrong >= FIFTY_FIFTY_ELIMINATES else 0
    return wrong // 2


def picks_of(round_doc: dict | None, question_id: str) -> list[int]:
    """The picks recorded for a multi-select question, in order ([] when none)."""
    picks = ((round_doc or {}).get("picks") or {}).get(question_id)
    return list(picks) if isinstance(picks, list) else []


def is_solved(entry: dict, picks: list[int]) -> bool:
    """Every correct answer of a multi-select question has been picked."""
    return set(correct_set(entry)) <= set(picks)


def revealed_of(round_doc: dict | None, question_id: str) -> int | None:
    """The correct answer a Reveal showed on a question (None when none was used)."""
    value = ((round_doc or {}).get("revealed") or {}).get(question_id)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def scored_correct(round_doc: dict, question_id: str, entry: dict) -> bool:
    """The question is scored, and its scored answer (or picks) is correct."""
    needed = picks_needed(entry)
    if needed > 1:
        picks = picks_of(round_doc, question_id)
        return len(picks) >= needed and set(picks[:needed]) == set(correct_set(entry))
    answer = (round_doc.get("answers") or {}).get(question_id)
    return answer is not None and answer in correct_set(entry)


# The round's 50/50 fields an answer result reports, merged after a charge is granted.
CHARGE_FIELDS = ("fifty_fifty_remaining", "correct_streak")
# The round's Reveal fields an answer result reports, merged after a skill is granted.
REVEAL_FIELDS = ("reveal_remaining", "secrets_earned")


def last_answer(round_doc: dict, question_id: str, entry: dict) -> int | None:
    """The answer a result is read back for: the last pick of a multi-select question,
    else the recorded answer (None when nothing is recorded)."""
    if picks_needed(entry) > 1:
        picks = picks_of(round_doc, question_id)
        return picks[-1] if picks else None
    return (round_doc.get("answers") or {}).get(question_id)


class RoundRules:
    """What a round does with the entries it stores, whatever the questions look like:
    answering once, reading a recorded answer, the 50/50 and the streak that earns its
    charges back, and the Reveal that secret crates earn. An entry has at least `correct`
    and `count` (and `correct_indices` for a multi-select question, answered one pick per call: `picks` in the round, the first
    `picks_needed` scored all or nothing); `_result` turns it, with the round's picks,
    charges and streak, into the answer result of the API version."""

    rounds: RoundRepository

    def _result(self, question_id: str, answer_index: int, entry: dict, round_doc: dict):
        raise NotImplementedError

    @staticmethod
    def _raise_round_error(
        round_doc: dict | None, question_id: str, answer_index: int | None = None
    ) -> NoReturn:
        """Explain why a round update didn't apply; `answer_index` is set for an answer."""
        if round_doc is None:
            raise errors.RoundNotFound()
        question = (round_doc.get("questions") or {}).get(question_id)
        if question is None:
            raise errors.QuestionNotInRound()
        if question_id in (round_doc.get("answers") or {}):
            raise errors.AlreadyAnswered()
        if answer_index is not None:
            if answer_index >= question["count"]:
                raise errors.AnswerOutOfRange()
            if answer_index in (round_doc.get("eliminated") or {}).get(question_id, []):
                raise errors.AnswerEliminated()
        else:
            if picks_of(round_doc, question_id):
                raise errors.AlreadyAnswered()
            if round_doc.get("fifty_fifty_remaining", 0) <= 0:
                raise errors.NoFiftyFiftyCharges()
            if eliminates(question) < 1:
                raise errors.TooFewAnswers()
        raise errors.RoundChanged()

    @staticmethod
    def _raise_pick_error(round_doc: dict | None, question_id: str, answer_index: int) -> NoReturn:
        """Explain why a pick on a multi-select question didn't apply."""
        if round_doc is None:
            raise errors.RoundNotFound()
        question = (round_doc.get("questions") or {}).get(question_id)
        if question is None:
            raise errors.QuestionNotInRound()
        if answer_index >= question["count"]:
            raise errors.AnswerOutOfRange()
        if answer_index in (round_doc.get("eliminated") or {}).get(question_id, []):
            raise errors.AnswerEliminated()
        if is_solved(question, picks_of(round_doc, question_id)):
            raise errors.AlreadyAnswered()
        raise errors.RoundChanged()

    async def answer(self, round_id: ObjectId, question_id: str, answer_index: int):
        """Answers once; the same answer again repeats the result. A different answer is
        `AlreadyAnswered`, after which the client reads the recorded one (`recorded_answer`).
        Only a newly recorded answer counts into the streak. A multi-select question is
        answered one pick per call instead (`_answer_pick`)."""
        # The correct answer of a question never changes within a round, so it can be read
        # ahead of the write that needs it.
        doc = await self.rounds.get_for_question(round_id, question_id)
        question = ((doc or {}).get("questions") or {}).get(question_id)
        if question is not None and picks_needed(question) > 1:
            return await self._answer_pick(round_id, question_id, answer_index, doc, question)
        correct = question is not None and question["correct"] == answer_index
        # An answer given after a Reveal on its question leaves the streak as it is.
        counts = revealed_of(doc, question_id) is None
        doc = await self.rounds.record_answer(round_id, question_id, answer_index, correct, counts=counts)
        if doc is None:
            doc = await self.rounds.get_for_question(round_id, question_id)
            # The same answer again is a retry after a lost response: repeat the result.
            if (doc or {}).get("answers", {}).get(question_id) != answer_index:
                self._raise_round_error(doc, question_id, answer_index)
        doc = await self._grant_earned(round_id, question_id, doc)
        return self._result(question_id, answer_index, doc["questions"][question_id], doc)

    async def _grant_earned(self, round_id: ObjectId, question_id: str, doc: dict) -> dict:
        """`doc` after granting what its answers earned: the 50/50 charge of a full streak
        and the Reveal of a secret crate. Both are idempotent and decided on the round, not
        on this call, so a retry or a read-back makes up for a grant that was lost between
        the answer's write and this one."""
        doc = await self._grant_charge(round_id, question_id, doc)
        return await self._grant_skill(round_id, question_id, doc)

    async def _grant_charge(self, round_id: ObjectId, question_id: str, doc: dict) -> dict:
        """`doc` after granting the 50/50 charge a full streak is due."""
        if doc.get("correct_streak", 0) < STREAK_FOR_CHARGE:
            return doc
        granted = await self.rounds.grant_charge(round_id)
        if granted is None:  # A concurrent request changed the round: report it as it is.
            granted = await self.rounds.get_for_question(round_id, question_id)
        return {**doc, **{k: v for k, v in (granted or {}).items() if k in CHARGE_FIELDS}}

    async def _grant_skill(self, round_id: ObjectId, question_id: str, doc: dict) -> dict:
        """`doc` after granting the Reveal charge a secret crate earns once it is scored
        correct without a Reveal on it. Idempotent, so a retry or a read-back grants it
        should the first response have been lost; `skill_earned` in the result comes from
        the round (`secrets_earned`), never from this call."""
        entry = doc["questions"][question_id]
        due = (
            question_id in (doc.get("secrets") or [])
            and question_id not in (doc.get("secrets_earned") or [])
            and revealed_of(doc, question_id) is None
            and scored_correct(doc, question_id, entry)
        )
        if not due:
            return doc
        granted = await self.rounds.grant_reveal(round_id, question_id)
        if granted is None:  # A concurrent request granted it: report the round as it is.
            granted = await self.rounds.get_for_question(round_id, question_id)
        return {**doc, **{k: v for k, v in (granted or {}).items() if k in REVEAL_FIELDS}}

    async def _answer_pick(
        self, round_id: ObjectId, question_id: str, answer_index: int, doc: dict, question: dict
    ):
        """One pick on a multi-select question. The same card again repeats its result.
        The pick that reaches `picks_needed` scores the question, all or nothing, and only
        it counts into the streak; later picks are recorded (the player keeps looking
        until every correct card is found) but change no score. Once every correct card
        is found, a new pick is `AlreadyAnswered`. Two concurrent picks cannot both apply:
        the write is conditional on the picks it was decided on."""
        before = picks_of(doc, question_id)
        if answer_index in before:
            doc = await self._grant_earned(round_id, question_id, doc)
            return self._result(question_id, answer_index, question, doc)
        if is_solved(question, before):
            raise errors.AlreadyAnswered()
        correct = correct_set(question)
        needed = len(correct)
        completes = len(before) + 1 == needed
        is_correct = completes and set(before + [answer_index]) == set(correct)
        counts = revealed_of(doc, question_id) is None
        updated = await self.rounds.record_pick(
            round_id,
            question_id,
            answer_index,
            before,
            completes=completes,
            correct=is_correct,
            counts=counts,
        )
        if updated is None:
            current = await self.rounds.get_for_question(round_id, question_id)
            # A concurrent retry of the same pick: repeat its result.
            if answer_index in picks_of(current, question_id):
                current = await self._grant_earned(round_id, question_id, current)
                return self._result(question_id, answer_index, current["questions"][question_id], current)
            self._raise_pick_error(current, question_id, answer_index)
        updated = await self._grant_earned(round_id, question_id, updated)
        return self._result(question_id, answer_index, updated["questions"][question_id], updated)

    async def recorded_answer(self, round_id: ObjectId, question_id: str):
        """The answer the round has recorded for a question, with its result and reviews
        (for a multi-select question, the result of its last pick, partial until scored)."""
        doc = await self.rounds.get_for_question(round_id, question_id)
        if doc is None:
            raise errors.RoundNotFound()
        entry = (doc.get("questions") or {}).get(question_id)
        if entry is None:
            raise errors.QuestionNotInRound()
        answered = last_answer(doc, question_id, entry)
        if answered is None:
            raise errors.QuestionNotAnswered()
        doc = await self._grant_earned(round_id, question_id, doc)
        return self._result(question_id, answered, entry, doc)

    @staticmethod
    def _raise_reveal_error(round_doc: dict | None, question_id: str) -> NoReturn:
        """Explain why a Reveal didn't apply."""
        if round_doc is None:
            raise errors.RoundNotFound()
        question = (round_doc.get("questions") or {}).get(question_id)
        if question is None:
            raise errors.QuestionNotInRound()
        if question_id in (round_doc.get("answers") or {}):
            raise errors.AlreadyAnswered()
        if is_solved(question, picks_of(round_doc, question_id)):
            raise errors.AlreadyAnswered()
        if round_doc.get("reveal_remaining", 0) <= 0:
            raise errors.NoRevealCharges()
        # Left: the write missed on a concurrent change. (No correct card left to show
        # can't happen here: an unscored question with every correct card picked is solved,
        # and the 50/50 removes only wrong ones.)
        raise errors.RoundChanged()

    async def reveal(self, round_id: ObjectId, question_id: str) -> GameRevealResult:
        """Shows one correct answer of a question not scored yet and uses a Reveal charge,
        once per question (asking again repeats the result). On a multi-select question it
        is one the player hasn't picked yet; never one the 50/50 removed (it removes only
        wrong ones)."""
        doc = await self.rounds.get_for_question(round_id, question_id)
        question = ((doc or {}).get("questions") or {}).get(question_id)
        already = revealed_of(doc, question_id)
        if question is not None and already is not None:
            # A retry after a lost response: repeat the result without using a charge.
            return GameRevealResult(
                question_id=question_id,
                revealed_index=already,
                reveal_remaining=doc.get("reveal_remaining", 0),
            )
        picks = picks_of(doc, question_id)
        eliminated = ((doc or {}).get("eliminated") or {}).get(question_id) or []
        candidates = (
            [i for i in correct_set(question) if i not in picks and i not in eliminated]
            if question is not None
            else []
        )
        usable = (
            question is not None
            and question_id not in (doc.get("answers") or {})
            and doc.get("reveal_remaining", 0) > 0
            and candidates
        )
        if not usable:
            self._raise_reveal_error(doc, question_id)

        index = random.choice(candidates)
        remaining = await self.rounds.spend_reveal(round_id, question_id, index, picks)
        if remaining is None:
            current = await self.rounds.get_for_question(round_id, question_id)
            again = revealed_of(current, question_id)
            if again is not None:  # A concurrent retry revealed it: repeat its result.
                return GameRevealResult(
                    question_id=question_id,
                    revealed_index=again,
                    reveal_remaining=current.get("reveal_remaining", 0),
                )
            self._raise_reveal_error(current, question_id)
        return GameRevealResult(question_id=question_id, revealed_index=index, reveal_remaining=remaining)

    async def fifty_fifty(self, round_id: ObjectId, question_id: str) -> GameFiftyFiftyResult:
        """Removes random wrong answers (`eliminates`: two, or half the wrong ones on a
        multi-select question) from an unanswered question, once per question (asking
        again repeats the result), within the round's charges. A multi-select question
        with a pick recorded counts as answered."""
        doc = await self.rounds.get_for_question(round_id, question_id)
        question = ((doc or {}).get("questions") or {}).get(question_id)
        already = ((doc or {}).get("eliminated") or {}).get(question_id)
        if question is not None and already is not None:
            # A retry after a lost response: repeat the result without using a charge.
            return GameFiftyFiftyResult(
                question_id=question_id,
                eliminated_indices=already,
                fifty_fifty_remaining=doc.get("fifty_fifty_remaining", 0),
            )
        usable = (
            question is not None
            and question_id not in (doc.get("answers") or {})
            and not picks_of(doc, question_id)
            and doc.get("fifty_fifty_remaining", 0) > 0
            and eliminates(question) >= 1
        )
        if not usable:
            self._raise_round_error(doc, question_id)

        correct = set(correct_set(question))
        wrong = [i for i in range(question["count"]) if i not in correct]
        eliminated = sorted(random.sample(wrong, eliminates(question)))
        remaining = await self.rounds.spend_fifty_fifty(round_id, question_id, eliminated)
        if remaining is None:
            self._raise_round_error(await self.rounds.get_for_question(round_id, question_id), question_id)
        return GameFiftyFiftyResult(
            question_id=question_id,
            eliminated_indices=eliminated,
            fifty_fifty_remaining=remaining,
        )
