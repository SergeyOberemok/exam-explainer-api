"""Answering a question of a round (`round_rules.RoundRules`) over the composed documents: a
question held since it entered the round is not played on, and a right answer is learned."""

from collections.abc import Callable

from bson import ObjectId

from claude_exam.api.game import errors
from claude_exam.api.game.cards import GameData, same_text
from claude_exam.api.game.domain import (
    context_phrases,
)
from claude_exam.api.game.players import PlayerService
from claude_exam.api.game.results import card_answer_result
from claude_exam.api.game.round_rules import (
    RoundRules,
    picks_needed,
    picks_of,
    revealed_of,
)
from claude_exam.api.game.schemas import (
    SCOPE_CONTEXT,
    SCOPE_FULL,
    GameCardAnswerResult,
    GameFiftyFiftyResult,
    GameHighlights,
    GameRevealResult,
)


class AnswerService(RoundRules):
    def __init__(self, data: GameData) -> None:
        self.cards = data.cards
        self.rounds = data.rounds
        self.players = PlayerService(data)

    def _result(
        self, question_id: str, answer_index: int, entry: dict, round_doc: dict
    ) -> GameCardAnswerResult:
        return card_answer_result(question_id, answer_index, entry, round_doc)

    # A question held after it entered a round is not played on: no new answer or 50/50.
    # What the round recorded before stays readable (and a retry repeats it). One that is
    # merely gone still plays, since the round's key fits the card the client has.

    async def answer(self, round_id: ObjectId, question_id: str, answer_index: int) -> GameCardAnswerResult:
        def recorded(doc: dict) -> bool:
            # A held question takes no new answer or pick; a repeat of a recorded one
            # still gets its result (a different single answer is then `AlreadyAnswered`).
            if picks_needed(doc["questions"][question_id]) > 1:
                return answer_index in picks_of(doc, question_id)
            return question_id in (doc.get("answers") or {})

        await self._refuse_held(round_id, question_id, recorded)
        # Scored before this request: its result repeats what the round recorded.
        before = await self.rounds.get_for_question(round_id, question_id)
        repeat = question_id in ((before or {}).get("answers") or {})
        result = await super().answer(round_id, question_id, answer_index)
        await self.players.mark_learned(round_id, result, repeat=repeat)
        return result

    async def recorded_answer(self, round_id: ObjectId, question_id: str) -> GameCardAnswerResult:
        """The recorded answer, read back by a client whose own answer was refused (409
        `already_answered`): it marks the question learned too, should the first one not have."""
        result = await super().recorded_answer(round_id, question_id)
        await self.players.mark_learned(round_id, result, repeat=True)
        return result

    async def highlights(self, round_id: ObjectId, question_id: str) -> GameHighlights:
        """The keywords of a question in the round, at any time: the game decides when
        to show them (a power, say). Before the round scored it (a multi-select
        question: before its scoring pick), only those that give context and never the
        answer (`domain.context_phrases`, `scope` "context"); once scored, all of them
        (`scope` "full"). 404 `round_not_found`, `question_not_in_round`. They come from
        the question's current document while its text is the one the round holds,
        else from the round's own key (and then none before scoring: the card shown is
        not the one they would be checked against)."""
        doc = await self.rounds.get_for_question(round_id, question_id)
        if doc is None:
            raise errors.RoundNotFound()
        entry = (doc.get("questions") or {}).get(question_id)
        if entry is None:
            raise errors.QuestionNotInRound()
        current = await self.cards.highlights(question_id)
        fits = current is not None and same_text(entry, current)
        source = current if fits else entry
        phrases = list(((source or {}).get("key") or {}).get("highlights") or [])
        if question_id in (doc.get("answers") or {}):
            return GameHighlights(question_id=question_id, phrases=phrases, scope=SCOPE_FULL)
        shown = context_phrases(phrases, (current or {}).get("public") or {}) if fits else []
        return GameHighlights(question_id=question_id, phrases=shown, scope=SCOPE_CONTEXT)

    async def fifty_fifty(self, round_id: ObjectId, question_id: str) -> GameFiftyFiftyResult:
        await self._refuse_held(
            round_id, question_id, lambda doc: question_id in (doc.get("eliminated") or {})
        )
        return await super().fifty_fifty(round_id, question_id)

    async def reveal(self, round_id: ObjectId, question_id: str) -> GameRevealResult:
        await self._refuse_held(round_id, question_id, lambda doc: revealed_of(doc, question_id) is not None)
        return await super().reveal(round_id, question_id)

    async def _refuse_held(
        self, round_id: ObjectId, question_id: str, recorded: Callable[[dict], bool]
    ) -> None:
        """422 for a held question unless `recorded(round)` says the request repeats what
        the round already holds for it. An unknown round or question is left for the
        round rules to report."""
        if not await self.cards.is_held(question_id):
            return
        doc = await self.rounds.get_for_question(round_id, question_id)
        if doc is None or question_id not in (doc.get("questions") or {}):
            return
        if not recorded(doc):
            raise errors.QuestionNotPlayable()
