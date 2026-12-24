"""What the game keeps of a player: the questions they learned and the boards their device
saved."""

import logging

from bson import ObjectId

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.core.clock import iso_utc
from claude_exam.api.game import errors
from claude_exam.api.game.card_repository import Scope
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.domain import (
    ASSESSMENT_ANY,
)
from claude_exam.api.game.filters import RoundFilters, stored_filters
from claude_exam.api.game.learned_repository import current_learned
from claude_exam.api.game.round_rules import (
    revealed_of,
)
from claude_exam.api.game.schemas import (
    GameCardAnswerResult,
    GameLearned,
    GameRoundSaveResult,
    GameSavedRound,
    GameSavedRoundList,
)
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS_LIMIT

logger = logging.getLogger(__name__)


class PlayerService:
    def __init__(self, data: GameData) -> None:
        self.data = data
        self.cards = data.cards
        self.rounds = data.rounds
        self.learned = data.learned

    async def _marks(self, player_id: str) -> dict[str, str]:
        """Question id -> exam of the marks of `player_id` that still count (the text they
        were learned on is the question's text; `current_learned`); {} without a player
        or a store."""
        if not player_id or self.learned is None:
            return {}
        return await current_learned(self.learned, self.cards, player_id)

    async def learned_ids(self, player_id: str) -> list[str]:
        """The questions `player_id` has learned, as they read now ([] without a player
        or a store)."""
        return list(await self._marks(player_id))

    async def left_out(self, filters: RoundFilters, in_round: list[str]) -> list[str]:
        """What a round's picks and counts leave out: its own questions, and for a "new
        only" round the ones its player has learned, read afresh each time (so a question
        learned during the round is never served again)."""
        if not filters.get("new_only"):
            return list(in_round)
        learned = await self.learned_ids(filters.get("player") or "")
        return list(dict.fromkeys([*in_round, *learned]))

    async def scope_for(self, scope: Scope, player_id: str, new_only: bool) -> Scope:
        """`scope` without the player's learned questions when the counts are "new only"."""
        if not new_only:
            return scope
        return scope._replace(exclude=tuple(await self.learned_ids(player_id)))

    async def learned_counts(self, player_id: str) -> GameLearned:
        """How many questions the player has learned that the game serves now (any kind of
        question, the most answer cards a client lays out), per exam: the questions the
        count routes count, so this never exceeds what the map shows. A mark of a question
        held, withdrawn or edited since stays stored and counts again when it is back."""
        marks = await self._marks(player_id)
        served = set(await self.cards.served_ids(Scope(ASSESSMENT_ANY, "", GAME_MAX_ANSWERS_LIMIT)))
        counts = dict.fromkeys(("architect", "developer"), 0)
        for question_id, kind in marks.items():
            if question_id in served and kind in counts:
                counts[kind] += 1
        return GameLearned(total=sum(counts.values()), **counts)

    async def reset_learned(self, player_id: str, kind: str = "") -> GameLearned:
        """Forgets what the player learned (one exam, or every exam with `kind` ""), so
        "new only" rounds serve those questions again. Returns what is still learned."""
        if self.learned is not None:
            await self.learned.clear(player_id, kind)
        return await self.learned_counts(player_id)

    async def mark_learned(self, round_id: ObjectId, result: GameCardAnswerResult, repeat: bool) -> None:
        """A correct scored answer in a player's round: the question is learned. Marking is
        idempotent, so a `repeat` (a retry's or read-back's result, whose first response or
        mark may have been lost) marks it too, unless the player reset that exam since the
        round began: the answer was then given before the reset, which forgot it. A failed
        mark is logged, never the answer's failure: the round has recorded it."""
        if self.learned is None or not result.scored or not result.is_correct:
            return
        try:
            layout = await self.rounds.get_layout(round_id) or {}
            filters = stored_filters(layout)
            player = filters.get("player") or ""
            # The player was shown the answer: a revealed question is never learned.
            if not player or revealed_of(layout, result.question_id) is not None:
                return
            stored = await self.cards.get_many([result.question_id])
            doc = stored.get(result.question_id)
            # The card's exam, else the round's (a card withdrawn meanwhile); without either
            # the mark would count in no exam and no exam's reset would clear it.
            kind = (kind_of(doc) if doc else "") or filters.get("kind") or ""
            if not kind:
                logger.warning("question %s not marked learned: no exam", result.question_id)
                return
            if repeat:
                reset = await self.learned.last_reset(player, kind)
                created = layout.get("created_at")
                if reset is not None and (created is None or created <= reset):
                    return
            # Learned on the text the round holds its key for (an older round's entry has
            # no hash: the card's text).
            entries = await self.rounds.get_entries(round_id, [result.question_id]) or {}
            entry = entries.get(result.question_id) or {}
            text = entry.get("text_hash") or (doc or {}).get("text_hash") or ""
            await self.learned.mark(player, result.question_id, kind, text)
        except Exception:
            logger.exception("question %s not marked learned", result.question_id)

    async def save_device(self, round_id: ObjectId, progress: str) -> GameRoundSaveResult:
        """Keeps the device's board save on the round. 404 `round_not_found`."""
        saved = await self.rounds.save_device(round_id, progress)
        if saved is None:
            raise errors.RoundNotFound()
        return GameRoundSaveResult(round_id=str(round_id), saved_at=iso_utc(saved))

    async def forget_device(self, round_id: ObjectId) -> None:
        """Drops the device's board save of the round. 404 `round_not_found`."""
        if not await self.rounds.forget_device(round_id):
            raise errors.RoundNotFound()

    async def saved_rounds(self, player_id: str, limit: int) -> GameSavedRoundList:
        """The player's rounds with the device's last save of each, the most recently
        saved first (none for a player nobody has seen). A round that expired is gone."""
        docs = await self.rounds.saved_for_player(player_id, limit)
        return GameSavedRoundList(
            items=[
                GameSavedRound(
                    round_id=str(d["_id"]),
                    saved_at=iso_utc(d.get("device_saved_at")),
                    progress=d.get("device") or "",
                )
                for d in docs
                if d.get("device")
            ]
        )
