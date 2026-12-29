"""Marks on a question's texts: a player says that what the game shows needs a review or an
update, and whoever improves the texts reads the marks with the texts they were put on.
They are how examples for the explainer and its grader are collected."""

from claude_exam.api.core.clock import iso_utc
from claude_exam.api.core.ids import object_id
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.errors import FlagNotFound, QuestionNotFound
from claude_exam.api.game.flag_repository import FlagRepository
from claude_exam.api.game.schemas import (
    GameFlag,
    GameFlagRequest,
    QuestionFlag,
    QuestionFlagList,
)
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS_LIMIT


def shown_texts(doc: dict) -> dict:
    """The explaining texts of a game document, as a mark keeps them."""
    explainer = (doc.get("key") or {}).get("explainer") or {}
    briefing = (doc.get("public") or {}).get("briefing") or []
    return {
        "cause": explainer.get("cause") or "",
        "fact": explainer.get("fact") or "",
        "analogy": next((p["text"] for p in briefing if p["role"] == "analogy"), ""),
        "options": [o.get("then") or "" for o in explainer.get("options") or []],
        "briefing": [f"{p['role']}: {p['text']}" for p in briefing],
    }


class FlagService:
    def __init__(self, flags: FlagRepository, cards: CardRepository) -> None:
        self.flags = flags
        self.cards = cards

    async def put(self, question_id: str, request: GameFlagRequest) -> GameFlag:
        doc = await self.cards.get(question_id, GAME_MAX_ANSWERS_LIMIT)
        if doc is None:
            raise QuestionNotFound()
        stored = await self.flags.put(
            request.player_id,
            question_id,
            {
                "state": request.state,
                "fields": list(dict.fromkeys(request.fields)),
                "note": request.note.strip(),
                "text_hash": doc.get("text_hash") or "",
                "shown": shown_texts(doc),
            },
        )
        return GameFlag(
            question_id=question_id,
            state=stored["state"],
            fields=stored["fields"],
            note=stored["note"],
            flagged_at=iso_utc(stored["flagged_at"]),
        )

    async def remove(self, question_id: str, player_id: str) -> None:
        await self.flags.remove(player_id, question_id)

    def _read(self, flag: dict, now: dict | None) -> QuestionFlag:
        return QuestionFlag(
            id=str(flag["_id"]),
            question_id=flag["question_id"],
            state=flag["state"],
            fields=flag["fields"],
            note=flag["note"],
            shown=flag["shown"],
            # Only the texts the mark holds: one from before a text existed is no rewrite.
            rewritten=now is not None
            and {k: v for k, v in shown_texts(now).items() if k in flag["shown"]} != flag["shown"],
            flagged_at=flag["flagged_at"],
            resolved_at=flag.get("resolved_at"),
        )

    async def list(self, state: str = "", open_only: bool = True) -> QuestionFlagList:
        found = await self.flags.list(state, open_only)
        docs = await self.cards.with_keys([f["question_id"] for f in found])
        items = [self._read(f, docs.get(f["question_id"])) for f in found]
        return QuestionFlagList(items=items, total=len(items))

    async def resolve(self, flag_id: str) -> QuestionFlag:
        stored = await self.flags.resolve(object_id(flag_id, FlagNotFound))
        if stored is None:
            raise FlagNotFound()
        docs = await self.cards.with_keys([stored["question_id"]])
        return self._read(stored, docs.get(stored["question_id"]))
