"""Holding a question out of the game and releasing it (`hold.py`): the only code that
changes a hold. A hold lives on two documents, the question (`examination`) and its
game document (`game_question`, so a held question is not served), and both are written
here.
"""

from bson import ObjectId

from claude_exam.api.content.question_view import key_free
from claude_exam.api.core.text import squash, truncate
from claude_exam.api.pipeline import switches
from claude_exam.api.pipeline.schemas.jobs import HeldQuestion, HeldQuestionList, HoldState
from claude_exam.api.pipeline.stages import missing_stages
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions import hold

# Characters of the question text a list item shows.
SNIPPET = 160


def snippet(doc: dict) -> str:
    return truncate(squash(key_free(doc).question), SNIPPET, ellipsis="")


class HoldService:
    def __init__(self, stores: Stores) -> None:
        self.stores = stores

    async def missing(self, doc: dict) -> list[str]:
        """The steps of the full job the question still needs."""
        return list(await missing_stages("full", self.stores, doc))

    async def set(self, doc: dict, held: bool) -> HoldState:
        """Hold or release a question by hand, whatever steps it still lacks."""
        await self._write(doc["_id"], held)
        return HoldState(id=str(doc["_id"]), held=held, missing=await self.missing(doc))

    async def release_if_ready(self, doc: dict) -> bool:
        """Releases a held question into the game once no step of the "full" job is
        missing or outdated (the last of them composes the game document, so the game
        has everything it serves). Returns whether it was released."""
        if not hold.is_held(doc):
            return False
        missing = await self.missing(doc)
        if any(stage not in switches.OPTIONAL_STAGES for stage in missing):
            return False
        await self.stores.examination.release(doc["_id"])
        await self.stores.game_question.set_held(str(doc["_id"]), False)
        return True

    async def held_questions(self, source: str | None, limit: int) -> HeldQuestionList:
        """The held questions, oldest first, each with the steps it still needs."""
        query = {**hold.HELD, **({"source": source} if source else {})}
        items = [
            HeldQuestion(
                id=str(doc["_id"]),
                source=doc.get("source", ""),
                section=doc.get("section", ""),
                question=snippet(doc),
                missing=await self.missing(doc),
            )
            async for doc in self.stores.examination.find(query, limit)
        ]
        return HeldQuestionList(items=items, total=await self.stores.examination.count(query))

    async def _write(self, object_id: ObjectId, held: bool) -> None:
        await self.stores.examination.set_hold(object_id, held)
        await self.stores.game_question.set_held(str(object_id), held)
