"""The `/v2` game search (`/v2/search/game-questions`): the text is matched against the
question bank (its text index), only for questions the game serves (a `game_question`
document, not held), and the hits come back as their composed cards, best first,
without the key."""

from claude_exam.api.game.card_repository import Scope
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.domain import ASSESSMENT_ANY, ids_filter
from claude_exam.api.game.players import PlayerService
from claude_exam.api.game.schemas import GameCardList
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.search import build_filter


class CardSearch:
    def __init__(self, data: GameData, questions: QuestionRepository) -> None:
        self.data = data
        self.cards = data.cards
        self.questions = questions
        self.players = PlayerService(data)

    async def search(
        self,
        q: str,
        *,
        section: str = "",
        assessment_type: str = "",
        limit: int = 5,
        kind: str = "",
        max_answers: int = GAME_MAX_ANSWERS,
        player_id: str = "",
    ) -> GameCardList:
        served = await self.cards.served_ids(Scope(assessment_type, kind, max_answers))
        # `served` already applies the kind ("any" is no filter at all on the bank's side).
        kind = "" if assessment_type == ASSESSMENT_ANY else assessment_type
        flt = {**build_filter(q, section, kind), "_id": ids_filter(served)}
        docs = await self.questions.ranked(flt, limit)
        found = await self.cards.get_many([str(d["_id"]) for d in docs])
        items = await self.data.show([found[str(d["_id"])] for d in docs if str(d["_id"]) in found])
        known = set(await self.players.learned_ids(player_id)) if items else set()
        learned = [c.id for c in items if c.id in known]
        return GameCardList(items=items, total=len(items), learned_ids=learned)
