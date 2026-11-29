"""The `/v2` game search (`/v2/search/game-questions`): the text is matched against the
question bank (its text index), only for questions the game serves (a `game_question`
document, not held), and the hits come back as their composed cards, best first,
without the key."""

from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.card_service import card_of
from claude_exam.api.game.domain import ids_filter
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.search import build_filter
from claude_exam.api.schemas import GameCardList


class CardSearch:
    def __init__(self, cards: CardRepository, questions: QuestionRepository) -> None:
        self.cards = cards
        self.questions = questions

    async def search(
        self, q: str, *, section: str = "", assessment_type: str = "", limit: int = 5
    ) -> GameCardList:
        served = await self.cards.served_ids()
        flt = {**build_filter(q, section, assessment_type), "_id": ids_filter(served)}
        docs = await self.questions.ranked(flt, limit)
        found = await self.cards.get_many([str(d["_id"]) for d in docs])
        items = [card_of(found[str(d["_id"])]) for d in docs if str(d["_id"]) in found]
        return GameCardList(items=items, total=len(items))
