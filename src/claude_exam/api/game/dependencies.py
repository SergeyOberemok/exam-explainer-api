"""The game's services over the request's database, and the round a path names."""

from typing import Annotated

from bson import ObjectId
from fastapi import Depends
from pymongo.asynchronous.database import AsyncDatabase

from claude_exam.api.core import collections
from claude_exam.api.core.dependencies import DatabaseDep
from claude_exam.api.core.ids import object_id
from claude_exam.api.findings.repository import (
    CampaignRepository,
    CapabilityMapRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
    ThemeRepository,
)
from claude_exam.api.game.answers import AnswerService
from claude_exam.api.game.browse import BrowseService
from claude_exam.api.game.card_findings import CardFindings
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.card_search import CardSearch
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.errors import RoundNotFound
from claude_exam.api.game.flag_repository import FlagRepository
from claude_exam.api.game.flags import FlagService
from claude_exam.api.game.learned_repository import LearnedRepository
from claude_exam.api.game.players import PlayerService
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.rounds import RoundService
from claude_exam.api.questions.repository import QuestionRepository


def card_findings(db: AsyncDatabase) -> CardFindings:
    """What the game may see of the vault's findings (`game/card_findings.py`), with the
    learning tiers of the curated relations."""
    return CardFindings(
        ProblemRepository(db[collections.PROBLEMS]),
        QuestionFindingsRepository(db[collections.QUESTION_FINDINGS]),
        ProblemColourRepository(db[collections.PROBLEM_COLOURS]),
        CapabilityMapRepository(db[collections.CAPABILITY_MAP]),
        KnowledgeRelationRepository(db[collections.KNOWLEDGE_RELATIONS]),
        CampaignRepository(db[collections.CAMPAIGNS]),
        ThemeRepository(db[collections.GAME_THEME]),
    )


async def get_game_data(db: DatabaseDep) -> GameData:
    """The repositories the game's services read, over the composed `game_question`
    documents."""
    return GameData(
        CardRepository(db[collections.GAME_QUESTION]),
        RoundRepository(db[collections.ROUNDS]),
        QuestionRepository(db[collections.EXAMINATION]),
        card_findings(db),
        LearnedRepository(db[collections.LEARNED], db[collections.LEARNED_RESETS]),
    )


GameDataDep = Annotated[GameData, Depends(get_game_data)]


async def get_round_service(data: GameDataDep) -> RoundService:
    return RoundService(data)


async def get_answer_service(data: GameDataDep) -> AnswerService:
    return AnswerService(data)


async def get_player_service(data: GameDataDep) -> PlayerService:
    return PlayerService(data)


async def get_browse_service(data: GameDataDep) -> BrowseService:
    return BrowseService(data)


async def get_card_search(data: GameDataDep) -> CardSearch:
    return CardSearch(data, data.questions)


async def get_flag_service(db: DatabaseDep) -> FlagService:
    return FlagService(
        FlagRepository(db[collections.QUESTION_FLAGS]), CardRepository(db[collections.GAME_QUESTION])
    )


FlagServiceDep = Annotated[FlagService, Depends(get_flag_service)]
RoundServiceDep = Annotated[RoundService, Depends(get_round_service)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]
PlayerServiceDep = Annotated[PlayerService, Depends(get_player_service)]
BrowseServiceDep = Annotated[BrowseService, Depends(get_browse_service)]
CardSearchDep = Annotated[CardSearch, Depends(get_card_search)]


async def get_round_object_id(round_id: str) -> ObjectId:
    """Path `round_id` as an ObjectId; a malformed id is a 404, like an expired round."""
    return object_id(round_id, RoundNotFound)


RoundObjectIdDep = Annotated[ObjectId, Depends(get_round_object_id)]
