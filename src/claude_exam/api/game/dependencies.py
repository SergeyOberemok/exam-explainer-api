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
from claude_exam.api.game.card_findings import CardFindings
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.card_search import CardSearch
from claude_exam.api.game.card_service import CardService
from claude_exam.api.game.errors import RoundNotFound
from claude_exam.api.game.learned_repository import LearnedRepository
from claude_exam.api.game.repository import RoundRepository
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


def learned_repository(db: AsyncDatabase) -> LearnedRepository:
    return LearnedRepository(db[collections.LEARNED], db[collections.LEARNED_RESETS])


async def get_card_service(db: DatabaseDep) -> CardService:
    """The `/v2/game` service, over the composed `game_question` documents."""
    return CardService(
        CardRepository(db[collections.GAME_QUESTION]),
        RoundRepository(db[collections.ROUNDS]),
        QuestionRepository(db[collections.EXAMINATION]),
        card_findings(db),
        learned_repository(db),
    )


CardServiceDep = Annotated[CardService, Depends(get_card_service)]


async def get_card_search(db: DatabaseDep) -> CardSearch:
    """The `/v2` game search (`game/card_search.py`)."""
    return CardSearch(
        CardRepository(db[collections.GAME_QUESTION]),
        QuestionRepository(db[collections.EXAMINATION]),
        card_findings(db),
        learned_repository(db),
    )


CardSearchDep = Annotated[CardSearch, Depends(get_card_search)]


async def get_round_object_id(round_id: str) -> ObjectId:
    """Path `round_id` as an ObjectId; a malformed id is a 404, like an expired round."""
    return object_id(round_id, RoundNotFound)


RoundObjectIdDep = Annotated[ObjectId, Depends(get_round_object_id)]
