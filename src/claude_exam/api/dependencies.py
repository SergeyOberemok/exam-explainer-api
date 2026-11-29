import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, HTTPException, Query, Request
from pymongo import AsyncMongoClient
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.card_search import CardSearch
from claude_exam.api.game.card_service import CardService
from claude_exam.api.game.errors import (
    QuestionNotFound,
    RoundNotFound,
)
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.batch import Stores
from claude_exam.api.pipeline.records import (
    DecompositionRepository,
    GameQuestionRepository,
    ObjectivesRepository,
    StoryRepository,
)
from claude_exam.api.pipeline.records_service import QuestionRecords
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.service import QuestionFilters, QuestionService


def get_llm(request: Request) -> InterrogationService:
    """The model provider the pipeline asks (`llm.providers.build_llm`)."""
    return request.app.state.llm


LlmDep = Annotated[InterrogationService, Depends(get_llm)]


def get_ica_client(request: Request) -> IcaClient:
    """The raw ICA client, for the `/ica` routes (assistants and agents are ICA-only).
    503 when the configured provider is not ICA."""
    client = getattr(request.app.state, "ica_client", None)
    if client is None:
        raise HTTPException(status_code=503, detail="the model provider is not ICA")
    return client


IcaClientDep = Annotated[IcaClient, Depends(get_ica_client)]


def get_async_collection(request: Request) -> AsyncCollection:
    """The `examination` collection (the question bank)."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["examination"]


AsyncCollectionDep = Annotated[AsyncCollection, Depends(get_async_collection)]


def get_async_objectives_collection(request: Request) -> AsyncCollection:
    """Learning-objective tags, one record per examination question."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["question_objectives"]


AsyncObjectivesCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_objectives_collection)
]


def get_async_story_collection(request: Request) -> AsyncCollection:
    """Story records (chapter stage and story lines), one per examination question."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["question_story"]


AsyncStoryCollectionDep = Annotated[AsyncCollection, Depends(get_async_story_collection)]


def get_async_decomposition_collection(request: Request) -> AsyncCollection:
    """Question decompositions, flows and resolutions, one record per question."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["question_decomposition"]


AsyncDecompositionCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_decomposition_collection)
]


def get_async_game_question_collection(request: Request) -> AsyncCollection:
    """The composed game documents (`compose.py`), one per question the game serves."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["game_question"]


AsyncGameQuestionCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_game_question_collection)
]


def get_async_rounds_collection(request: Request) -> AsyncCollection:
    """Game rounds: which questions a round holds and what has been answered."""
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["game_rounds"]


AsyncRoundsCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_rounds_collection)
]


def get_async_mongo_client(request: Request) -> AsyncMongoClient:
    return request.app.state.async_mongo_client


AsyncMongoClientDep = Annotated[AsyncMongoClient, Depends(get_async_mongo_client)]


def get_simplification_lock(request: Request) -> asyncio.Semaphore:
    return request.app.state.simplification_lock


SimplificationLockDep = Annotated[asyncio.Semaphore, Depends(get_simplification_lock)]


def refuse_while_a_job_runs(lock: asyncio.Semaphore) -> None:
    """A route that asks the model on its own shares the job lock, so it never adds model
    load on top of a running job: while one runs it answers 409 instead of waiting."""
    if lock.locked():
        raise HTTPException(
            status_code=409,
            detail="a simplification job is running; retry when it has finished",
        )


async def hold_job_lock(lock: SimplificationLockDep) -> AsyncIterator[None]:
    """Holds the job lock for the route's body (409 while a job runs)."""
    refuse_while_a_job_runs(lock)
    async with lock:
        yield


# `scope="function"`: the lock is released when the route returns, before the response
# is sent.
ExclusiveRunDep = Annotated[None, Depends(hold_job_lock, scope="function")]


def get_pipeline_concurrency(request: Request) -> int:
    """Questions a pipeline job works on at the same time (`PIPELINE_CONCURRENCY`)."""
    return getattr(request.app.state, "pipeline_concurrency", 1)


PipelineConcurrencyDep = Annotated[int, Depends(get_pipeline_concurrency)]


def get_async_jobs_collection(request: Request) -> AsyncCollection:
    client: AsyncMongoClient = request.app.state.async_mongo_client
    return client.get_default_database()["simplification_jobs"]


AsyncJobsCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_jobs_collection)
]


def get_question_object_id(question_id: str) -> ObjectId:
    """Path `question_id` as an ObjectId; a malformed id is a 404, not a 422."""
    try:
        return ObjectId(question_id)
    except InvalidId as exc:
        raise QuestionNotFound() from exc


QuestionObjectIdDep = Annotated[ObjectId, Depends(get_question_object_id)]


def get_question_repository(collection: AsyncCollectionDep) -> QuestionRepository:
    return QuestionRepository(collection)


QuestionRepositoryDep = Annotated[QuestionRepository, Depends(get_question_repository)]


def get_question_service(questions: QuestionRepositoryDep) -> QuestionService:
    """The question bank: read, search, create (`questions/service.py`)."""
    return QuestionService(questions)


QuestionServiceDep = Annotated[QuestionService, Depends(get_question_service)]


async def get_examination_doc(
    question_id: QuestionObjectIdDep, service: QuestionServiceDep
) -> dict:
    """The `examination` document of the path's `question_id` (404 `question_not_found`
    when there is none)."""
    return await service.get_document(question_id)


ExaminationDocDep = Annotated[dict, Depends(get_examination_doc)]


# The repositories of the records the pipeline derives from a question
# (`pipeline/records.py`), each over its collection dependency so tests can override
# the collections.
def get_objectives_repository(collection: AsyncObjectivesCollectionDep) -> ObjectivesRepository:
    return ObjectivesRepository(collection)


ObjectivesRepoDep = Annotated[ObjectivesRepository, Depends(get_objectives_repository)]


def get_story_repository(collection: AsyncStoryCollectionDep) -> StoryRepository:
    return StoryRepository(collection)


StoryRepoDep = Annotated[StoryRepository, Depends(get_story_repository)]


def get_decomposition_repository(
    collection: AsyncDecompositionCollectionDep,
) -> DecompositionRepository:
    return DecompositionRepository(collection)


DecompositionRepoDep = Annotated[DecompositionRepository, Depends(get_decomposition_repository)]


def get_game_question_repository(
    collection: AsyncGameQuestionCollectionDep,
) -> GameQuestionRepository:
    return GameQuestionRepository(collection)


GameQuestionRepoDep = Annotated[GameQuestionRepository, Depends(get_game_question_repository)]


def get_stores(
    questions: QuestionRepositoryDep,
    objectives: ObjectivesRepoDep,
    story: StoryRepoDep,
    decomposition: DecompositionRepoDep,
    game_question: GameQuestionRepoDep,
) -> Stores:
    """Every repository a pipeline job reads and writes."""
    return Stores(questions, objectives, story, decomposition, game_question)


StoresDep = Annotated[Stores, Depends(get_stores)]


def get_question_records(
    objectives: ObjectivesRepoDep,
    story: StoryRepoDep,
    decomposition: DecompositionRepoDep,
    game_question: GameQuestionRepoDep,
) -> QuestionRecords:
    """Reads what the pipeline stored for a question (`pipeline/records_service.py`)."""
    return QuestionRecords(objectives, story, decomposition, game_question)


QuestionRecordsDep = Annotated[QuestionRecords, Depends(get_question_records)]


def get_round_object_id(round_id: str) -> ObjectId:
    """Path `round_id` as an ObjectId; a malformed id is a 404, like an expired round."""
    try:
        return ObjectId(round_id)
    except InvalidId as exc:
        raise RoundNotFound() from exc


RoundObjectIdDep = Annotated[ObjectId, Depends(get_round_object_id)]


def get_card_service(
    cards: AsyncGameQuestionCollectionDep,
    examination: AsyncCollectionDep,
    rounds: AsyncRoundsCollectionDep,
) -> CardService:
    """The `/v2/game` service, over the composed `game_question` documents."""
    return CardService(
        CardRepository(cards), RoundRepository(rounds), QuestionRepository(examination)
    )


CardServiceDep = Annotated[CardService, Depends(get_card_service)]


def get_card_search(
    cards: AsyncGameQuestionCollectionDep, examination: AsyncCollectionDep
) -> CardSearch:
    """The `/v2` game search (`game/card_search.py`)."""
    return CardSearch(CardRepository(cards), QuestionRepository(examination))


CardSearchDep = Annotated[CardSearch, Depends(get_card_search)]


@dataclass
class Pagination:
    offset: int
    limit: int


def get_pagination(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> Pagination:
    return Pagination(offset=offset, limit=limit)


PaginationDep = Annotated[Pagination, Depends(get_pagination)]


def get_question_filters(
    source: str | None = None,
    section: str | None = None,
    assessment_type: str | None = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
) -> QuestionFilters:
    return QuestionFilters(
        source=source, section=section, assessment_type=assessment_type, q=q
    )


QuestionFiltersDep = Annotated[QuestionFilters, Depends(get_question_filters)]
