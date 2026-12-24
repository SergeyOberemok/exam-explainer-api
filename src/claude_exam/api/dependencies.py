import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from bson import ObjectId
from fastapi import BackgroundTasks, Depends, Query, Request
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api import collections
from claude_exam.api.collections import database
from claude_exam.api.config import Settings, get_settings
from claude_exam.api.findings.repository import (
    CampaignRepository,
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
    ThemeRepository,
)
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.game.card_findings import CardFindings
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.card_search import CardSearch
from claude_exam.api.game.card_service import CardService
from claude_exam.api.game.errors import (
    QuestionNotFound,
    RoundNotFound,
)
from claude_exam.api.game.learned_repository import LearnedRepository
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.ids import object_id
from claude_exam.api.llm.errors import LlmNotConfigured, ProviderNotIca
from claude_exam.api.llm.providers import NotConfigured
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.errors import JobRunning
from claude_exam.api.pipeline.evaluation_service import EvaluationService
from claude_exam.api.pipeline.hold_service import HoldService
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.records import (
    CaseRepository,
    DecompositionRepository,
    ExplainerRepository,
    GameQuestionRepository,
    ObjectivesRepository,
    StoryRepository,
)
from claude_exam.api.pipeline.records_service import QuestionRecords
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.ingest_service import IngestService
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.service import QuestionFilters, QuestionService

# The providers below are `async` though most await nothing: FastAPI sends a sync one
# through the thread pool, and a game request has more than twenty of them.
SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_llm(request: Request) -> InterrogationService:
    """The model provider the pipeline asks (`llm.providers.build_llm`)."""
    return request.app.state.llm


LlmDep = Annotated[InterrogationService, Depends(get_llm)]


async def get_ica_client(request: Request) -> IcaClient:
    """The raw ICA client, for the `/ica` routes (assistants and agents are ICA-only).
    503 when the configured provider is not ICA, or has no settings."""
    client = getattr(request.app.state, "ica_client", None)
    if client is None:
        if isinstance(getattr(request.app.state, "llm", None), NotConfigured):
            raise LlmNotConfigured()
        raise ProviderNotIca()
    return client


IcaClientDep = Annotated[IcaClient, Depends(get_ica_client)]


async def get_async_collection(request: Request) -> AsyncCollection:
    """The `examination` collection (the question bank)."""
    return database(request)[collections.EXAMINATION]


AsyncCollectionDep = Annotated[AsyncCollection, Depends(get_async_collection)]


async def get_async_objectives_collection(request: Request) -> AsyncCollection:
    """Learning-objective tags, one record per examination question."""
    return database(request)[collections.OBJECTIVES]


AsyncObjectivesCollectionDep = Annotated[AsyncCollection, Depends(get_async_objectives_collection)]


async def get_async_story_collection(request: Request) -> AsyncCollection:
    """Story records (chapter stage and story lines), one per examination question."""
    return database(request)[collections.STORY]


AsyncStoryCollectionDep = Annotated[AsyncCollection, Depends(get_async_story_collection)]


async def get_async_decomposition_collection(request: Request) -> AsyncCollection:
    """Question decompositions, flows and resolutions, one record per question."""
    return database(request)[collections.DECOMPOSITION]


AsyncDecompositionCollectionDep = Annotated[AsyncCollection, Depends(get_async_decomposition_collection)]


async def get_async_game_question_collection(request: Request) -> AsyncCollection:
    """The composed game documents (`compose.py`), one per question the game serves."""
    return database(request)[collections.GAME_QUESTION]


AsyncGameQuestionCollectionDep = Annotated[AsyncCollection, Depends(get_async_game_question_collection)]


async def get_async_rounds_collection(request: Request) -> AsyncCollection:
    """Game rounds: which questions a round holds and what has been answered."""
    return database(request)[collections.ROUNDS]


AsyncRoundsCollectionDep = Annotated[AsyncCollection, Depends(get_async_rounds_collection)]


async def get_async_learned_collection(request: Request) -> AsyncCollection:
    """The questions each player has learned."""
    return database(request)[collections.LEARNED]


AsyncLearnedCollectionDep = Annotated[AsyncCollection, Depends(get_async_learned_collection)]


async def get_async_learned_resets_collection(request: Request) -> AsyncCollection:
    """When each player last reset what they learned."""
    return database(request)[collections.LEARNED_RESETS]


AsyncLearnedResetsCollectionDep = Annotated[AsyncCollection, Depends(get_async_learned_resets_collection)]


async def get_simplification_lock(request: Request) -> asyncio.Semaphore:
    return request.app.state.simplification_lock


SimplificationLockDep = Annotated[asyncio.Semaphore, Depends(get_simplification_lock)]


def refuse_while_a_job_runs(lock: asyncio.Semaphore) -> None:
    """A route that asks the model on its own shares the job lock, so it never adds model
    load on top of a running job: while one runs it answers 409 instead of waiting."""
    if lock.locked():
        raise JobRunning()


async def hold_job_lock(lock: SimplificationLockDep) -> AsyncIterator[None]:
    """Holds the job lock for the route's body (409 while a job runs)."""
    refuse_while_a_job_runs(lock)
    async with lock:
        yield


# `scope="function"`: the lock is released when the route returns, before the response
# is sent.
ExclusiveRunDep = Annotated[None, Depends(hold_job_lock, scope="function")]


async def get_pipeline_concurrency(request: Request) -> int:
    """Questions a pipeline job works on at the same time (`PIPELINE_CONCURRENCY`)."""
    return getattr(request.app.state, "pipeline_concurrency", 1)


PipelineConcurrencyDep = Annotated[int, Depends(get_pipeline_concurrency)]


async def get_async_jobs_collection(request: Request) -> AsyncCollection:
    return database(request)[collections.JOBS]


AsyncJobsCollectionDep = Annotated[AsyncCollection, Depends(get_async_jobs_collection)]


async def get_question_object_id(question_id: str) -> ObjectId:
    """Path `question_id` as an ObjectId; a malformed id is a 404, not a 422."""
    return object_id(question_id, QuestionNotFound)


QuestionObjectIdDep = Annotated[ObjectId, Depends(get_question_object_id)]


async def get_question_repository(collection: AsyncCollectionDep) -> QuestionRepository:
    return QuestionRepository(collection)


QuestionRepositoryDep = Annotated[QuestionRepository, Depends(get_question_repository)]


async def get_question_service(questions: QuestionRepositoryDep) -> QuestionService:
    """The question bank: read, search, create (`questions/service.py`)."""
    return QuestionService(questions)


QuestionServiceDep = Annotated[QuestionService, Depends(get_question_service)]


async def get_examination_doc(question_id: QuestionObjectIdDep, service: QuestionServiceDep) -> dict:
    """The `examination` document of the path's `question_id` (404 `question_not_found`
    when there is none)."""
    return await service.get_document(question_id)


ExaminationDocDep = Annotated[dict, Depends(get_examination_doc)]


# The repositories of the records the pipeline derives from a question
# (`pipeline/records.py`), each over its collection dependency so tests can override
# the collections.
async def get_objectives_repository(collection: AsyncObjectivesCollectionDep) -> ObjectivesRepository:
    return ObjectivesRepository(collection)


ObjectivesRepoDep = Annotated[ObjectivesRepository, Depends(get_objectives_repository)]


async def get_story_repository(collection: AsyncStoryCollectionDep) -> StoryRepository:
    return StoryRepository(collection)


StoryRepoDep = Annotated[StoryRepository, Depends(get_story_repository)]


async def get_decomposition_repository(
    collection: AsyncDecompositionCollectionDep,
) -> DecompositionRepository:
    return DecompositionRepository(collection)


DecompositionRepoDep = Annotated[DecompositionRepository, Depends(get_decomposition_repository)]


async def get_game_question_repository(
    collection: AsyncGameQuestionCollectionDep,
) -> GameQuestionRepository:
    return GameQuestionRepository(collection)


GameQuestionRepoDep = Annotated[GameQuestionRepository, Depends(get_game_question_repository)]


async def get_async_question_findings_collection(request: Request) -> AsyncCollection:
    """The vault's titles, tags and entity links of questions, one record per question (`findings/`)."""
    return database(request)[collections.QUESTION_FINDINGS]


AsyncQuestionFindingsCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_question_findings_collection)
]


async def get_async_entity_catalog_collection(request: Request) -> AsyncCollection:
    """The vault's entity catalog, one document (`findings/`)."""
    return database(request)[collections.ENTITY_CATALOG]


AsyncEntityCatalogCollectionDep = Annotated[AsyncCollection, Depends(get_async_entity_catalog_collection)]


async def get_async_problems_collection(request: Request) -> AsyncCollection:
    """The vault's problem groups (`findings/`)."""
    return database(request)[collections.PROBLEMS]


AsyncProblemsCollectionDep = Annotated[AsyncCollection, Depends(get_async_problems_collection)]


async def get_async_capability_map_collection(request: Request) -> AsyncCollection:
    """The vault's capability map (`findings/`)."""
    return database(request)[collections.CAPABILITY_MAP]


AsyncCapabilityMapCollectionDep = Annotated[AsyncCollection, Depends(get_async_capability_map_collection)]


async def get_async_knowledge_relations_collection(request: Request) -> AsyncCollection:
    """The vault's curated relations between hubs and between objectives (`findings/`)."""
    return database(request)[collections.KNOWLEDGE_RELATIONS]


AsyncKnowledgeRelationsCollectionDep = Annotated[
    AsyncCollection, Depends(get_async_knowledge_relations_collection)
]


async def get_async_case_collection(request: Request) -> AsyncCollection:
    """`question_case`: each question's inputs and outputs (`pipeline/case.py`)."""
    return database(request)[collections.CASE]


AsyncCaseCollectionDep = Annotated[AsyncCollection, Depends(get_async_case_collection)]


async def get_async_explainer_collection(request: Request) -> AsyncCollection:
    """`question_explainer`: each question in simple words (`pipeline/explainer.py`)."""
    return database(request)[collections.EXPLAINER]


AsyncExplainerCollectionDep = Annotated[AsyncCollection, Depends(get_async_explainer_collection)]


async def get_stores(
    questions: QuestionRepositoryDep,
    objectives: ObjectivesRepoDep,
    story: StoryRepoDep,
    decomposition: DecompositionRepoDep,
    game_question: GameQuestionRepoDep,
    findings: AsyncQuestionFindingsCollectionDep,
    entity_catalog: AsyncEntityCatalogCollectionDep,
    problems: AsyncProblemsCollectionDep,
    capability_map: AsyncCapabilityMapCollectionDep,
    case: AsyncCaseCollectionDep,
    explainer: AsyncExplainerCollectionDep,
) -> Stores:
    """Every repository a pipeline job reads and writes (and the vault's entity catalog
    and links, which compose reads; the hubs and the capability map, which place a
    developer question in its chapter)."""
    return Stores(
        questions,
        objectives,
        story,
        decomposition,
        game_question,
        QuestionFindingsRepository(findings),
        EntityCatalogRepository(entity_catalog),
        ProblemRepository(problems),
        CapabilityMapRepository(capability_map),
        CaseRepository(case),
        ExplainerRepository(explainer),
    )


StoresDep = Annotated[Stores, Depends(get_stores)]


async def get_question_records(stores: StoresDep) -> QuestionRecords:
    """Reads what the pipeline stored for a question (`pipeline/records_service.py`)."""
    return stores.records


QuestionRecordsDep = Annotated[QuestionRecords, Depends(get_question_records)]


async def get_job_repository(collection: AsyncJobsCollectionDep) -> JobRepository:
    return JobRepository(collection)


JobRepoDep = Annotated[JobRepository, Depends(get_job_repository)]


async def get_pipeline_service(
    stores: StoresDep,
    jobs: JobRepoDep,
    llm: LlmDep,
    lock: SimplificationLockDep,
    concurrency: PipelineConcurrencyDep,
    background_tasks: BackgroundTasks,
) -> PipelineService:
    """Jobs, backfills and single steps (`pipeline/service.py`)."""
    return PipelineService(stores, jobs, llm, lock, concurrency, background_tasks)


PipelineServiceDep = Annotated[PipelineService, Depends(get_pipeline_service)]


async def get_ingest_service(questions: QuestionServiceDep, pipeline: PipelineServiceDep) -> IngestService:
    """An upload: store the questions, then start their job (`questions/ingest_service.py`)."""
    return IngestService(questions, pipeline)


IngestServiceDep = Annotated[IngestService, Depends(get_ingest_service)]


async def get_hold_service(stores: StoresDep) -> HoldService:
    """Holding and releasing questions (`pipeline/hold_service.py`)."""
    return HoldService(stores)


HoldServiceDep = Annotated[HoldService, Depends(get_hold_service)]


async def get_evaluation_service(
    records: QuestionRecordsDep,
    pipeline: PipelineServiceDep,
    holds: HoldServiceDep,
    llm: LlmDep,
) -> EvaluationService:
    """The prompt evaluation page (`pipeline/evaluation_service.py`)."""
    return EvaluationService(records, pipeline, holds, llm)


EvaluationServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]


async def get_problem_repository(collection: AsyncProblemsCollectionDep) -> ProblemRepository:
    return ProblemRepository(collection)


ProblemRepoDep = Annotated[ProblemRepository, Depends(get_problem_repository)]


async def get_async_problem_colours_collection(request: Request) -> AsyncCollection:
    """Each problem's permanent crate colour (`findings/`)."""
    return database(request)[collections.PROBLEM_COLOURS]


AsyncProblemColoursCollectionDep = Annotated[AsyncCollection, Depends(get_async_problem_colours_collection)]


async def get_problem_colour_repository(
    collection: AsyncProblemColoursCollectionDep,
) -> ProblemColourRepository:
    return ProblemColourRepository(collection)


ProblemColourRepoDep = Annotated[ProblemColourRepository, Depends(get_problem_colour_repository)]


async def get_capability_map_repository(
    collection: AsyncCapabilityMapCollectionDep,
) -> CapabilityMapRepository:
    return CapabilityMapRepository(collection)


CapabilityMapRepoDep = Annotated[CapabilityMapRepository, Depends(get_capability_map_repository)]


async def get_question_findings_repository(
    collection: AsyncQuestionFindingsCollectionDep,
) -> QuestionFindingsRepository:
    return QuestionFindingsRepository(collection)


QuestionFindingsRepoDep = Annotated[QuestionFindingsRepository, Depends(get_question_findings_repository)]


async def get_findings_service(
    questions: QuestionRepositoryDep,
    problems: ProblemRepoDep,
    findings: QuestionFindingsRepoDep,
    colours: ProblemColourRepoDep,
    capability_map: CapabilityMapRepoDep,
) -> FindingsService:
    """The vault's findings: read them (`findings/service.py`)."""
    return FindingsService(questions, problems, findings, colours, capability_map)


FindingsServiceDep = Annotated[FindingsService, Depends(get_findings_service)]


async def get_round_object_id(round_id: str) -> ObjectId:
    """Path `round_id` as an ObjectId; a malformed id is a 404, like an expired round."""
    return object_id(round_id, RoundNotFound)


RoundObjectIdDep = Annotated[ObjectId, Depends(get_round_object_id)]


async def get_card_repository(cards: AsyncGameQuestionCollectionDep) -> CardRepository:
    """`game_question` as the game reads it: served documents, never the key."""
    return CardRepository(cards)


CardRepositoryDep = Annotated[CardRepository, Depends(get_card_repository)]


async def get_round_repository(rounds: AsyncRoundsCollectionDep) -> RoundRepository:
    return RoundRepository(rounds)


RoundRepositoryDep = Annotated[RoundRepository, Depends(get_round_repository)]


async def get_learned_repository(
    learned: AsyncLearnedCollectionDep, resets: AsyncLearnedResetsCollectionDep
) -> LearnedRepository:
    return LearnedRepository(learned, resets)


LearnedRepositoryDep = Annotated[LearnedRepository, Depends(get_learned_repository)]


async def get_async_campaigns_collection(request: Request) -> AsyncCollection:
    """`campaigns`: the approved campaign of a map domain (`scripts/load_campaign.py`)."""
    return database(request)[collections.CAMPAIGNS]


AsyncCampaignsCollectionDep = Annotated[AsyncCollection, Depends(get_async_campaigns_collection)]


async def get_async_game_theme_collection(request: Request) -> AsyncCollection:
    """`game_theme`: the theme the game shows (`scripts/load_campaign.py --theme`)."""
    return database(request)[collections.GAME_THEME]


AsyncGameThemeCollectionDep = Annotated[AsyncCollection, Depends(get_async_game_theme_collection)]


async def get_card_findings(
    problems: ProblemRepoDep,
    findings: QuestionFindingsRepoDep,
    colours: ProblemColourRepoDep,
    capability_map: CapabilityMapRepoDep,
    relations: AsyncKnowledgeRelationsCollectionDep,
    campaigns: AsyncCampaignsCollectionDep,
    theme: AsyncGameThemeCollectionDep,
) -> CardFindings:
    """What the game may see of the vault's findings (`game/card_findings.py`), with the
    learning tiers of the curated relations."""
    return CardFindings(
        problems,
        findings,
        colours,
        capability_map,
        KnowledgeRelationRepository(relations),
        CampaignRepository(campaigns),
        ThemeRepository(theme),
    )


CardFindingsDep = Annotated[CardFindings, Depends(get_card_findings)]


async def get_card_service(
    cards: CardRepositoryDep,
    rounds: RoundRepositoryDep,
    questions: QuestionRepositoryDep,
    findings: CardFindingsDep,
    learned: LearnedRepositoryDep,
) -> CardService:
    """The `/v2/game` service, over the composed `game_question` documents."""
    return CardService(cards, rounds, questions, findings, learned)


CardServiceDep = Annotated[CardService, Depends(get_card_service)]


async def get_card_search(
    cards: CardRepositoryDep,
    questions: QuestionRepositoryDep,
    findings: CardFindingsDep,
    learned: LearnedRepositoryDep,
) -> CardSearch:
    """The `/v2` game search (`game/card_search.py`)."""
    return CardSearch(cards, questions, findings, learned)


CardSearchDep = Annotated[CardSearch, Depends(get_card_search)]


@dataclass
class Pagination:
    offset: int
    limit: int


async def get_pagination(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> Pagination:
    return Pagination(offset=offset, limit=limit)


PaginationDep = Annotated[Pagination, Depends(get_pagination)]


async def get_question_filters(
    source: str | None = None,
    section: str | None = None,
    assessment_type: str | None = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
) -> QuestionFilters:
    return QuestionFilters(source=source, section=section, assessment_type=assessment_type, q=q)


QuestionFiltersDep = Annotated[QuestionFilters, Depends(get_question_filters)]
