import json
from typing import Annotated

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import ValidationError

from claude_exam.api.dependencies import (
    AsyncCollectionDep,
    AsyncDecompositionCollectionDep,
    AsyncGameQuestionCollectionDep,
    AsyncJobsCollectionDep,
    AsyncMongoClientDep,
    AsyncObjectivesCollectionDep,
    AsyncStoryCollectionDep,
    ExaminationDocDep,
    ExclusiveRunDep,
    LlmDep,
    PipelineConcurrencyDep,
    QuestionObjectIdDep,
    SimplificationLockDep,
)
from claude_exam.api.game.domain import story_of
from claude_exam.api.ingest import plan_import
from claude_exam.api.llm.types import ModelId
from claude_exam.api.normalization import normalize_result
from claude_exam.api.pipeline import hold
from claude_exam.api.pipeline.batch import (
    Stores,
    is_current,
    missing_stages,
    new_job,
    run_simplification_job,
)
from claude_exam.api.pipeline.beat import beat_and_store
from claude_exam.api.pipeline.decompose import decompose_and_store, read_decomposition
from claude_exam.api.pipeline.flow import flow_and_store, resolve_and_store
from claude_exam.api.pipeline.icons import assign_and_store
from claude_exam.api.pipeline.objectives import tag_and_store
from claude_exam.api.pipeline.story import story_and_store
from claude_exam.api.schemas import (
    DecompositionRecord,
    EntitiesBackfill,
    ImportResult,
    JobMode,
    QuestionObjectives,
    QuestionStory,
    SimplificationJob,
)
from claude_exam.api.security import require_api_key

# Study/admin routes: they need the API key when one is configured.
router = APIRouter(
    prefix="/examination", tags=["examination"], dependencies=[Depends(require_api_key)]
)

ModelIdQuery = Annotated[
    ModelId, Query(description="Model the job or call uses")
]
MaxTokensQuery = Annotated[
    int | None, Query(ge=1, description="Token limit for the reply")
]


class _JobStarter:
    """What every route that starts a background job needs, as one dependency."""

    def __init__(
        self,
        jobs: AsyncJobsCollectionDep,
        mongo: AsyncMongoClientDep,
        llm: LlmDep,
        lock: SimplificationLockDep,
        concurrency: PipelineConcurrencyDep,
        background_tasks: BackgroundTasks,
    ) -> None:
        self.jobs, self.mongo, self.llm, self.lock = jobs, mongo, llm, lock
        self.concurrency, self.background_tasks = concurrency, background_tasks

    async def start(
        self,
        source: str,
        question_ids: list[ObjectId],
        model_id: ModelId,
        mode: JobMode,
        only_missing: bool = False,
    ) -> str | None:
        """Queue a job for `question_ids` and return its id; None when there are none."""
        if not question_ids:
            return None
        job = await self.jobs.insert_one(
            new_job(source, model_id, len(question_ids), mode, only_missing)
        )
        self.background_tasks.add_task(
            run_simplification_job,
            self.mongo,
            self.llm,
            self.lock,
            job.inserted_id,
            question_ids,
            model_id,
            mode,
            only_missing,
            self.concurrency,
        )
        return str(job.inserted_id)


JobStarterDep = Annotated[_JobStarter, Depends(_JobStarter)]


@router.post("/import")
async def import_practice_exam(
    file: UploadFile,
    collection: AsyncCollectionDep,
    starter: JobStarterDep,
    simplify: Annotated[
        bool, Query(description="Start the background pipeline job after import")
    ] = True,
    manual: Annotated[
        bool,
        Query(
            description="Store the questions held for manual processing: no job starts, "
            "the game does not play them and the backfills skip them until each is "
            "processed from the evaluation page (or released by hand)"
        ),
    ] = False,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    dry_run: Annotated[
        bool,
        Query(description="Store nothing and start no job: only report what an import would do"),
    ] = False,
) -> ImportResult:
    """
    Import a practice-exam JSON file. A question the bank already holds (same question
    text and answers) is left out, so the same file can be uploaded again. Unless
    `simplify=false`, a background job then runs the whole pipeline for each new
    question (job mode "full": objectives, story, decomposition with its parts and
    entities, icons, flow, resolution, compose);
    track it via `GET /examination/jobs/{job_id}`.

    The result also says what the pipeline cannot do for the new questions until a
    catalog is extended (`unknown_scenarios`, `unknown_sections`). Call it with
    `dry_run=true` first to see that before anything is stored.

    With `manual=true` no job starts whatever `simplify` says: the questions are stored
    held (`pipeline_mode: "manual"`, see `hold.py`) and processed one by one from the
    evaluation page; a question is released into the game once its steps are done.
    """
    try:
        data = json.loads(await file.read())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="expected a top-level JSON object")

    results = data.get("results")
    if not isinstance(results, list):
        raise HTTPException(status_code=400, detail="expected a top-level 'results' array")
    if not all(isinstance(item, dict) for item in results):
        raise HTTPException(status_code=400, detail="each item in 'results' must be an object")

    source = file.filename or "unknown"
    documents = [normalize_result(item, source) for item in results]
    hashes = [doc["text_hash"] for doc in documents]
    stored = {
        doc["text_hash"]
        async for doc in collection.find({"text_hash": {"$in": hashes}}, {"text_hash": 1})
    }
    new, report = plan_import(documents, stored)
    if dry_run:
        return ImportResult(source=source, inserted=0, dry_run=True, **report)

    if manual:
        new = [{**doc, hold.FIELD: hold.MANUAL} for doc in new]
    inserted_ids: list[ObjectId] = []
    if new:
        inserted_ids = (await collection.insert_many(new)).inserted_ids

    job_id: str | None = None
    if simplify and not manual:
        job_id = await starter.start(source, inserted_ids, model_id, "full")

    return ImportResult(
        source=source, inserted=len(inserted_ids), job_id=job_id, manual=manual, **report
    )


@router.post("/pipeline/backfill", status_code=202)
async def backfill_pipeline(
    collection: AsyncCollectionDep,
    objectives: AsyncObjectivesCollectionDep,
    story: AsyncStoryCollectionDep,
    decomposition: AsyncDecompositionCollectionDep,
    game_question: AsyncGameQuestionCollectionDep,
    starter: JobStarterDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    only_missing: Annotated[
        bool,
        Query(
            description="Only questions that lack a step or have one written with an "
            "older prompt or catalog, and only those steps"
        ),
    ] = True,
    source: Annotated[
        str | None, Query(max_length=300, description="Only questions imported from this file")
    ] = None,
    limit: Annotated[
        int | None, Query(ge=1, description="Process at most this many questions")
    ] = None,
    include_manual: Annotated[
        bool,
        Query(description="Also questions held for manual processing (imported with manual=true)"),
    ] = False,
) -> EntitiesBackfill:
    """
    Start a background job that runs the whole pipeline (job mode "full") for stored
    questions. By default it does only what is missing or outdated, step by step, so
    it is how an interrupted import is resumed and how a changed prompt or catalog is
    applied; `only_missing=false` redoes everything. Track it via
    `GET /examination/jobs/{job_id}`.
    """
    stores = Stores(collection, objectives, story, decomposition, game_question)
    question_ids: list[ObjectId] = []
    query = hold.with_hold({"source": source} if source else {}, include_manual)
    async for doc in collection.find(query):
        if only_missing and not await missing_stages("full", stores, doc):
            continue
        question_ids.append(doc["_id"])
        if limit is not None and len(question_ids) >= limit:
            break
    job_id = await starter.start("pipeline-backfill", question_ids, model_id, "full", only_missing)
    return EntitiesBackfill(job_id=job_id, total=len(question_ids))


@router.post("/{question_id}/icons")
async def pick_question_icons(
    doc: ExaminationDocDep,
    decomposition: AsyncDecompositionCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """
    (Re)pick the icons of one decomposed question through the model: one key from the icon
    catalog for each of its entities, for the question and for each answer. Only the
    icon fields change. 404 without a decomposition; answers 409 while a job runs.
    """
    return await assign_and_store(llm, decomposition, doc, model_id, max_tokens)


@router.post("/icons/backfill", status_code=202)
async def backfill_icons(
    collection: AsyncCollectionDep,
    decomposition: AsyncDecompositionCollectionDep,
    starter: JobStarterDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    only_missing: Annotated[
        bool, Query(description="Skip questions whose icons are current")
    ] = True,
    include_manual: Annotated[
        bool,
        Query(description="Also questions held for manual processing (imported with manual=true)"),
    ] = False,
) -> EntitiesBackfill:
    """
    Start a background job that picks icons for decomposed questions (by default only
    those without current icons: none yet, or picked from another catalog, prompt or
    set of entities); track it via `GET /examination/jobs/{job_id}`.
    """
    stores = Stores(collection, None, None, decomposition)
    question_ids: list[ObjectId] = []
    async for record in decomposition.find({}, {"question_id": 1}):
        if not ObjectId.is_valid(record.get("question_id", "")):
            continue
        doc = await collection.find_one({"_id": ObjectId(record["question_id"])})
        if doc is None or (hold.is_held(doc) and not include_manual):
            continue
        if only_missing and await is_current("icons", stores, doc):
            continue
        question_ids.append(doc["_id"])
    job_id = await starter.start("icons-backfill", question_ids, model_id, "icons", only_missing)
    return EntitiesBackfill(job_id=job_id, total=len(question_ids))


@router.get("/{question_id}/decomposition")
async def get_question_decomposition(
    question_id: QuestionObjectIdDep,
    decomposition: AsyncDecompositionCollectionDep,
) -> DecompositionRecord:
    """The stored decomposition, pre-answer flow and resolution of one question (404
    when it has none). Includes the answer key (the resolution)."""
    record = await decomposition.find_one({"question_id": str(question_id)})
    if record is None:
        raise HTTPException(status_code=404, detail="question has no decomposition")
    try:
        return DecompositionRecord(**record)
    except ValidationError as exc:
        # A decomposition of an older shape: what it holds is outdated anyway.
        raise HTTPException(
            status_code=404,
            detail="the stored decomposition is outdated or malformed; decompose it again",
        ) from exc


@router.post("/{question_id}/decompose")
async def decompose_question(
    doc: ExaminationDocDep,
    decomposition: AsyncDecompositionCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the decomposition of one question (key-free, `decompose.py`), with its
    parts and entities. Its old icons, flow and resolution are cleared: run the pipeline
    backfill (or `/icons`, `/flow`, `/resolve`) after it. 409 while a job runs."""
    return await decompose_and_store(llm, decomposition, doc, model_id, max_tokens)


@router.post("/{question_id}/flow")
async def draw_question_flow(
    doc: ExaminationDocDep,
    decomposition: AsyncDecompositionCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the pre-answer flow of a decomposed question (key-free, `flow.py`);
    its resolution is cleared. 404 without a current decomposition, 409 while a job
    runs."""
    return await flow_and_store(llm, decomposition, doc, model_id, max_tokens)


@router.post("/{question_id}/resolve")
async def resolve_question(
    doc: ExaminationDocDep,
    decomposition: AsyncDecompositionCollectionDep,
    story: AsyncStoryCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the resolution of a question with a current flow (sees the key,
    `flow.py`), its consequences set in the question's place in the story. 404 without
    a flow, 409 while a job runs. The game document (`compose`) is outdated until the
    next full or compose job."""
    place = story_of(doc, await story.find_one({"question_id": str(doc["_id"])}))
    return await resolve_and_store(
        llm, decomposition, doc, model_id, max_tokens, place=place
    )


@router.post("/{question_id}/objectives")
async def tag_question_objectives(
    doc: ExaminationDocDep,
    objectives: AsyncObjectivesCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> QuestionObjectives:
    """
    (Re)tag one question through the model with its learning objectives, level, difficulty
    and what each wrong answer reveals, replacing its `question_objectives` record.
    422 when the catalog has no objectives for the question's section. Answers 409
    while a job runs, like the entity route.
    """
    return await tag_and_store(llm, objectives, doc, model_id, max_tokens)


@router.post("/objectives/backfill", status_code=202)
async def backfill_objectives(
    collection: AsyncCollectionDep,
    objectives: AsyncObjectivesCollectionDep,
    starter: JobStarterDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    only_missing: Annotated[
        bool,
        Query(description="Skip questions already tagged with the current catalog and prompt"),
    ] = True,
    section: Annotated[
        str | None, Query(max_length=200, description="Only questions of this section")
    ] = None,
    limit: Annotated[
        int | None, Query(ge=1, description="Tag at most this many questions")
    ] = None,
    include_manual: Annotated[
        bool,
        Query(description="Also questions held for manual processing (imported with manual=true)"),
    ] = False,
) -> EntitiesBackfill:
    """
    Start a background job that tags questions with learning objectives (by default
    only those not tagged yet, or tagged before the objective catalog or the prompt
    last changed, so running it again after editing the catalog redoes everything);
    track it via `GET /examination/jobs/{job_id}`.
    """
    question_ids: list[ObjectId] = []
    stores = Stores(collection, objectives, None)
    query = hold.with_hold({"section": section} if section else {}, include_manual)
    async for doc in collection.find(query):
        if only_missing and await is_current("objectives", stores, doc):
            continue
        question_ids.append(doc["_id"])
        if limit is not None and len(question_ids) >= limit:
            break
    job_id = await starter.start(
        "objectives-backfill", question_ids, model_id, "objectives", only_missing
    )
    return EntitiesBackfill(job_id=job_id, total=len(question_ids))


@router.post("/{question_id}/story")
async def write_question_story(
    doc: ExaminationDocDep,
    story: AsyncStoryCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> QuestionStory:
    """
    (Re)write the story of one question through the model: the stage of its chapter and the
    lines shown after it (and the chapter itself for a question without a
    scenario paragraph), replacing its `question_story` record (also a hand-written
    seed record; load the seed again to restore that). It clears the beat, written for
    the old stage: write it again with `POST /examination/{id}/beat` (a story job does
    both). 422 when the question's scenario
    paragraph is not in the scenario catalog. Answers 409 while a job runs, like the
    entity route.
    """
    return await story_and_store(llm, story, doc, model_id, max_tokens)


@router.post("/{question_id}/beat")
async def write_question_beat(
    doc: ExaminationDocDep,
    story: AsyncStoryCollectionDep,
    decomposition: AsyncDecompositionCollectionDep,
    llm: LlmDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    max_tokens: MaxTokensQuery = None,
) -> QuestionStory:
    """
    (Re)write the beat of one question through the model, key-free: the line shown before it,
    stored on its `question_story` record (a seed's hand-written beat too). 404 without
    a current story record (the stage comes from it); 409 while a job runs.
    """
    record = await decomposition.find_one({"question_id": str(doc["_id"])})
    return await beat_and_store(
        llm, story, doc, model_id, max_tokens, read_decomposition(record, doc)
    )


@router.post("/story/backfill", status_code=202)
async def backfill_story(
    collection: AsyncCollectionDep,
    story: AsyncStoryCollectionDep,
    starter: JobStarterDep,
    model_id: ModelIdQuery = "claude-haiku-5-5",
    only_missing: Annotated[
        bool,
        Query(
            description="Skip questions with a seed record or one written with the "
            "current scenario catalog and prompt"
        ),
    ] = True,
    limit: Annotated[
        int | None, Query(ge=1, description="Write at most this many stories")
    ] = None,
    include_manual: Annotated[
        bool,
        Query(description="Also questions held for manual processing (imported with manual=true)"),
    ] = False,
) -> EntitiesBackfill:
    """
    Start a background job that writes the story of questions (by default only those
    without a current record, so questions covered by the seed file cost nothing and
    a new import is the usual reason to run it); track it via
    `GET /examination/jobs/{job_id}`.
    """
    question_ids: list[ObjectId] = []
    stores = Stores(collection, None, story)
    async for doc in collection.find(hold.with_hold({}, include_manual)):
        if only_missing and not await missing_stages("story", stores, doc):
            continue
        question_ids.append(doc["_id"])
        if limit is not None and len(question_ids) >= limit:
            break
    job_id = await starter.start("story-backfill", question_ids, model_id, "story", only_missing)
    return EntitiesBackfill(job_id=job_id, total=len(question_ids))


@router.get("/jobs/{job_id}")
async def get_simplification_job(
    job_id: str, jobs: AsyncJobsCollectionDep
) -> SimplificationJob:
    try:
        object_id = ObjectId(job_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="job not found") from exc

    doc = await jobs.find_one({"_id": object_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="job not found")
    doc["id"] = str(doc.pop("_id"))
    return SimplificationJob(**doc)
