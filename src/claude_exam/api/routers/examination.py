from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, UploadFile

from claude_exam.api.dependencies import (
    ExaminationDocDep,
    ExclusiveRunDep,
    IngestServiceDep,
    PipelineServiceDep,
    QuestionObjectIdDep,
    QuestionRecordsDep,
)
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.schemas.case import QuestionCase
from claude_exam.api.schemas.explainer import QuestionExplainer
from claude_exam.api.schemas.decomposition import DecompositionRecord
from claude_exam.api.schemas.game import OBJECT_ID_PATTERN
from claude_exam.api.schemas.jobs import BackfillStarted, SimplificationJob
from claude_exam.api.kinds import QuestionKind
from claude_exam.api.schemas.questions import ImportResult
from claude_exam.api.schemas.records import QuestionObjectives, QuestionStory
from claude_exam.api.security import require_api_key

# Study/admin routes: they need the API key when one is configured. Each route is one
# call of a service: `IngestService` (the upload), `PipelineService` (jobs, backfills,
# single steps), `QuestionRecords` (reading what the pipeline stored).
router = APIRouter(
    prefix="/examination", tags=["examination"], dependencies=[Depends(require_api_key)]
)

ModelIdQuery = Annotated[
    ModelId, Query(description="Model the job or call uses")
]
MaxTokensQuery = Annotated[
    int | None, Query(ge=1, description="Token limit for the reply")
]
SourceQuery = Annotated[
    str | None, Query(max_length=300, description="Only questions imported from this file")
]
LimitQuery = Annotated[int | None, Query(ge=1, description="Process at most this many questions")]
IncludeManualQuery = Annotated[
    bool,
    Query(description="Also questions held for manual processing (imported with manual=true)"),
]


@router.post("/import")
async def import_practice_exam(
    file: UploadFile,
    ingest: IngestServiceDep,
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
    model_id: ModelIdQuery = DEFAULT_MODEL,
    dry_run: Annotated[
        bool,
        Query(description="Store nothing and start no job: only report what an import would do"),
    ] = False,
    kind: Annotated[
        QuestionKind | None,
        Query(
            description="Which exam the file's questions belong to. Left out, the file "
            "name must name it (architect or developer in it), else the upload is refused"
        ),
    ] = None,
) -> ImportResult:
    """
    Import a practice-exam JSON file. A question the bank already holds (same question
    text and answers) is left out, so the same file can be uploaded again. Unless
    `simplify=false`, a background job then runs the whole pipeline for each new
    question (job mode "full": objectives, story, decomposition, visual entities,
    background, briefing, beat, flow, answer steps, resolution, play-out,
    compose); track it via `GET /examination/jobs/{job_id}`.

    Every question of the file is stored as the exam `kind` says, or the file name
    names; it is never guessed from the questions' shape (both exams may carry a
    `SCENARIO:` paragraph). A file whose name names neither exam needs `kind` (400
    `invalid_import` otherwise).

    The result also says what the pipeline cannot do for the new questions until a
    catalog is extended (`unknown_scenarios`, `unknown_sections`). Call it with
    `dry_run=true` first to see that before anything is stored.

    With `manual=true` no job starts whatever `simplify` says: the questions are stored
    held (`pipeline_mode: "manual"`, see `hold.py`) and processed one by one from the
    evaluation page; a question is released into the game once its steps are done.
    """
    return await ingest.import_file(
        await file.read(),
        file.filename or "unknown",
        model_id=model_id,
        simplify=simplify,
        manual=manual,
        dry_run=dry_run,
        kind=kind,
    )


@router.post("/pipeline/backfill", status_code=202)
async def backfill_pipeline(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(
            description="Only questions that lack a step or have one written with an "
            "older prompt or catalog, and only those steps"
        ),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job that runs the whole pipeline (job mode "full") for stored
    questions. By default it does only what is missing or outdated, step by step, so
    it is how an interrupted import is resumed and how a changed prompt or catalog is
    applied; `only_missing=false` redoes everything. Track it via
    `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "full",
        model_id,
        label="pipeline-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
    )


@router.get("/{question_id}/decomposition")
async def get_question_decomposition(
    question_id: QuestionObjectIdDep, records: QuestionRecordsDep
) -> DecompositionRecord:
    """The stored decomposition, pre-answer flow and resolution of one question (404
    `missing_input` when it has none, or only one of an older shape). Includes the
    answer key (the resolution)."""
    return await records.decomposition_record(str(question_id))


@router.post("/{question_id}/decompose")
async def decompose_question(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the decomposition of one question (key-free, `decompose.py`). Everything
    built on the old one is cleared (visual entities, background, briefing, flow,
    answer steps, resolution, play-out): run the pipeline backfill, or the steps' own
    routes, after it. 409 while a job runs."""
    return await pipeline.run_step("decompose", doc, model_id, max_tokens)


@router.post("/{question_id}/flow")
async def draw_question_flow(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the pre-answer flow of a decomposed question (key-free, `flow.py`);
    its resolution is cleared. 404 without a current decomposition, 409 while a job
    runs."""
    return await pipeline.run_step("flow", doc, model_id, max_tokens)


@router.post("/{question_id}/entities")
async def build_entities(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
) -> DecompositionRecord:
    """(Re)build the visual entities of a decomposed question from its decomposition
    (`entities.py`, no model call). 404 without a
    current decomposition, 409 while a job runs. The game document (`compose`) is
    outdated until the next full, entities or compose job."""
    return await pipeline.run_step("entities", doc)


@router.post("/entities/backfill", status_code=202)
async def backfill_entities(
    pipeline: PipelineServiceDep,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose entities and game document are current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "entities") that rebuilds the visual entities of
    decomposed questions and composes their game documents. No
    model is asked. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "entities",
        DEFAULT_MODEL,
        label="entities-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/compose/backfill", status_code=202)
async def backfill_compose(
    pipeline: PipelineServiceDep,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose game document is current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "compose") that composes the game documents of
    decomposed questions again from their stored records, the entity catalog and their
    entity links (run it after a push that changed the catalog or the links). No model
    is asked. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "compose",
        DEFAULT_MODEL,
        label="compose-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/briefing")
async def build_briefing(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
) -> DecompositionRecord:
    """(Re)build the briefing of a decomposed question: the semantic parts the player
    reads before answering, chosen in code from the decomposition (`briefing.py`, no
    model call). 404 without a current decomposition, 409 while a job runs. The game
    document (`compose`) is outdated until the next full, briefing or compose job."""
    return await pipeline.run_step("briefing", doc)


@router.post("/briefing/backfill", status_code=202)
async def backfill_briefing(
    pipeline: PipelineServiceDep,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose briefing and game document are current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "briefing") that rebuilds the briefing of decomposed
    questions and composes their game documents. No model is asked. Track it via
    `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "briefing",
        DEFAULT_MODEL,
        label="briefing-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/option-flows")
async def draw_option_flows(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the step diagram of each answer of a decomposed question (key-free and
    unjudged, `option_flows.py`; shown before answering on the answer cards). 404
    without a current decomposition, 409 while a job runs. The game document
    (`compose`) is outdated until the next full, option_flows or compose job."""
    return await pipeline.run_step("option_flows", doc, model_id, max_tokens)


@router.post("/option-flows/backfill", status_code=202)
async def backfill_option_flows(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose answer steps and game document are current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "option_flows") that draws the steps of each answer of
    decomposed questions and composes their game documents; no other step is asked
    again. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "option_flows",
        model_id,
        label="option-flows-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/case")
async def write_case(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> QuestionCase:
    """(Re)write the case of a question: its inputs and outputs, what the question links
    are found from (with the key, `case.py`; never shown before answering). 409 while a
    job runs."""
    return await pipeline.run_step("case", doc, model_id, max_tokens)


@router.post("/case/backfill", status_code=202)
async def backfill_case(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose case is current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "case") that describes questions by their inputs and
    outputs. Track it via `GET /examination/jobs/{job_id}`. For one section of the bank
    use `scripts/write_cases.py`.
    """
    return await pipeline.backfill(
        "case",
        model_id,
        label="case-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
    )


@router.post("/{question_id}/explainer")
async def write_explainer(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> QuestionExplainer:
    """(Re)write the explainer of a question: the question in simple words, from its case
    (with the key, `explainer.py`; never shown before answering). 404 without a current
    case, 409 while a job runs."""
    return await pipeline.run_step("explainer", doc, model_id, max_tokens)


@router.post("/explainer/backfill", status_code=202)
async def backfill_explainer(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose explainer is current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "explainer") that explains questions in simple words.
    Track it via `GET /examination/jobs/{job_id}`. For named questions use
    `scripts/write_explainers.py`.
    """
    return await pipeline.backfill(
        "explainer",
        model_id,
        label="explainer-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
    )


@router.post("/{question_id}/background")
async def write_background(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the background of a decomposed question: how the components it names
    work (key-free, `background.py`; shown in the briefing before answering). 404
    without a current decomposition, 409 while a job runs. The briefing and the game
    document are outdated until the next full, background or briefing job."""
    return await pipeline.run_step("background", doc, model_id, max_tokens)


@router.post("/background/backfill", status_code=202)
async def backfill_background(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions whose background, briefing and game document are current"),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "background") that writes the background of decomposed
    questions, rebuilds their briefings and composes their game documents; no other step
    is asked again. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "background",
        model_id,
        label="background-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/background-check")
async def check_background(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """Check the background of a decomposed question against its explanation and the
    model it names (`background_check.py`; sees the key, only drops facts, never shown).
    404 without a current decomposition or background, 409 while a job runs. The
    analogy, the briefing and the game document are outdated until the next background,
    background_check or full job when a fact was dropped."""
    return await pipeline.run_step("background_check", doc, model_id, max_tokens)


@router.post("/background-check/backfill", status_code=202)
async def backfill_background_check(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions whose check, analogy, briefing and game document are current"),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "background_check") that checks the stored background
    of decomposed questions, then writes their analogy and payoff again where the
    checked facts changed, rebuilds their briefings and composes their game documents.
    Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "background_check",
        model_id,
        label="background-check-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/analogy")
async def write_analogy(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the analogy of a decomposed question: an everyday picture of its
    problem (key-free, `analogy.py`; shown in the briefing before answering). Its payoff
    is cleared: write it with `POST /examination/{id}/analogy-payoff`. 404 without a
    current decomposition, 409 while a job runs. The briefing and the game document are
    outdated until the next full, analogy or briefing job."""
    return await pipeline.run_step("analogy", doc, model_id, max_tokens)


@router.post("/{question_id}/analogy-payoff")
async def write_analogy_payoff(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the line that finishes a question's analogy with the correct mechanism
    (`analogy_payoff.py`; part of the answer key). 404 without a current decomposition
    or before the analogy step ran, 409 while a job runs."""
    return await pipeline.run_step("analogy_payoff", doc, model_id, max_tokens)


@router.post("/analogy/backfill", status_code=202)
async def backfill_analogy(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions whose analogy, payoff, briefing and game document are current"),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "analogy") that writes the analogy of decomposed
    questions and its payoff, rebuilds their briefings and composes their game
    documents; no other step is asked again. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "analogy",
        model_id,
        label="analogy-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/resolve")
async def resolve_question(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the resolution of a question with a current flow (sees the key,
    `flow.py`), its consequences set in the question's place in the story. 404 without
    a flow, 409 while a job runs. The game document (`compose`) is outdated until the
    next full or compose job."""
    return await pipeline.run_step("resolve", doc, model_id, max_tokens)


@router.post("/{question_id}/playout")
async def play_out_question(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)write the play-out of the strategies of a resolved question (sees the key,
    `playout.py`). 404 without a resolution, 409 while a job runs. The game document
    (`compose`) is outdated until the next full, playout or compose job."""
    return await pipeline.run_step("playout", doc, model_id, max_tokens)


@router.post("/playout/backfill", status_code=202)
async def backfill_playouts(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose play-out and game document are current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "playout") that plays out the strategies of decomposed
    questions and composes their game documents; no upstream step is asked again. Track
    it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "playout",
        model_id,
        label="playout-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/highlights")
async def pick_highlights(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> DecompositionRecord:
    """(Re)pick the keywords of a resolved question (sees the key, `highlights.py`):
    phrases the game and the vault highlight after answering. 404 without a resolution,
    409 while a job runs. The game document (`compose`) is outdated until the next
    full, highlights or compose job."""
    return await pipeline.run_step("highlights", doc, model_id, max_tokens)


@router.post("/highlights/backfill", status_code=202)
async def backfill_highlights(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool, Query(description="Skip questions whose keywords and game document are current")
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "highlights") that picks the keywords of resolved
    questions and composes their game documents; no upstream step is asked again. Track
    it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "highlights",
        model_id,
        label="highlights-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/objectives")
async def tag_question_objectives(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> QuestionObjectives:
    """
    (Re)tag one question through the model with its learning objectives, level, difficulty
    and what each wrong answer reveals, replacing its `question_objectives` record.
    422 when the catalog has no objectives for the question's section. Answers 409
    while a job runs, like the entity route.
    """
    return await pipeline.run_step("objectives", doc, model_id, max_tokens)


@router.post("/objectives/backfill", status_code=202)
async def backfill_objectives(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions already tagged with the current catalog and prompt"),
    ] = True,
    section: Annotated[
        str | None, Query(max_length=200, description="Only questions of this section")
    ] = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job that tags questions with learning objectives (by default
    only those not tagged yet, or tagged before the objective catalog or the prompt
    last changed, so running it again after editing the catalog redoes everything);
    track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "objectives",
        model_id,
        label="objectives-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"section": section} if section else None,
        limit=limit,
    )


@router.post("/frame/backfill", status_code=202)
async def backfill_frame(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(description="Skip questions whose frame and game document are current"),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job (mode "frame") that frames decomposed questions, key-free: the
    beat shown before the question and, for a question without a usable story record,
    its stage (and chapter), on its `question_story` record; then composes their game
    documents. Track it via `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "frame",
        model_id,
        label="frame-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
        decomposed_only=True,
    )


@router.post("/{question_id}/frame")
async def write_question_frame(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
    restage: Annotated[
        bool,
        Query(description="Let the key-free frame re-place a model-written stage (never a seed's)"),
    ] = False,
) -> QuestionStory:
    """
    (Re)frame one question through the model, key-free: the beat shown before it and,
    without a usable story record (or with `restage`, for one a model wrote), its stage
    (and chapter), on its `question_story` record (`frame.py`). The leak gate reads the
    decomposition when there is one. Compose the question afterwards for the game to see
    a new stage. 422 for a scenario paragraph no chapter claims; 409 while a job runs.
    """
    return await pipeline.run_step("frame", doc, model_id, max_tokens, restage)


@router.post("/{question_id}/story")
async def write_question_story(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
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
    return await pipeline.run_step("story", doc, model_id, max_tokens)


@router.post("/{question_id}/beat")
async def write_question_beat(
    doc: ExaminationDocDep,
    pipeline: PipelineServiceDep,
    _exclusive: ExclusiveRunDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    max_tokens: MaxTokensQuery = None,
) -> QuestionStory:
    """
    (Re)write the beat of one question through the model, key-free: the line shown before it,
    stored on its `question_story` record (a seed's hand-written beat too). 404 without
    a current story record (the stage comes from it); 409 while a job runs.
    """
    return await pipeline.run_step("beat", doc, model_id, max_tokens)


@router.post("/story/backfill", status_code=202)
async def backfill_story(
    pipeline: PipelineServiceDep,
    model_id: ModelIdQuery = DEFAULT_MODEL,
    only_missing: Annotated[
        bool,
        Query(
            description="Skip questions with a seed record or one written with the "
            "current scenario catalog and prompt"
        ),
    ] = True,
    source: SourceQuery = None,
    limit: LimitQuery = None,
    include_manual: IncludeManualQuery = False,
) -> BackfillStarted:
    """
    Start a background job that writes the story of questions (by default only those
    without a current record, so questions covered by the seed file cost nothing and
    a new import is the usual reason to run it); track it via
    `GET /examination/jobs/{job_id}`.
    """
    return await pipeline.backfill(
        "story",
        model_id,
        label="story-backfill",
        only_missing=only_missing,
        include_manual=include_manual,
        query={"source": source} if source else None,
        limit=limit,
    )


@router.get("/jobs/{job_id}")
async def get_simplification_job(
    job_id: Annotated[str, Path(pattern=OBJECT_ID_PATTERN, description="The job's id")],
    pipeline: PipelineServiceDep,
) -> SimplificationJob:
    """A job's progress (404 `job_not_found`; 422 for an id that is not 24 hex digits)."""
    return await pipeline.get_job(job_id)
