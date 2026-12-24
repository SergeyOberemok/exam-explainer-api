"""The routes that run one step on a question, and those that start a backfill job: one
entry of a table each, since they differ only in the step, the text and whether a model is
asked. The ones with parameters of their own (objectives, frame) are in `router.py`."""

from inspect import cleandoc
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from claude_exam.api.content.schemas import DecompositionRecord
from claude_exam.api.llm.dependencies import MaxTokensQuery, ModelIdQuery
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.pipeline.dependencies import ExclusiveRunDep, PipelineServiceDep
from claude_exam.api.pipeline.schemas.case import QuestionCase
from claude_exam.api.pipeline.schemas.explainer import QuestionExplainer
from claude_exam.api.pipeline.schemas.jobs import BackfillStarted, JobMode, JobStage
from claude_exam.api.pipeline.schemas.records import QuestionObjectives
from claude_exam.api.questions.dependencies import ExaminationDocDep

SourceQuery = Annotated[
    str | None, Query(max_length=300, description="Only questions imported from this file")
]
LimitQuery = Annotated[int | None, Query(ge=1, description="Process at most this many questions")]
IncludeManualQuery = Annotated[
    bool,
    Query(description="Also questions held for manual processing (imported with manual=true)"),
]


class ModelChoice(NamedTuple):
    """The model a route's caller asks for; a step built in code ignores it."""

    model_id: ModelId = DEFAULT_MODEL
    max_tokens: int | None = None


async def step_model(
    model_id: ModelIdQuery = DEFAULT_MODEL, max_tokens: MaxTokensQuery = None
) -> ModelChoice:
    return ModelChoice(model_id, max_tokens)


async def job_model(model_id: ModelIdQuery = DEFAULT_MODEL) -> ModelChoice:
    return ModelChoice(model_id)


async def no_model() -> ModelChoice:
    return ModelChoice()


class StepRoute(NamedTuple):
    """`POST /examination/{question_id}/<path>`: runs `stage` on one question."""

    name: str
    path: str
    stage: JobStage
    returns: type[BaseModel]
    text: str
    asks_model: bool = True


class BackfillRoute(NamedTuple):
    """`POST /examination/<path>/backfill`: a job of `mode` over the stored questions."""

    name: str
    path: str
    mode: JobMode
    # What `only_missing` leaves out.
    only_missing: str
    text: str
    asks_model: bool = True
    # Only questions with a decomposition (the job's steps start from it).
    decomposed_only: bool = True


STEPS = (
    StepRoute(
        "decompose_question",
        "decompose",
        "decompose",
        DecompositionRecord,
        """
        (Re)write the decomposition of one question (key-free, `decompose.py`). Everything
        built on the old one is cleared (visual entities, background, briefing, flow,
        answer steps): run the pipeline backfill, or the steps' own
        routes, after it. 409 while a job runs.
        """,
    ),
    StepRoute(
        "draw_question_flow",
        "flow",
        "flow",
        DecompositionRecord,
        """
        (Re)write the pre-answer flow of a decomposed question (key-free, `flow.py`).
        404 without a current decomposition, 409 while a job
        runs.
        """,
    ),
    StepRoute(
        "build_entities",
        "entities",
        "entities",
        DecompositionRecord,
        """
        (Re)build the visual entities of a decomposed question from its decomposition
        (`entities.py`, no model call). 404 without a
        current decomposition, 409 while a job runs. The game document (`compose`) is
        outdated until the next full, entities or compose job.
        """,
        asks_model=False,
    ),
    StepRoute(
        "build_briefing",
        "briefing",
        "briefing",
        DecompositionRecord,
        """
        (Re)build the briefing of a decomposed question: the semantic parts the player
        reads before answering, chosen in code from the decomposition (`briefing.py`, no
        model call). 404 without a current decomposition, 409 while a job runs. The game
        document (`compose`) is outdated until the next full, briefing or compose job.
        """,
        asks_model=False,
    ),
    StepRoute(
        "draw_option_flows",
        "option-flows",
        "option_flows",
        DecompositionRecord,
        """
        (Re)write the step diagram of each answer of a decomposed question (key-free and
        unjudged, `option_flows.py`; shown before answering on the answer cards). 404
        without a current decomposition, 409 while a job runs. The game document
        (`compose`) is outdated until the next full, option_flows or compose job.
        """,
    ),
    StepRoute(
        "write_case",
        "case",
        "case",
        QuestionCase,
        """
        (Re)write the case of a question: its inputs and outputs, what the question links
        are found from (with the key, `case.py`; never shown before answering). 409 while a
        job runs.
        """,
    ),
    StepRoute(
        "write_explainer",
        "explainer",
        "explainer",
        QuestionExplainer,
        """
        (Re)write the explainer of a question: the question in simple words, from its case
        and background (with the key, `explainer.py`), and grade it (`grade.py`). 404
        without a current case, 502 when the grader finds it false or giving the answer
        away (the stored one then stays), 409 while a job runs.
        """,
    ),
    StepRoute(
        "grade_explainer",
        "grade",
        "grade",
        QuestionExplainer,
        """
        Grade the stored explainer of a question again, without rewriting it (with the key,
        `grade.py`). 404 without a current explainer that has all its texts, 409 while a
        job runs.
        """,
    ),
    StepRoute(
        "write_background",
        "background",
        "background",
        DecompositionRecord,
        """
        (Re)write the background of a decomposed question: how the components it names
        work (key-free, `background.py`; shown in the briefing before answering). 404
        without a current decomposition, 409 while a job runs. The briefing and the game
        document are outdated until the next full, background or briefing job.
        """,
    ),
    StepRoute(
        "check_background",
        "background-check",
        "background_check",
        DecompositionRecord,
        """
        Check the background of a decomposed question against its explanation and the
        model it names (`background_check.py`; sees the key, only drops facts, never shown).
        404 without a current decomposition or background, 409 while a job runs. The
        analogy, the briefing and the game document are outdated until the next background,
        background_check or full job when a fact was dropped.
        """,
    ),
    StepRoute(
        "write_analogy",
        "analogy",
        "analogy",
        DecompositionRecord,
        """
        (Re)write the analogy of a decomposed question: an everyday picture of its
        problem (key-free, `analogy.py`; shown in the briefing before answering). Its payoff
        is cleared: write it with `POST /examination/{id}/analogy-payoff`. 404 without a
        current decomposition, 409 while a job runs. The briefing and the game document are
        outdated until the next full, analogy or briefing job.
        """,
    ),
    StepRoute(
        "write_analogy_payoff",
        "analogy-payoff",
        "analogy_payoff",
        DecompositionRecord,
        """
        (Re)write the line that finishes a question's analogy with the correct mechanism
        (`analogy_payoff.py`; part of the answer key). 404 without a current decomposition
        or before the analogy step ran, 409 while a job runs.
        """,
    ),
    StepRoute(
        "tag_question_objectives",
        "objectives",
        "objectives",
        QuestionObjectives,
        """
        (Re)tag one question through the model with its learning objectives, level, difficulty
        and what each wrong answer reveals, replacing its `question_objectives` record.
        422 when the catalog has no objectives for the question's section. Answers 409
        while a job runs, like the entity route.
        """,
    ),
)

BACKFILLS = (
    BackfillRoute(
        "backfill_pipeline",
        "pipeline",
        "full",
        "Only questions that lack a step or have one written with an older prompt or catalog, and only those steps",
        """
        Start a background job that runs the whole pipeline (job mode "full") for stored
        questions. By default it does only what is missing or outdated, step by step, so
        it is how an interrupted import is resumed and how a changed prompt or catalog is
        applied; `only_missing=false` redoes everything. Track it via
        `GET /examination/jobs/{job_id}`.
        """,
        decomposed_only=False,
    ),
    BackfillRoute(
        "backfill_entities",
        "entities",
        "entities",
        "Skip questions whose entities and game document are current",
        """
        Start a background job (mode "entities") that rebuilds the visual entities of
        decomposed questions and composes their game documents. No
        model is asked. Track it via `GET /examination/jobs/{job_id}`.
        """,
        asks_model=False,
    ),
    BackfillRoute(
        "backfill_compose",
        "compose",
        "compose",
        "Skip questions whose game document is current",
        """
        Start a background job (mode "compose") that composes the game documents of
        decomposed questions again from their stored records, the entity catalog and their
        entity links (run it after a push that changed the catalog or the links). No model
        is asked. Track it via `GET /examination/jobs/{job_id}`.
        """,
        asks_model=False,
    ),
    BackfillRoute(
        "backfill_briefing",
        "briefing",
        "briefing",
        "Skip questions whose briefing and game document are current",
        """
        Start a background job (mode "briefing") that rebuilds the briefing of decomposed
        questions and composes their game documents. No model is asked. Track it via
        `GET /examination/jobs/{job_id}`.
        """,
        asks_model=False,
    ),
    BackfillRoute(
        "backfill_option_flows",
        "option-flows",
        "option_flows",
        "Skip questions whose answer steps and game document are current",
        """
        Start a background job (mode "option_flows") that draws the steps of each answer of
        decomposed questions and composes their game documents; no other step is asked
        again. Track it via `GET /examination/jobs/{job_id}`.
        """,
    ),
    BackfillRoute(
        "backfill_case",
        "case",
        "case",
        "Skip questions whose case is current",
        """
        Start a background job (mode "case") that describes questions by their inputs and
        outputs. Track it via `GET /examination/jobs/{job_id}`. For one section of the bank
        use `scripts/write_cases.py`.
        """,
        decomposed_only=False,
    ),
    BackfillRoute(
        "backfill_explainer",
        "explainer",
        "explainer",
        "Skip questions whose explainer is current",
        """
        Start a background job (mode "explainer") that explains questions in simple words.
        Track it via `GET /examination/jobs/{job_id}`. For named questions use
        `scripts/write_explainers.py`.
        """,
        decomposed_only=False,
    ),
    BackfillRoute(
        "backfill_background",
        "background",
        "background",
        "Skip questions whose background, briefing and game document are current",
        """
        Start a background job (mode "background") that writes the background of decomposed
        questions, rebuilds their briefings and composes their game documents; no other step
        is asked again. Track it via `GET /examination/jobs/{job_id}`.
        """,
    ),
    BackfillRoute(
        "backfill_background_check",
        "background-check",
        "background_check",
        "Skip questions whose check, analogy, briefing and game document are current",
        """
        Start a background job (mode "background_check") that checks the stored background
        of decomposed questions, then writes their analogy and payoff again where the
        checked facts changed, rebuilds their briefings and composes their game documents.
        Track it via `GET /examination/jobs/{job_id}`.
        """,
    ),
    BackfillRoute(
        "backfill_analogy",
        "analogy",
        "analogy",
        "Skip questions whose analogy, payoff, briefing and game document are current",
        """
        Start a background job (mode "analogy") that writes the analogy of decomposed
        questions and its payoff, rebuilds their briefings and composes their game
        documents; no other step is asked again. Track it via `GET /examination/jobs/{job_id}`.
        """,
    ),
    BackfillRoute(
        "backfill_frame",
        "frame",
        "frame",
        "Skip questions whose frame and game document are current",
        """
        Start a background job (mode "frame") that frames decomposed questions, key-free: the
        beat shown before the question and, for a question without a usable story record,
        its stage (and chapter), on its `question_story` record; then composes their game
        documents. Track it via `GET /examination/jobs/{job_id}`.
        """,
    ),
)


def add_step_route(router: APIRouter, route: StepRoute) -> None:
    async def run_step(
        doc: ExaminationDocDep,
        pipeline: PipelineServiceDep,
        _exclusive: ExclusiveRunDep,
        model: Annotated[ModelChoice, Depends(step_model if route.asks_model else no_model)],
    ):
        return await pipeline.run_step(route.stage, doc, model.model_id, model.max_tokens)

    router.add_api_route(
        f"/{{question_id}}/{route.path}",
        run_step,
        methods=["POST"],
        name=route.name,
        description=cleandoc(route.text),
        response_model=route.returns,
    )


def add_backfill_route(router: APIRouter, route: BackfillRoute) -> None:
    async def start_backfill(
        pipeline: PipelineServiceDep,
        model: Annotated[ModelChoice, Depends(job_model if route.asks_model else no_model)],
        only_missing: Annotated[bool, Query(description=route.only_missing)] = True,
        source: SourceQuery = None,
        limit: LimitQuery = None,
        include_manual: IncludeManualQuery = False,
    ) -> BackfillStarted:
        return await pipeline.backfill(
            route.mode,
            model.model_id,
            label=f"{route.path}-backfill",
            only_missing=only_missing,
            include_manual=include_manual,
            query={"source": source} if source else None,
            limit=limit,
            decomposed_only=route.decomposed_only,
        )

    router.add_api_route(
        f"/{route.path}/backfill",
        start_backfill,
        methods=["POST"],
        status_code=202,
        name=route.name,
        description=cleandoc(route.text),
    )


def add_routes(router: APIRouter) -> None:
    for step in STEPS:
        add_step_route(router, step)
    for backfill in BACKFILLS:
        add_backfill_route(router, backfill)
