"""Every pipeline step in one table (`STEPS`): the step it needs, where its result and
input key are stored, the key it would have today, and how it runs. The job runner
(`batch`: `run_step`, `_NEEDS`) and the input keys (`keys`: `KEY_FIELD`, `is_current`)
read it, so a new step is one `Step` here (plus its name in `schemas.jobs.JobStage`,
its place in `stages.STAGES` and, with a dry form, `preview`).

Not here, on purpose: `hold.OPTIONAL_STAGES` (`hold` sits below the step modules, which
it would then import) and the `JobStage` / `JobMode` literals (`schemas.jobs` imports no
pipeline code). `tests/test_steps.py` checks they agree with this table.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

from pydantic import ValidationError

from claude_exam.api.game.domain import difficulty_of, story_of
from claude_exam.api.kinds import has_domain_chapters
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline import (
    analogy,
    analogy_payoff,
    background,
    background_check,
    beat,
    briefing,
    case,
    compose,
    decompose,
    entities,
    explainer,
    flow,
    frame,
    highlights,
    objectives,
    option_flows,
    playout,
    resolve,
    story,
)
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.scenario_catalog import domain_chapter
from claude_exam.api.schemas.decomposition import DecisionFlow, QuestionDecomposition
from claude_exam.api.schemas.explainer import QuestionExplainer
from claude_exam.api.schemas.jobs import JobStage


class StepCall(NamedTuple):
    """What a step runs with: a job's or a single-step route's."""

    llm: InterrogationService
    stores: Stores
    doc: dict
    model_id: ModelId
    max_tokens: int | None = None
    # The frame re-places a model-written stage (`frame.placement`); other steps ignore it.
    restage: bool = False

    @property
    def question_id(self) -> str:
        return str(self.doc["_id"])


@dataclass(frozen=True)
class Step:
    name: JobStage
    # Where the result and its input key are stored: a `Records` field and the path of
    # the key in it.
    record: str
    key_path: str
    # The stored result, truthy once the step ran.
    result: Callable[[Records], Any]
    # The input key the step would have if it ran today (None when it can't run: an
    # input it needs is missing, or its builder refuses the question).
    expected: Callable[[dict, Records], str | None]
    # Runs the step for one question and returns what it stored. The inputs it takes
    # from the other records are read here, so a job and a single-step route run the
    # same code.
    run: Callable[[StepCall], Awaitable[Any]]
    # The step of the same job whose result it is built on: when that one fails (or
    # could not run), this one is not tried (`batch._process`). None: it runs whatever
    # happened before it.
    needs: JobStage | None = None
    # Its key is compared only while `needs` is current: a resolution continues the
    # flow it was written for, a play-out the resolution.
    chained: bool = False


def _decomposition(records: Records) -> dict:
    return records.decomposition or {}


def on_decomposition(
    key: Callable[[dict, Records, QuestionDecomposition], str | None],
) -> Callable[[dict, Records], str | None]:
    """An expected key that needs the question's current decomposition (None without)."""

    def expected(doc: dict, records: Records) -> str | None:
        found = decompose.read_decomposition(records.decomposition, doc)
        return None if found is None else key(doc, records, found)

    return expected


def _flow(records: Records) -> DecisionFlow | None:
    stored = _decomposition(records).get("flow")
    try:
        return DecisionFlow.model_validate(stored) if stored else None
    except ValidationError:
        return None


def _resolve_key(doc: dict, records: Records, found: QuestionDecomposition) -> str | None:
    drawn = _flow(records)
    if drawn is None:
        return None
    return resolve.resolve_input_key(doc, found, drawn, story_of(doc, records.story))


def _playout_key(doc: dict, records: Records, found: QuestionDecomposition) -> str | None:
    resolution = playout.read_resolution(records.decomposition)
    if resolution is None:
        return None
    return playout.playout_input_key(doc, found, resolution, story_of(doc, records.story))


def _background_check_key(doc: dict, records: Records, found: QuestionDecomposition) -> str | None:
    if not _decomposition(records).get("background_ica"):
        return None
    written = briefing.read_background(records.decomposition, checked=False)
    return None if written is None else background_check.input_key(doc, written)


async def _place(call: StepCall) -> dict:
    """Where the question stands in the story today (chapter, stage, beat)."""
    return story_of(call.doc, await call.stores.story.get(call.question_id))


def _story_chapter(doc: dict, records: Records) -> str:
    """The chapter placed by domain the story step gives a question of such a kind
    (developer questions), from its hubs and the capability map; "" for another kind."""
    if not has_domain_chapters(doc):
        return ""
    return domain_chapter(records.problems, records.capability_map)


async def _run_story(call: StepCall):
    records = await call.stores.records.load(call.question_id)
    return await story.story_and_store(
        call.llm,
        call.stores.story,
        call.doc,
        call.model_id,
        call.max_tokens,
        difficulty=difficulty_of(records.objectives),
        chapter=_story_chapter(call.doc, records),
    )


async def _run_beat(call: StepCall):
    # The decomposition, for the beat's leak check (None without one).
    found = decompose.read_decomposition(
        await call.stores.decomposition.get(call.question_id), call.doc
    )
    return await beat.beat_and_store(
        call.llm, call.stores.story, call.doc, call.model_id, call.max_tokens, found
    )


async def _run_resolve(call: StepCall):
    return await resolve.resolve_and_store(
        call.llm,
        call.stores.decomposition,
        call.doc,
        call.model_id,
        call.max_tokens,
        place=await _place(call),
    )


async def _run_playout(call: StepCall):
    return await playout.playout_and_store(
        call.llm,
        call.stores.decomposition,
        call.doc,
        call.model_id,
        call.max_tokens,
        place=await _place(call),
    )


def _frame_key(doc: dict, records: Records) -> str | None:
    return frame.input_key(
        doc,
        decompose.read_decomposition(records.decomposition, doc),
        _story_chapter(doc, records),
        records.capability_map,
    )


async def frame_inputs(stores: Stores, doc: dict) -> dict:
    """What the frame reads besides the question (`frame.frame_item` / `frame_and_store`
    keywords): its decomposition, chapter placed by domain, difficulty and the map."""
    records = await stores.records.load(str(doc["_id"]))
    return {
        "decomposition": decompose.read_decomposition(records.decomposition, doc),
        "chapter": _story_chapter(doc, records),
        "difficulty": difficulty_of(records.objectives),
        "capability_map": records.capability_map,
    }


async def _run_frame(call: StepCall):
    return await frame.frame_and_store(
        call.llm,
        call.stores.story,
        call.doc,
        call.model_id,
        call.max_tokens,
        **await frame_inputs(call.stores, call.doc),
        restage=call.restage,
    )


def _highlights_key(doc: dict, records: Records, found: QuestionDecomposition) -> str | None:
    return highlights.input_key(
        doc,
        records.decomposition,
        records.objectives,
        highlights.contrast_of(records.problems, records.title),
    )


async def _run_highlights(call: StepCall):
    records = await call.stores.records.load(call.question_id)
    return await highlights.highlights_and_store(
        call.llm,
        call.stores.decomposition,
        call.doc,
        call.model_id,
        call.max_tokens,
        objectives=records.objectives,
        contrast=highlights.contrast_of(records.problems, records.title),
    )


async def _run_explainer(call: StepCall) -> QuestionExplainer:
    return await explainer.explainer_and_store(
        call.llm,
        call.stores.explainer,
        call.doc,
        await call.stores.objectives.get(call.question_id),
        await call.stores.case.get(call.question_id),
        call.model_id,
        call.max_tokens,
    )


async def _run_compose(call: StepCall):
    records = await call.stores.records.load(call.question_id)
    return await compose.compose_and_store(
        call.stores.game_question,
        call.doc,
        records.objectives,
        records.story,
        records.decomposition,
        records.entity_catalog,
        records.entity_links,
        records.case,
        records.explainer,
    )


def _model_step(module_and_store: Callable) -> Callable[[StepCall], Awaitable[Any]]:
    """A model step that writes on the decomposition record from the decomposition."""
    return lambda call: module_and_store(
        call.llm, call.stores.decomposition, call.doc, call.model_id, call.max_tokens
    )


def _code_step(module_and_store: Callable) -> Callable[[StepCall], Awaitable[Any]]:
    """A step built in code from the decomposition record (no model call)."""
    return lambda call: module_and_store(call.stores.decomposition, call.doc)


_STEPS = (
    Step(
        "objectives",
        "objectives",
        "input_key",
        result=lambda r: r.objectives,
        expected=lambda doc, r: objectives.input_key(doc),
        run=lambda call: objectives.tag_and_store(
            call.llm, call.stores.objectives, call.doc, call.model_id, call.max_tokens
        ),
    ),
    Step(
        "story",
        "story",
        "input_key",
        result=lambda r: r.story,
        expected=lambda doc, r: story.input_key(doc, _story_chapter(doc, r)),
        run=_run_story,
    ),
    Step(
        "beat",
        "story",
        "beat_input_key",
        result=lambda r: (r.story or {}).get("beat"),
        expected=lambda doc, r: beat.input_key(
            doc, r.story, decompose.read_decomposition(r.decomposition, doc)
        ),
        run=_run_beat,
        needs="story",
    ),
    Step(
        # The beat and the place in the story (key-free), on the story record; it
        # replaces the story and beat steps (switched off since 2026-12-20).
        "frame",
        "story",
        "frame_input_key",
        result=lambda r: (r.story or {}).get("frame_input_key"),
        expected=_frame_key,
        run=_run_frame,
        needs="decompose",
    ),
    Step(
        "decompose",
        "decomposition",
        "input_key",
        result=lambda r: r.decomposition,
        expected=lambda doc, r: decompose.input_key(doc),
        run=lambda call: decompose.decompose_and_store(
            call.llm, call.stores.decomposition, call.doc, call.model_id, call.max_tokens
        ),
    ),
    Step(
        "entities",
        "decomposition",
        "entities_input_key",
        # Built entities always carry their lists; `decompose.NO_ENTITIES` is {}.
        result=lambda r: _decomposition(r).get("entities"),
        expected=on_decomposition(lambda doc, r, found: entities.input_key(doc, found)),
        run=_code_step(entities.entities_and_store),
        needs="decompose",
    ),
    Step(
        "background",
        "decomposition",
        "background_input_key",
        # A background with no facts is a result too: the step ran.
        result=lambda r: _decomposition(r).get("background_ica"),
        expected=on_decomposition(lambda doc, r, found: background.input_key(doc, found)),
        run=_model_step(background.background_and_store),
        needs="decompose",
    ),
    Step(
        "background_check",
        "decomposition",
        "background_check_input_key",
        # Stored with every fact's verdict, also without a call (no facts to ask about).
        result=lambda r: _decomposition(r).get("background_check"),
        expected=on_decomposition(_background_check_key),
        run=_model_step(background_check.check_and_store),
        needs="background",
    ),
    Step(
        "analogy",
        "decomposition",
        "analogy_input_key",
        # An empty setup is a result too: the step ran.
        result=lambda r: _decomposition(r).get("analogy_ica"),
        expected=on_decomposition(
            lambda doc, r, found: analogy.input_key(
                doc, found, briefing.read_background(r.decomposition)
            )
        ),
        run=_model_step(analogy.analogy_and_store),
        needs="decompose",
    ),
    Step(
        "analogy_payoff",
        "decomposition",
        "analogy_payoff_input_key",
        # Stored as {"text": ""} without a setup (no call), so a dict marks it run.
        result=lambda r: _decomposition(r).get("analogy_payoff"),
        expected=on_decomposition(
            lambda doc, r, found: analogy_payoff.input_key(
                doc, found, briefing.read_analogy(r.decomposition)
            )
        ),
        run=_model_step(analogy_payoff.payoff_and_store),
        needs="analogy",
        chained=True,
    ),
    Step(
        "briefing",
        "decomposition",
        "briefing_input_key",
        result=lambda r: _decomposition(r).get("parts"),
        expected=on_decomposition(
            lambda doc, r, found: briefing.input_key(
                doc,
                found,
                briefing.read_background(r.decomposition),
                briefing.read_analogy(r.decomposition),
            )
        ),
        run=_code_step(briefing.briefing_and_store),
        needs="decompose",
    ),
    Step(
        "flow",
        "decomposition",
        "flow_input_key",
        result=lambda r: _decomposition(r).get("flow"),
        expected=on_decomposition(lambda doc, r, found: flow.flow_input_key(doc, found)),
        run=_model_step(flow.flow_and_store),
        needs="decompose",
    ),
    Step(
        "option_flows",
        "decomposition",
        "option_flows_input_key",
        result=lambda r: _decomposition(r).get("option_flows"),
        expected=on_decomposition(lambda doc, r, found: option_flows.input_key(doc, found)),
        run=_model_step(option_flows.option_flows_and_store),
        needs="decompose",
    ),
    Step(
        "resolve",
        "decomposition",
        "resolution_input_key",
        result=lambda r: _decomposition(r).get("resolution"),
        expected=on_decomposition(_resolve_key),
        run=_run_resolve,
        needs="flow",
        chained=True,
    ),
    Step(
        "playout",
        "decomposition",
        "playout_input_key",
        result=lambda r: _decomposition(r).get("playout"),
        expected=on_decomposition(_playout_key),
        run=_run_playout,
        needs="resolve",
        chained=True,
    ),
    Step(
        "highlights",
        "decomposition",
        "highlights_input_key",
        result=lambda r: _decomposition(r).get("highlights"),
        expected=on_decomposition(_highlights_key),
        run=_run_highlights,
        needs="resolve",
        chained=True,
    ),
    Step(
        # The question's inputs and outputs (with the key), what the question links are
        # found from. It reads only the question, so it needs no other step.
        "case",
        "case",
        "input_key",
        result=lambda r: r.case,
        expected=lambda doc, r: case.input_key(doc),
        run=lambda call: case.case_and_store(
            call.llm, call.stores.case, call.doc, call.model_id, call.max_tokens
        ),
    ),
    Step(
        # The question in simple words (with the key), from its case and misconceptions.
        # No `needs`: neither step is part of the "full" job, and it refuses to run
        # without a current case itself.
        "explainer",
        "explainer",
        "input_key",
        result=lambda r: r.explainer,
        expected=lambda doc, r: explainer.input_key(doc, r.objectives, r.case),
        run=_run_explainer,
    ),
    Step(
        "compose",
        "game_question",
        "input_key",
        result=lambda r: r.game_question,
        expected=lambda doc, r: compose.input_key(
            doc, r.objectives, r.story, r.decomposition, r.entity_catalog, r.entity_links, r.case, r.explainer
        ),
        run=_run_compose,
    ),
)

STEPS: dict[JobStage, Step] = {step.name: step for step in _STEPS}


def step(stage: str) -> Step:
    """The step named `stage`; ValueError for an unknown one."""
    try:
        return STEPS[stage]
    except KeyError:
        raise ValueError(f"unknown stage {stage!r}") from None
