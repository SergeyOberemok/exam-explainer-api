"""A dry run of the ingest pipeline on ONE question: the steps' compute functions are
chained in memory, each step's result feeding the next, and NOTHING is written.

Used by `scripts/run_pipeline.py --dry-run` and the prompt evaluation page
(`routers/evaluate.py`). A step that is not run uses what is stored (`stages=("flow",)`
draws the flow of the stored decomposition). The objectives and story steps have no dry
form: their stored records are used (the beat is written on the stored story's stage).
A dry decomposition clears what is built on it, as storing it would: the `entities` step
builds the entities and the `briefing` step the briefing (no model call either), with the
background and analogy a dry `background` / `analogy` step wrote (else the stored ones).
A dry `analogy_payoff` finishes this run's (or the stored) analogy. The entities are shown
with the icons the game draws for them (`Result.drawn_entities`: the entity catalog and
the question's links, `entity_catalog.py`), and a dry compose draws with the same.
"""

import time
from collections.abc import AsyncIterator, Sequence
from typing import NamedTuple

from claude_exam.api import entity_catalog
from claude_exam.api.errors import ApiError
from claude_exam.api.game.domain import answers_of, correct_indices, difficulty_of, story_of
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.analogy import analogy_item
from claude_exam.api.pipeline.analogy_payoff import payoff_item, read_payoff
from claude_exam.api.pipeline.background import background_item, background_warnings
from claude_exam.api.pipeline.background_check import check_item, check_warnings
from claude_exam.api.pipeline.beat import beat_item
from claude_exam.api.pipeline.briefing import (
    briefing_warnings,
    parts_from,
    read_analogy,
    read_background,
)
from claude_exam.api.pipeline.compose import compose as compose_document
from claude_exam.api.pipeline.decompose import (
    decompose_item,
    has_flow,
    has_resolution,
    read_decomposition,
)
from claude_exam.api.pipeline.entities import derive_entities, stored_entities, with_picks
from claude_exam.api.pipeline.errors import NeedsStep, NotProcessable
from claude_exam.api.pipeline.flow import flow_item, leak_warning, mermaid
from claude_exam.api.pipeline.frame import frame_item, placement
from claude_exam.api.pipeline.option_flows import (
    as_flow,
    option_flows_item,
    option_flows_warnings,
)
from claude_exam.api.pipeline.highlights import (
    highlights_item,
    highlights_warnings,
    read_highlights,
    texts_of,
)
from claude_exam.api.pipeline.playout import playout_item, playout_warnings
from claude_exam.api.pipeline.question_view import key_free
from claude_exam.api.pipeline.resolve import resolve_item
from claude_exam.api.questions.normalization import clean_plain, clean_question
from claude_exam.api.scenario_catalog import (
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
)
from claude_exam.api.schemas.decomposition import (
    Analogy,
    AnalogyPayoff,
    Background,
    DecisionFlow,
    OptionFlows,
    Playout,
    PromptEntities,
    QuestionIcons,
    Resolution,
    SemanticPart,
)
from claude_exam.api.text import squash


class Result:
    """The pieces the steps make, whichever way they were made."""

    def __init__(self) -> None:
        self.decomposition = None
        self.parts: list[SemanticPart] = []
        # How the components the question names work (`background.py`).
        self.background: Background | None = None
        # An everyday picture of the problem (`analogy.py`; None: none, or not run) and
        # the line that finishes it (`analogy_payoff.py`; "" without one).
        self.analogy: Analogy | None = None
        self.analogy_payoff: str = ""
        self.entities: PromptEntities | None = None
        # The icons the old icon step stored by id (only read now; None after a dry
        # decomposition, whose ids they no longer name).
        self.icons: QuestionIcons | None = None
        # The vault's entity catalog and the question's links (`entity_catalog.py`).
        self.entity_catalog: dict | None = None
        self.entity_links: list | None = None
        # The stored case and explainer, which the key's explainer is put together from.
        self.case: dict | None = None
        self.explainer: dict | None = None
        self.flow: DecisionFlow | None = None
        self.resolution: Resolution | None = None
        self.playout: Playout | None = None
        # The keywords (`highlights.py`) and what the vault's problem hubs say sets the
        # question apart, which the step reads (`highlights.contrast_of`).
        self.highlights: list[str] = []
        self.contrast: list[str] = []
        # The steps of each answer (`option_flows.py`).
        self.option_flows: OptionFlows | None = None
        # The beat written by a dry run (None: the stored story's beat is used).
        self.beat: str | None = None
        # The game document (`compose.py`): composed by a dry run from the pieces above,
        # or the stored one; `game_missing` is what kept a dry run from composing it.
        self.game: dict | None = None
        self.game_missing: list[str] = []
        self.steps: list[dict] = []

    def drawn_entities(self, doc: dict | None = None) -> PromptEntities | None:
        """The entities with the icons the game draws for them laid over them (with the
        question `doc`, also the question's and the answers' icons)."""
        if self.entities is None:
            return None
        picks = self.icons or QuestionIcons()
        if self.decomposition is not None and doc is not None:
            drawing = entity_catalog.draw(
                self.decomposition,
                doc,
                len(answers_of(doc)),
                self.entity_catalog,
                self.entity_links,
                {"icons": self.icons.model_dump() if self.icons else None},
            )
            picks = QuestionIcons(question=drawing.question, answers=drawing.answers, entities=drawing.cast)
        return with_picks(self.entities, picks)

    def decomposition_record(self, doc: dict) -> dict | None:
        """The pieces above as a `question_decomposition` record, as `compose` reads one."""
        if self.decomposition is None:
            return None
        entities = self.entities or PromptEntities()
        drawn = self.icons is not None
        return {
            "question_id": str(doc["_id"]),
            "text_hash": text_hash(doc),
            "semantic": self.decomposition.model_dump(),
            "parts": [p.model_dump() for p in self.parts],
            "background": self.background.model_dump() if self.background is not None else None,
            "analogy": self.analogy.model_dump() if self.analogy is not None else None,
            "analogy_payoff": AnalogyPayoff(text=self.analogy_payoff).model_dump(),
            "entities": entities.model_dump(),
            "icons": self.icons.model_dump() if drawn else None,
            "icons_ica": {"dry": True} if drawn else None,
            "flow": self.flow.model_dump() if self.flow is not None else None,
            "resolution": self.resolution.model_dump() if self.resolution is not None else None,
            "playout": self.playout.model_dump() if self.playout is not None else None,
            "highlights": {"phrases": self.highlights} if self.highlights else None,
            "option_flows": (self.option_flows.model_dump() if self.option_flows is not None else None),
        }

    @classmethod
    def from_records(
        cls,
        doc: dict,
        decomposition: dict | None,
        game: dict | None = None,
        entity_catalog: dict | None = None,
        entity_links: list | None = None,
        contrast: list[str] | None = None,
        case: dict | None = None,
        explainer: dict | None = None,
    ) -> "Result":
        result = cls()
        result.case, result.explainer = case, explainer
        result.entity_catalog = entity_catalog
        result.entity_links = entity_links
        result.contrast = list(contrast or [])
        if game:
            result.game = {k: game.get(k) for k in ("public", "key")}
        result.decomposition = read_decomposition(decomposition, doc)
        if result.decomposition is not None:
            try:
                result.parts = [SemanticPart.model_validate(p) for p in decomposition.get("parts") or []]
            except ValueError:
                result.parts = []
            result.entities = stored_entities(decomposition)
            result.background = read_background(decomposition)
            result.analogy = read_analogy(decomposition)
            result.analogy_payoff = read_payoff(decomposition)
            try:
                result.icons = (
                    QuestionIcons.model_validate(decomposition["icons"])
                    if decomposition.get("icons")
                    else None
                )
            except ValueError:
                result.icons = None
            if has_flow(decomposition):
                result.flow = DecisionFlow.model_validate(decomposition["flow"])
            if has_resolution(decomposition):
                result.resolution = Resolution.model_validate(decomposition["resolution"])
            if decomposition.get("playout"):
                try:
                    result.playout = Playout.model_validate(decomposition["playout"])
                except ValueError:
                    result.playout = None
            result.highlights = read_highlights(decomposition)
            if decomposition.get("option_flows"):
                try:
                    result.option_flows = OptionFlows.model_validate(decomposition["option_flows"])
                except ValueError:
                    result.option_flows = None
        return result

    def as_json(self, doc: dict | None = None) -> dict:
        """Everything as plain JSON; with the question `doc`, also the flows as Mermaid."""
        dump = lambda m: m.model_dump(mode="json") if m is not None else None  # noqa: E731
        out = {
            "steps": self.steps,
            "decomposition": dump(self.decomposition),
            "parts": [p.model_dump(mode="json") for p in self.parts],
            "background": dump(self.background),
            "analogy": dump(self.analogy),
            "analogy_payoff": self.analogy_payoff,
            "entities": dump(self.drawn_entities(doc)),
            "icons": dump(self.icons),
            "flow": dump(self.flow),
            "resolution": dump(self.resolution),
            "playout": dump(self.playout),
            "highlights": self.highlights,
            "contrast": self.contrast,
            "option_flows": dump(self.option_flows),
            "beat": self.beat,
            "game": _plain(self.game),
            "game_missing": self.game_missing,
        }
        if doc is not None:
            answers = [clean_plain(a) for a in answers_of(doc)]
            out["mermaid"] = {
                "flow": mermaid(self.flow, answers) if self.flow is not None else "",
                "resolution": mermaid(self.resolution.flow) if self.resolution is not None else "",
                "options": [
                    mermaid(as_flow(o))
                    for o in (self.option_flows.options if self.option_flows is not None else [])
                ],
            }
        return out


def need(value, what: str) -> None:
    if value is None:
        raise NeedsStep(f"needs {what}: run that step first (or store one)")


class DryCall(NamedTuple):
    """What one dry step runs with; `result` and `story` are changed in place."""

    llm: InterrogationService
    doc: dict
    result: Result
    # Where the question stands in the story (`story_of`), with the beat this run wrote.
    story: dict
    story_record: dict | None
    objectives_record: dict | None
    model: str
    warnings: list[str]

    @property
    def q(self):
        return key_free(self.doc)


async def _decompose(c: DryCall):
    r = c.result
    r.decomposition, meta = await decompose_item(c.llm, c.doc, c.model)
    r.parts = []
    r.background = None
    r.analogy = None
    r.analogy_payoff = ""
    r.entities = PromptEntities()
    r.icons = None
    r.flow = r.resolution = r.playout = None
    r.highlights = []
    r.option_flows = None
    return meta


async def _entities(c: DryCall):
    need(c.result.decomposition, "a decomposition")
    c.result.entities = derive_entities(c.result.decomposition, c.q)
    return None


async def _background(c: DryCall):
    need(c.result.decomposition, "a decomposition")
    c.result.background, meta = await background_item(c.llm, c.doc, c.result.decomposition, c.model)
    c.warnings.extend(background_warnings(c.doc, c.result.background, correct_indices(c.doc)))
    return meta


async def _background_check(c: DryCall):
    # This run's background (else the stored one, already checked) loses the facts the
    # check drops; the dropped ones are listed as warnings.
    r = c.result
    need(r.decomposition, "a decomposition")
    if r.background is None:
        return None
    check, meta = await check_item(c.llm, c.doc, r.background, c.model)
    c.warnings.extend(check_warnings(check))
    r.background = type(r.background)(facts=[f for f, v in zip(r.background.facts, check.verdicts) if v.keep])
    return meta


async def _analogy(c: DryCall):
    r = c.result
    need(r.decomposition, "a decomposition")
    analogy, meta = await analogy_item(c.llm, c.doc, r.decomposition, c.model, background=r.background)
    r.analogy = analogy if analogy.setup else None
    r.analogy_payoff = ""
    return meta


async def _analogy_payoff(c: DryCall):
    r = c.result
    need(r.decomposition, "a decomposition")
    payoff, meta = await payoff_item(c.llm, c.doc, r.decomposition, r.analogy, c.model)
    r.analogy_payoff = payoff.text
    return meta


async def _briefing(c: DryCall):
    need(c.result.decomposition, "a decomposition")
    c.result.parts = parts_from(c.result.decomposition, c.q, c.result.background, c.result.analogy)
    c.warnings.extend(briefing_warnings(c.result.decomposition, c.q))
    return None


async def _beat(c: DryCall):
    c.result.beat, meta = await beat_item(
        c.llm, c.doc, c.story, c.model, decomposition=c.result.decomposition
    )
    c.story["beat"] = c.result.beat
    return meta


async def _frame(c: DryCall):
    # The beat and, without a stored story record, the place this run gives the question
    # (`frame.placement`; a chapter placed by domain is left out: the dry run does not
    # read the hubs), which a dry compose then uses.
    framed, meta = await frame_item(c.llm, c.doc, c.model, decomposition=c.result.decomposition)
    c.result.beat = framed["beat"]
    c.story["beat"] = framed["beat"]
    if c.story_record is None:
        c.story["stage"] = framed["stage"]
        c.story["framed_record"] = {
            **placement(c.doc, None, framed, difficulty=difficulty_of(c.objectives_record)),
            "beat": framed["beat"],
        }
    return meta


async def _flow(c: DryCall):
    r = c.result
    need(r.decomposition, "a decomposition")
    r.flow, meta = await flow_item(c.llm, c.doc, r.decomposition, c.model)
    r.resolution = r.playout = None
    r.highlights = []
    warning = leak_warning(c.doc, r.flow)
    if warning:
        c.warnings.append(warning)
    return meta


async def _option_flows(c: DryCall):
    need(c.result.decomposition, "a decomposition")
    c.result.option_flows, meta = await option_flows_item(c.llm, c.doc, c.result.decomposition, c.model)
    c.warnings.extend(option_flows_warnings(c.result.option_flows, correct_indices(c.doc)))
    return meta


async def _resolve(c: DryCall):
    r = c.result
    need(r.flow, "a flow")
    r.resolution, meta = await resolve_item(c.llm, c.doc, r.decomposition, r.flow, c.model, place=c.story)
    r.playout = None
    r.highlights = []
    return meta


async def _playout(c: DryCall):
    r = c.result
    need(r.resolution, "a resolution")
    r.playout, meta = await playout_item(c.llm, c.doc, r.decomposition, r.resolution, c.model, place=c.story)
    c.warnings.extend(playout_warnings(c.doc, r.playout))
    r.highlights = []
    return meta


async def _highlights(c: DryCall):
    r = c.result
    need(r.resolution, "a resolution")
    record = r.decomposition_record(c.doc)
    found, meta = await highlights_item(
        c.llm, c.doc, record, c.model, objectives=c.objectives_record, contrast=r.contrast
    )
    r.highlights = list(found.phrases)
    c.warnings.extend(highlights_warnings(texts_of(c.doc, record, c.objectives_record), r.highlights))
    return meta


async def _compose(c: DryCall):
    # From the pieces of this run and the stored objectives and story (with the beat
    # this run wrote, if it wrote one).
    r = c.result
    story_for = c.story_record or c.story.get("framed_record")
    if c.story_record is not None and r.beat is not None:
        story_for = {**c.story_record, "beat": r.beat}
    game, r.game_missing = compose_document(
        c.doc,
        c.objectives_record,
        story_for,
        r.decomposition_record(c.doc),
        r.entity_catalog,
        r.entity_links,
        r.case,
        r.explainer,
    )
    r.game = {k: game[k] for k in ("public", "key")} if game else None
    if game is None:
        raise NotProcessable(f"not ready for the game, missing: {', '.join(r.game_missing)}")
    return None


# The steps with a dry form, in the order of the full job. The objectives and story have
# none: their stored records are used.
_DRY = {
    "decompose": _decompose,
    "entities": _entities,
    "background": _background,
    "background_check": _background_check,
    "analogy": _analogy,
    "analogy_payoff": _analogy_payoff,
    "briefing": _briefing,
    "frame": _frame,
    "beat": _beat,
    "flow": _flow,
    "option_flows": _option_flows,
    "resolve": _resolve,
    "playout": _playout,
    "highlights": _highlights,
    "compose": _compose,
}
DRY_STAGES = tuple(_DRY)


async def run_dry(
    llm: InterrogationService,
    doc: dict,
    result: Result,
    story_record: dict | None,
    stages: Sequence[str],
    model: str,
    objectives_record: dict | None = None,
) -> AsyncIterator[dict]:
    """Runs `stages` in order on `result` (the stored records, `Result.from_records`) and
    yields one step dict per stage: `stage`, `status` ("ok", "failed <code>" or
    "skipped ..."), `tokens`, `seconds`, `warnings` and, on a failure, `detail`. A failed
    step does not stop the run; the steps that need its result fail with 409."""
    story = story_of(doc, story_record)
    for stage in stages:
        if stage not in _DRY:
            step = {
                "stage": stage,
                "status": "skipped (no dry form; the stored record is used)",
                "warnings": [],
            }
            result.steps.append(step)
            yield step
            continue
        started = time.monotonic()
        warnings: list[str] = []
        call = DryCall(llm, doc, result, story, story_record, objectives_record, model, warnings)
        try:
            meta = await _DRY[stage](call)
            step = {
                "stage": stage,
                "status": "ok",
                "tokens": meta.total_tokens if meta else 0,
                "attempts": meta.attempts if meta else 0,
            }
        except ApiError as exc:
            step = {"stage": stage, "status": f"failed {exc.status_code}", "detail": str(exc.detail)}
        step["seconds"] = round(time.monotonic() - started, 1)
        step["warnings"] = warnings
        result.steps.append(step)
        yield step


def original_view(doc: dict, story_record: dict | None, objectives_record: dict | None) -> dict:
    """The original question as the evaluation page shows it, with its answer key."""
    prompt = doc.get("prompt") or {}
    correct = set(correct_indices(doc))
    chapter = scenario_of(doc)
    feedbacks = prompt.get("feedbacks") or []
    return {
        "id": str(doc["_id"]),
        "section": doc.get("section", ""),
        "assessment_type": doc.get("assessment_type", ""),
        "source": doc.get("source", ""),
        "chapter": chapter.title if chapter else "",
        "scenario": squash(clean_question(split_scenario(prompt.get("question"))[0])),
        "stem": squash(clean_question(stem_of(doc))),
        "question": squash(clean_question(prompt.get("question", ""))),
        "answers": [
            {
                "index": i,
                "text": clean_plain(answer),
                "correct": i in correct,
                "feedback": clean_plain(feedbacks[i]) if i < len(feedbacks) else "",
            }
            for i, answer in enumerate(answers_of(doc))
        ],
        "explanation": clean_plain(prompt.get("explanation", "")),
        "story": _record(story_record),
        "objectives": _record(objectives_record),
    }


def _record(record: dict | None) -> dict | None:
    if not record:
        return None
    return _plain({k: v for k, v in record.items() if k not in ("_id", "ica")})


def _plain(value):
    """A Mongo record as JSON-safe values (ObjectIds and datetimes as strings)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
