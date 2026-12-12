"""A dry run of the ingest pipeline on ONE question: the steps' compute functions are
chained in memory, each step's result feeding the next, and NOTHING is written.

Used by `scripts/run_pipeline.py --dry-run` and the prompt evaluation page
(`routers/evaluate.py`). A step that is not run uses what is stored (`stages=("flow",)`
draws the flow of the stored decomposition). The objectives and story steps have no dry
form: their stored records are used (the beat is written on the stored story's stage).
A dry decomposition also builds its entities, as storing it would, and clears the
briefing: the `briefing` step builds it (no model call), with the background a dry
`background` step wrote (else the stored one).
"""

import time
from collections.abc import AsyncIterator, Sequence

from claude_exam.api.errors import ApiError
from claude_exam.api.game.domain import answers_of, correct_indices, story_of
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.background import background_item, background_warnings
from claude_exam.api.pipeline.beat import beat_item
from claude_exam.api.pipeline.briefing import briefing_warnings, parts_from, read_background
from claude_exam.api.pipeline.compose import compose as compose_document
from claude_exam.api.pipeline.decompose import (
    decompose_item,
    has_flow,
    has_resolution,
    read_decomposition,
)
from claude_exam.api.pipeline.entities import derive_entities
from claude_exam.api.pipeline.errors import NeedsStep, NoDryRun, NotProcessable
from claude_exam.api.pipeline.flow import flow_item, leak_warning, mermaid, resolve_item
from claude_exam.api.pipeline.icons import pick_icons, stored_entities
from claude_exam.api.pipeline.option_flows import (
    as_flow,
    option_flows_item,
    option_flows_warnings,
)
from claude_exam.api.pipeline.playout import playout_item, playout_warnings
from claude_exam.api.pipeline.question_view import key_free
from claude_exam.api.questions.normalization import clean_plain, clean_question
from claude_exam.api.scenario_catalog import (
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
)
from claude_exam.api.schemas.decomposition import (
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

DRY_STAGES = (
    "decompose",
    "background",
    "briefing",
    "beat",
    "icons",
    "flow",
    "option_flows",
    "resolve",
    "playout",
    "compose",
)


class Result:
    """The pieces the steps make, whichever way they were made."""

    def __init__(self) -> None:
        self.decomposition = None
        self.parts: list[SemanticPart] = []
        # How the components the question names work (`background.py`).
        self.background: Background | None = None
        self.entities: PromptEntities | None = None
        # The icon picks by id (entities and actions), as the icon step stores them.
        self.icons: QuestionIcons | None = None
        self.flow: DecisionFlow | None = None
        self.resolution: Resolution | None = None
        self.playout: Playout | None = None
        # The steps of each answer (`option_flows.py`).
        self.option_flows: OptionFlows | None = None
        # The beat written by a dry run (None: the stored story's beat is used).
        self.beat: str | None = None
        # The game document (`compose.py`): composed by a dry run from the pieces above,
        # or the stored one; `game_missing` is what kept a dry run from composing it.
        self.game: dict | None = None
        self.game_missing: list[str] = []
        self.steps: list[dict] = []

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
            "entities": entities.model_dump(),
            "icons": self.icons.model_dump() if drawn else None,
            "icons_ica": {"dry": True} if drawn else None,
            "flow": self.flow.model_dump() if self.flow is not None else None,
            "resolution": self.resolution.model_dump() if self.resolution is not None else None,
            "playout": self.playout.model_dump() if self.playout is not None else None,
            "option_flows": (
                self.option_flows.model_dump() if self.option_flows is not None else None
            ),
        }

    @classmethod
    def from_records(
        cls,
        doc: dict,
        decomposition: dict | None,
        game: dict | None = None,
    ) -> "Result":
        result = cls()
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
            try:
                result.icons = QuestionIcons.model_validate(decomposition["icons"]) if decomposition.get("icons") else None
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
            "entities": dump(self.entities),
            "icons": dump(self.icons),
            "flow": dump(self.flow),
            "resolution": dump(self.resolution),
            "playout": dump(self.playout),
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
    q = key_free(doc)

    async def run(stage: str, warnings: list[str]):
        if stage == "decompose":
            result.decomposition, meta = await decompose_item(llm, doc, model)
            result.parts = []
            result.background = None
            result.entities = derive_entities(result.decomposition, q)
            result.icons = None
            result.flow = result.resolution = result.playout = None
            result.option_flows = None
            return meta
        if stage == "background":
            need(result.decomposition, "a decomposition")
            result.background, meta = await background_item(llm, doc, result.decomposition, model)
            warnings.extend(background_warnings(doc, result.background, correct_indices(doc)))
            return meta
        if stage == "briefing":
            need(result.decomposition, "a decomposition")
            result.parts = parts_from(result.decomposition, q, result.background)
            warnings.extend(briefing_warnings(result.decomposition, q))
            return None
        if stage == "beat":
            result.beat, meta = await beat_item(
                llm, doc, story, model, decomposition=result.decomposition
            )
            story["beat"] = result.beat
            return meta
        if stage == "icons":
            need(result.decomposition, "a decomposition")
            result.entities, result.icons, meta = await pick_icons(
                llm, q, result.entities or PromptEntities(), model, decomposition=result.decomposition
            )
            return meta
        if stage == "flow":
            need(result.decomposition, "a decomposition")
            result.flow, meta = await flow_item(llm, doc, result.decomposition, model)
            result.resolution = result.playout = None
            warning = leak_warning(doc, result.flow)
            if warning:
                warnings.append(warning)
            return meta
        if stage == "option_flows":
            need(result.decomposition, "a decomposition")
            result.option_flows, meta = await option_flows_item(
                llm, doc, result.decomposition, model
            )
            warnings.extend(option_flows_warnings(result.option_flows, correct_indices(doc)))
            return meta
        if stage == "resolve":
            need(result.flow, "a flow")
            result.resolution, meta = await resolve_item(
                llm, doc, result.decomposition, result.flow, model, place=story
            )
            result.playout = None
            return meta
        if stage == "playout":
            need(result.resolution, "a resolution")
            result.playout, meta = await playout_item(
                llm, doc, result.decomposition, result.resolution, model, place=story
            )
            warnings.extend(playout_warnings(doc, result.playout))
            return meta
        if stage == "compose":
            # From the pieces of this run and the stored objectives and story (with the
            # beat this run wrote, if it wrote one).
            story_for = story_record
            if story_record is not None and result.beat is not None:
                story_for = {**story_record, "beat": result.beat}
            game, result.game_missing = compose_document(
                doc, objectives_record, story_for, result.decomposition_record(doc)
            )
            result.game = {k: game[k] for k in ("public", "key")} if game else None
            if game is None:
                raise NotProcessable(f"not ready for the game, missing: {', '.join(result.game_missing)}")
            return None
        raise NoDryRun("no dry run for this step: its stored record is used")

    for stage in stages:
        if stage not in DRY_STAGES:
            step = {"stage": stage, "status": "skipped (no dry form; the stored record is used)", "warnings": []}
            result.steps.append(step)
            yield step
            continue
        started = time.monotonic()
        warnings: list[str] = []
        try:
            meta = await run(stage, warnings)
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
