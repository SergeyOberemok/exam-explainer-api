"""A question's pieces outside the database: what a dry run writes to, and what the evaluation
page and `scripts/run_pipeline.py` show (`Draft`)."""

from typing import NamedTuple

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content import entity_catalog
from claude_exam.api.content.entity_catalog import with_picks
from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.records import has_flow
from claude_exam.api.content.schemas import (
    Analogy,
    AnalogyPayoff,
    Background,
    DecisionFlow,
    OptionFlows,
    PromptEntities,
    QuestionIcons,
    SemanticPart,
)
from claude_exam.api.content.stored import (
    read_analogy,
    read_background,
    read_decomposition,
    read_payoff,
    stored_entities,
)
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.errors import NeedsStep
from claude_exam.api.pipeline.flowchart import as_flow, mermaid
from claude_exam.api.questions.domain import answers_of
from claude_exam.api.questions.normalization import clean_plain


def plain(value):
    """A Mongo record as JSON-safe values (ObjectIds and datetimes as strings)."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class Draft:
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
        # The vault's entity catalog and the question's links (`content/entity_catalog.py`).
        self.entity_catalog: dict | None = None
        self.entity_links: list | None = None
        # The stored case and explainer, which the key's explainer is put together from.
        self.case: dict | None = None
        self.explainer: dict | None = None
        self.flow: DecisionFlow | None = None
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
        case: dict | None = None,
        explainer: dict | None = None,
    ) -> "Draft":
        result = cls()
        result.case, result.explainer = case, explainer
        result.entity_catalog = entity_catalog
        result.entity_links = entity_links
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
            "option_flows": dump(self.option_flows),
            "beat": self.beat,
            "game": plain(self.game),
            "game_missing": self.game_missing,
        }
        if doc is not None:
            answers = [clean_plain(a) for a in answers_of(doc)]
            out["mermaid"] = {
                "flow": mermaid(self.flow, answers) if self.flow is not None else "",
                "options": [
                    mermaid(as_flow(o))
                    for o in (self.option_flows.options if self.option_flows is not None else [])
                ],
            }
        return out


def need[T](value: T | None, what: str) -> T:
    """`value`, which the dry step cannot do without."""
    if value is None:
        raise NeedsStep(f"needs {what}: run that step first (or store one)")
    return value


class DryCall(NamedTuple):
    """What one dry step runs with; `result` and `story` are changed in place."""

    llm: InterrogationService
    doc: dict
    result: Draft
    # Where the question stands in the story (`story_of`), with the beat this run wrote.
    story: dict
    story_record: dict | None
    objectives_record: dict | None
    model: ModelId
    warnings: list[str]

    @property
    def q(self):
        return key_free(self.doc)
