"""What the pipeline reads out of a question: visual entities, semantic parts, the
decomposition, the decision flow, the resolution, the play-out, the icon picks and the
record that holds them together."""

import logging
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from claude_exam.api.llm.types import CallMeta

logger = logging.getLogger(__name__)


EntityKind = Literal["actor", "object", "action"]


class VisualEntity(BaseModel):
    """A reusable thing a diagram can show: who acts, what is handled, what is done.
    The same entity is repeated wherever it is mentioned; match across questions by
    normalized `name`."""

    name: str
    kind: EntityKind
    aliases: list[str] = []
    # The id of this entity in the question's decomposition ("" when the entities were
    # extracted without one), so parts and flow nodes can point at its icon.
    ref: str = ""
    # Key from `icon_catalog.ICONS`, set by the icon step (None before it has run).
    icon: str | None = None


class AnswerEntities(BaseModel):
    """Entities of one answer (an object, since lists of lists are awkward for clients)."""

    entities: list[VisualEntity] = []
    # Icon key for what this answer proposes; it need not be one of its entities' icons.
    icon: str | None = None


class PromptEntities(BaseModel):
    """Visual entities of a question, resolved per place they are mentioned."""

    # Icon key for the question as a whole.
    question_icon: str | None = None
    question: list[VisualEntity] = []
    # One item per answer, index-aligned with `prompt.answers`.
    answers: list[AnswerEntities] = []

    @model_validator(mode="before")
    @classmethod
    def _from_catalog(cls, data: Any) -> Any:
        """Read the first stored shape: a catalog plus id references. A malformed one
        raises ValueError, which pydantic reports as a ValidationError."""
        if not (isinstance(data, dict) and isinstance(data.get("entities"), list)):
            return data
        catalog: dict[str, dict] = {}
        for entity in data["entities"]:
            if not isinstance(entity, dict) or not isinstance(entity.get("id"), str):
                raise ValueError("every catalog entity needs a string 'id'")
            catalog[entity["id"]] = {k: v for k, v in entity.items() if k != "id"}

        def pick(ids: Any) -> list[dict]:
            if not isinstance(ids, list):
                raise ValueError("entity references must be a list of ids")
            return [catalog[i] for i in ids if isinstance(i, str) and i in catalog]

        answers = data.get("answers", [])
        if not isinstance(answers, list):
            raise ValueError("'answers' must be a list of id lists")
        return {
            "question": pick(data.get("question", [])),
            "answers": [{"entities": pick(ids)} for ids in answers],
        }


# "background": how a component the question names works (`pipeline/background.py`),
# the knowledge a reader needs to judge the options; never about what an answer proposes.
# "analogy": an everyday situation mirroring the scenario's problem (`pipeline/analogy.py`),
# stopping before any remedy.
PartRole = Literal[
    "context",
    "current_state",
    "problem",
    "consequence",
    "goal",
    "constraint",
    "background",
    "analogy",
    "ask",
]


class SemanticPart(BaseModel):
    """One sentence of the question (built from its decomposition) with what it does in
    the question, and the
    decomposition entities (`QuestionDecomposition.entities` ids) it mentions."""

    role: PartRole
    text: str
    entity_ids: list[str] = []


SourceStatus = Literal["explicit", "inferred", "unknown"]
DecompEntityType = Literal[
    "actor", "system", "object", "knowledge_source", "artifact", "external_service", "concept"
]
QuestionIntentKind = Literal[
    "decision_design",
    "architecture_design",
    "process_design",
    "troubleshooting",
    "root_cause_analysis",
    "comparison",
    "classification",
    "sequence_explanation",
    "policy_interpretation",
    "other",
]
RelationshipType = Literal[
    "performs",
    "acts_on",
    "uses",
    "references",
    "produces",
    "communicates_with",
    "causes",
    "leads_to",
    "depends_on",
    "routes_to",
    "reviews",
    "contests",
    "associated_with",
]
ConditionType = Literal["policy", "evidence", "confidence", "permission", "state", "time", "other"]
ConditionEvaluation = Literal["true_false", "multi_value", "unknown", "not_evaluable"]
VisualizationKind = Literal[
    "decision_flow",
    "process_flow",
    "sequence_diagram",
    "architecture_diagram",
    "cause_effect_diagram",
    "comparison_matrix",
    "entity_relationship_diagram",
    "timeline",
]
FlowNodeType = Literal["start", "process", "decision", "input", "output", "human_review", "end"]
FlowEdgeType = Literal["next", "yes", "no", "unknown", "approved", "rejected", "custom"]


class Fact(BaseModel):
    """One statement of the scenario. `evidence` is the phrase of the question it rests
    on, copied word for word ("" when it is inferred or unknown)."""

    text: str
    source_status: SourceStatus
    evidence: str


class DecompEntity(BaseModel):
    id: str
    name: str
    type: DecompEntityType
    aliases: list[str]
    description: str
    source_status: SourceStatus
    evidence: str


class DecompEvent(BaseModel):
    id: str
    name: str
    actor_id: str | None
    target_id: str | None
    input_ids: list[str]
    output_ids: list[str]
    sequence: int | None
    source_status: SourceStatus
    evidence: str


class DecompRelationship(BaseModel):
    source_id: str
    type: RelationshipType
    target_id: str
    source_status: SourceStatus


class ProblemStructure(BaseModel):
    symptoms: list[Fact]
    root_causes: list[Fact]
    consequences: list[Fact]
    affected_entities: list[str]


class DecompCondition(BaseModel):
    id: str
    description: str
    condition_type: ConditionType
    evaluation: ConditionEvaluation
    source_status: SourceStatus
    evidence: str


class GoalsAndRequirements(BaseModel):
    business_goals: list[Fact]
    behavioral_requirements: list[Fact]
    quality_requirements: list[Fact]
    constraints: list[Fact]


class QuestionIntent(BaseModel):
    primary: QuestionIntentKind
    secondary: list[QuestionIntentKind]
    question_task: str
    target_of_question: str
    success_criteria: list[str]


class ScenarioContext(BaseModel):
    description: str
    current_state: list[Fact]
    desired_state: list[Fact]


class AnswerOptionMechanism(BaseModel):
    """What one answer proposes, described without judging it."""

    index: int
    mechanism: str
    entity_ids: list[str]


class QuestionDecomposition(BaseModel):
    """Stage 1 of the spec: the meaning of a question, written WITHOUT its answer key,
    so everything here may be shown before the player answers."""

    question_summary: str
    question_intent: QuestionIntent
    context: ScenarioContext
    entities: list[DecompEntity]
    events: list[DecompEvent]
    relationships: list[DecompRelationship]
    problem: ProblemStructure
    conditions: list[DecompCondition]
    goals_and_requirements: GoalsAndRequirements
    answer_options: list[AnswerOptionMechanism]
    ambiguities_and_unknowns: list[str]


class Visualization(BaseModel):
    primary: VisualizationKind
    secondary: list[VisualizationKind]
    reason: str


class FlowNode(BaseModel):
    id: str
    type: FlowNodeType
    label: str
    entity_ids: list[str]
    # The `icon_catalog` key that fits the step ("" when none does).
    icon: str = ""
    # The decomposition condition a decision node tests ("" when none).
    condition_id: str
    source_status: SourceStatus
    # Pre-answer flow: the one decision node that is the question itself; the answer
    # cards hang on it, so it has no outgoing edges.
    is_question: bool
    # Resolution flow: added by the correct answer's mechanism.
    added: bool


class FlowEdge(BaseModel):
    source: str
    target: str
    type: FlowEdgeType
    label: str
    source_status: SourceStatus
    added: bool


class DecisionFlow(BaseModel):
    """Stage 2 of the spec: a flow of nodes and edges, with the visualization that fits
    the question (a flow without decisions is drawn as a process or cause-effect
    flow)."""

    visualization: Visualization
    trigger: str
    nodes: list[FlowNode]
    edges: list[FlowEdge]


Impact = Literal["success", "partial", "failure"]


class OptionEvaluation(BaseModel):
    index: int
    verdict: Literal["correct", "incorrect"]
    supported_requirements: list[str]
    gaps: list[str]
    reason: str
    # What happens in the story if the player picks this option (one line), and how
    # well it goes: "success" for the correct one, "partial" for a wrong one that would
    # partly work, else "failure". Defaults read resolutions stored before they existed.
    consequence: str = ""
    impact: Impact = "failure"


class Resolution(BaseModel):
    """After answering: what a right answer has to do, how the correct mechanism
    changes the flow, and how each option measures up. Part of the answer key."""

    answer_requirements: list[str]
    flow: DecisionFlow
    options: list[OptionEvaluation]
    rule: str


class PlayoutBeat(BaseModel):
    """One step of a strategy being tried: what the team does ("action"), what changes
    ("effect") or what shows up that the player can observe ("signal")."""

    kind: Literal["action", "effect", "signal"]
    text: str


class OptionPlayout(BaseModel):
    """What the player lives through when they try one answer (`pipeline/playout.py`):
    the steps, what the attempt taught about the problem and what to look for next."""

    index: int
    beats: list[PlayoutBeat]
    finding: str
    next_move: str


class Playout(BaseModel):
    """The play-out of every answer of a question. Part of the answer key."""

    options: list[OptionPlayout]


class OptionFlow(BaseModel):
    """The steps one answer's strategy performs, drawn as a small flow
    (`pipeline/option_flows.py`). Key-free and unjudged: it shows what the team would
    do and what that produces, never whether it solves the problem."""

    index: int
    trigger: str
    nodes: list[FlowNode]
    edges: list[FlowEdge]


class OptionFlows(BaseModel):
    """One step diagram per answer of a question, shown before answering."""

    options: list[OptionFlow]


class BackgroundFact(BaseModel):
    """One general fact about how a component the question names works (where it runs,
    what it can reach, what a setting it names controls), with the ids of the scenario
    entities it is about."""

    text: str
    entity_ids: list[str]


class Background(BaseModel):
    """What a reader needs to know about the question's components to judge its
    options (`pipeline/background.py`): key-free, shown before answering, 0 to 3 facts."""

    facts: list[BackgroundFact]


class BackgroundVerdict(BaseModel):
    """The check of one background fact (`pipeline/background_check.py`): the fact's text
    as it was checked, whether the briefing may show it, and why not."""

    text: str
    keep: bool
    # "" when kept; else why it was dropped, starting with who dropped it ("code: ..."
    # for the version rule, "model: ..." for the key-seeing check).
    reason: str = ""


class BackgroundCheck(BaseModel):
    """The check of a question's background against its explanation and the model it
    names (`pipeline/background_check.py`): one verdict per fact, in order. Only removes
    facts; written with the key in view, so it is never shown, only applied."""

    verdicts: list[BackgroundVerdict]


class BackgroundCheckReply(BaseModel):
    """What the key-seeing check answers: one verdict per fact number (from 1)."""

    class Item(BaseModel):
        fact: int
        keep: bool
        reason: str

    verdicts: list[Item]


class AnalogyLink(BaseModel):
    """One everyday element of an analogy's setup (its words in the setup) and the id of
    the scenario entity it stands for."""

    element: str
    entity_id: str


class Analogy(BaseModel):
    """An everyday situation that mirrors the scenario and what goes wrong in it
    (`pipeline/analogy.py`): key-free, shown in the briefing before answering, and it
    stops at the problem. An empty `setup` means the question has none."""

    setup: str
    mapping: list[AnalogyLink]


class AnalogyPayoff(BaseModel):
    """The line that finishes an analogy with the correct mechanism
    (`pipeline/analogy_payoff.py`). Part of the answer key; "" without an analogy."""

    text: str


class Highlights(BaseModel):
    """The keywords of a question (`pipeline/highlights.py`): phrases copied word for word
    from its texts, highlighted after answering wherever they occur. Part of the answer
    key."""

    phrases: list[str]


class QuestionIcons(BaseModel):
    """The icon step's picks by decomposition id (`icons.py`): every entity of the
    decomposition (concepts included) and every scenario event (an action), plus the
    question's and each answer's. Keys from `icon_catalog.ICONS`."""

    question: str | None = None
    # One per answer, index-aligned.
    answers: list[str | None] = []
    # Decomposition entity id -> key, for every entity.
    entities: dict[str, str] = {}
    # Decomposition event id -> key, for the events of the scenario with a sequence.
    actions: dict[str, str] = {}


class DecompositionRecord(BaseModel):
    """A `question_decomposition` document: the decomposition and everything built on
    it, so all of it names the same entity ids. Writing the decomposition clears every
    step built on it (entities, background, analogy and its payoff, briefing, icons,
    flow, answer steps, resolution, play-out); writing the flow clears the resolution and the play-out, and
    writing the resolution the play-out."""

    question_id: str
    text_hash: str
    semantic: QuestionDecomposition
    semantic_ica: CallMeta
    # The briefing (`briefing.py`, its own step, built in code from `semantic`).
    parts: list[SemanticPart] = []
    briefing_input_key: str | None = None
    # The visual entities (`entities.py`, its own step, built in code from `semantic`;
    # no icons inside: those are `icons`). Empty until the step runs.
    entities: PromptEntities = PromptEntities()
    entities_input_key: str | None = None
    # The icon picks by id (None before the icon step ran, or on a record written
    # before they were stored this way); stored nowhere else.
    icons: QuestionIcons | None = None
    icons_ica: CallMeta | None = None
    icons_input_key: str | None = None
    # `step_key.py` input keys of the decomposition, the flow and the resolution.
    input_key: str | None = None
    flow: DecisionFlow | None = None
    flow_ica: CallMeta | None = None
    flow_input_key: str | None = None
    resolution: Resolution | None = None
    resolution_ica: CallMeta | None = None
    resolution_input_key: str | None = None
    # The strategies played out (`playout.py`), continuing the resolution.
    playout: Playout | None = None
    playout_ica: CallMeta | None = None
    playout_input_key: str | None = None
    # The steps of each answer drawn as a flow (`option_flows.py`; key-free, built on
    # the decomposition only).
    option_flows: OptionFlows | None = None
    option_flows_ica: CallMeta | None = None
    option_flows_input_key: str | None = None
    # How the question's components work (`background.py`; key-free, built on the
    # decomposition only), shown in the briefing.
    background: Background | None = None
    background_ica: CallMeta | None = None
    background_input_key: str | None = None
    # The background's facts checked against the explanation and the model the question
    # names (`background_check.py`; sees the key, only drops facts). The briefing and the
    # analogy read the background through it (`briefing.read_background`).
    background_check: BackgroundCheck | None = None
    background_check_ica: CallMeta | None = None
    background_check_input_key: str | None = None
    # An everyday analogy of the scenario (`analogy.py`; key-free, shown in the
    # briefing) and its payoff (`analogy_payoff.py`; sees the key, in the answer key).
    analogy: Analogy | None = None
    analogy_ica: CallMeta | None = None
    analogy_input_key: str | None = None
    analogy_payoff: AnalogyPayoff | None = None
    analogy_payoff_ica: CallMeta | None = None
    analogy_payoff_input_key: str | None = None
    # The keywords (`highlights.py`; sees the key, in the answer key).
    highlights: Highlights | None = None
    highlights_ica: CallMeta | None = None
    highlights_input_key: str | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator(
        "flow",
        "resolution",
        "playout",
        "option_flows",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "highlights",
        mode="wrap",
    )
    @classmethod
    def _outdated_part_reads_as_none(cls, value, handler):
        # A flow or resolution of an older shape (edges once said from/to) is outdated
        # anyway (its version differs); it must not make the whole record unreadable.
        try:
            return handler(value)
        except ValidationError as exc:
            logger.warning("ignoring a malformed stored flow, resolution, play-out or answer steps: %s", exc)
            return None
