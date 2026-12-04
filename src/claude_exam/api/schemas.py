import logging
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from claude_exam.api.llm.types import CallMeta

logger = logging.getLogger(__name__)


class ImportCount(BaseModel):
    name: str
    count: int


class ImportResult(BaseModel):
    source: str
    # Questions stored by this call (0 for a dry run).
    inserted: int
    # Set when a background pipeline job was started for the import.
    job_id: str | None = None
    # True when nothing was stored: the rest of the report says what an import would do.
    dry_run: bool = False
    # True when the questions were stored held for manual processing (`hold.py`).
    manual: bool = False
    # Questions that would be (or were) stored: in the file, and not a duplicate.
    new: int = 0
    # Left out: the same question and answers are already stored, or occur earlier in
    # the file.
    duplicates: int = 0
    # New questions the game cannot play (not pick-one with 2-4 answers). They are
    # stored and processed, for the study routes.
    unplayable: int = 0
    # New questions per chapter the text names, and how many have no scenario
    # paragraph (the story step picks their chapter).
    chapters: list[ImportCount] = []
    without_scenario: int = 0
    # Scenario paragraphs no chapter claims (the start of each): these questions get
    # no story until `scenario_catalog.py` has a chapter for them.
    unknown_scenarios: list[ImportCount] = []
    # Sections without objectives in `objective_catalog.py`: not tagged until added.
    unknown_sections: list[ImportCount] = []


class QuestionSummary(BaseModel):
    id: str
    section: str
    assessment_type: str
    source: str
    question: str


class Question(QuestionSummary):
    answers: list[str]
    feedbacks: list[str]
    correct_response: list[str]
    explanation: str
    related_lectures: list[Any]


class QuestionCreate(BaseModel):
    """The body of `POST /questions/`: one question, shaped like an item of an imported
    practice-exam file. It is stored as the import stores one (HTML stripped,
    `text_hash` set)."""

    section: str = Field(min_length=1, max_length=200)
    assessment_type: str = Field(default="multiple-choice", max_length=100)
    source: str = Field(default="api", min_length=1, max_length=300)
    question: str = Field(min_length=1, max_length=20_000)
    answers: list[Annotated[str, Field(min_length=1, max_length=5_000)]] = Field(
        min_length=2, max_length=10
    )
    # One per answer, or none.
    feedbacks: list[Annotated[str, Field(max_length=5_000)]] = []
    # Answer letters ("a" is the first answer).
    correct_response: list[Annotated[str, Field(pattern=r"^[a-z]$")]] = Field(min_length=1)
    explanation: str = Field(default="", max_length=20_000)
    related_lectures: list[Any] = []

    @model_validator(mode="after")
    def _aligned(self) -> "QuestionCreate":
        if self.feedbacks and len(self.feedbacks) != len(self.answers):
            raise ValueError("feedbacks must have one entry per answer, or none")
        out_of_range = [
            c for c in self.correct_response if ord(c) - ord("a") >= len(self.answers)
        ]
        if out_of_range:
            raise ValueError(f"correct_response names no answer: {', '.join(out_of_range)}")
        return self

    def as_item(self) -> dict:
        """The question as an item of an imported file (`normalize_result` reads it)."""
        return {
            "section": self.section,
            "assessment_type": self.assessment_type,
            "prompt": {
                "question": self.question,
                "answers": list(self.answers),
                "feedbacks": list(self.feedbacks),
                "explanation": self.explanation,
            },
            "correct_response": list(self.correct_response),
            "related_lectures": list(self.related_lectures),
        }


# Question search. Unlike the /game models, these DO carry the answer key: they back
# the study skills (look up the answer / explanation for a question), not the game.
class SearchHit(BaseModel):
    id: str
    # MongoDB textScore; higher is a better match.
    score: float
    section: str
    assessment_type: str
    question: str
    answers: list[str]
    # Text of the correct answer(s), resolved from `correct_response` letters.
    correct_answers: list[str]
    explanation: str


class SearchResponse(BaseModel):
    items: list[SearchHit]
    total: int


# Long enough for a whole pasted question (with its scenario paragraph, ~1.2k chars).
SEARCH_TEXT_MAX = 2000


class SearchRequest(BaseModel):
    """The body of `POST /v1/search/...`: the same fields as the GET query, for texts
    too long for a URL (a pasted question, percent-encoded, can pass a proxy's limit)."""

    q: str = Field(min_length=2, max_length=SEARCH_TEXT_MAX)
    # Empty means any: JsonUtility writes "" for an unset string, never null.
    section: str = Field(default="", max_length=200)
    assessment_type: str = Field(default="", max_length=100)
    limit: int = Field(default=5, ge=1, le=50)


class QuestionPage(BaseModel):
    items: list[QuestionSummary]
    total: int
    offset: int
    limit: int


# Game models are flat and null-free so Unity's JsonUtility can parse them. Nothing a
# game client can read says which answer is correct: it learns that, with the
# feedback and explanation, only by answering inside a round (`/v2/game/rounds`).

# Examination ids are ObjectId hex strings; the pattern also keeps them safe to use
# as keys in a round document's field paths.
OBJECT_ID_PATTERN = r"^[0-9a-f]{24}$"
GameQuestionId = Annotated[str, Field(pattern=OBJECT_ID_PATTERN)]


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


GameBatchSize = Annotated[int, Field(ge=1, le=50)]


class GameRoundRequest(BaseModel):
    count: GameBatchSize = 10
    # Empty means any: JsonUtility writes "" for an unset string, never null.
    section: str = Field(default="", max_length=200)
    assessment_type: str = Field(default="", max_length=100)
    # An objective key: only questions tagged with it (as main or secondary objective).
    objective: str = Field(default="", max_length=100)
    # A chapter key and a stage key: only questions whose story record has them.
    scenario: str = Field(default="", max_length=100)
    stage: str = Field(default="", max_length=100)
    # With `scenario` or `stage`: serve the questions in story order instead of at random.
    ordered: bool = False
    # A problem key (`GET /v2/game/problems`) or a vault tag (`GET /v2/game/tags`): only
    # the questions the vault's last pushed pass lists under it.
    problem: str = Field(default="", max_length=100)
    tag: str = Field(default="", max_length=100)


class GameRoundBatchRequest(BaseModel):
    """Ask for the round's next batch. `batch_index` is the batch wanted (the start is batch 0,
    so the first call sends 1); sending the same index again returns that batch again."""

    batch_index: int = Field(ge=1)
    count: GameBatchSize = 10


class GameAnswerRequest(BaseModel):
    question_id: GameQuestionId
    answer_index: int = Field(ge=0)


class GameReview(BaseModel):
    """What one version of a question shows once it is answered."""

    explanation: str = ""
    # One per answer, index-aligned with the question's answers.
    feedbacks: list[str] = []


class GameFiftyFiftyRequest(BaseModel):
    question_id: GameQuestionId


class GameFiftyFiftyResult(BaseModel):
    question_id: str
    eliminated_indices: list[int]
    fifty_fifty_remaining: int


class GameRoundQuestionRequest(BaseModel):
    question_id: GameQuestionId


class GameSectionList(BaseModel):
    items: list[str]


class GameObjective(BaseModel):
    key: str
    # Section name without its "Domain N: " prefix.
    section: str
    title: str
    statement: str
    # Playable questions tagged with it (as main or secondary objective).
    count: int


class GameObjectiveList(BaseModel):
    items: list[GameObjective]


class GameProblemRef(BaseModel):
    """A problem the question poses, as the game may show it before answering: only its
    key, title and place in the vault's list. A problem's summary, synthesis and `see`
    pages name the fix, so they never reach `/v2/game`."""

    key: str
    title: str
    order: int = 0


class GameProblem(GameProblemRef):
    # Served questions listed under the problem.
    count: int = 0


class GameProblemList(BaseModel):
    items: list[GameProblem]


class GameTag(BaseModel):
    key: str
    count: int = 0


class GameTagList(BaseModel):
    items: list[GameTag]


class GameStage(BaseModel):
    key: str
    title: str
    # Playable questions of the chapter in this stage.
    count: int


class GameChapter(BaseModel):
    key: str
    title: str
    # The chapter's place on the game's map.
    district: str
    # Shown when the player enters the chapter, and when it is finished.
    intro: str
    outro: str
    # Playable questions with a story record.
    count: int
    stages: list[GameStage]


class GameStory(BaseModel):
    """The game's main scenario: one company, chapters in play order, the same stages
    in each. Send a chapter and stage key as `scenario` and `stage` to start a round."""

    company: str
    intro: str
    chapters: list[GameChapter]


class IcaChatRequest(BaseModel):
    prompt: str
    assistant: str | None = None
    max_tokens: int | None = None


class IcaChatResponse(BaseModel):
    reply: str
    finish_reason: str | None
    total_tokens: int
    assistant_id: str


class IcaAssistant(BaseModel):
    id: str
    name: str
    model: str | None = None


class IcaAgentList(BaseModel):
    items: list[dict[str, Any]]


PartRole = Literal[
    "context", "current_state", "problem", "consequence", "goal", "constraint", "ask"
]


class SemanticPart(BaseModel):
    """One sentence of the question (built from its decomposition) with what it does in
    the question, and the
    decomposition entities (`QuestionDecomposition.entities` ids) it mentions."""

    role: PartRole
    text: str
    entity_ids: list[str] = []


ObjectiveLevel = Literal["remember", "understand", "apply", "analyze"]


class Distractor(BaseModel):
    """What one wrong answer reveals about a learner who picks it."""

    # The objective this answer would be right for, when there is one.
    confused_with: str | None = None
    misconception: str


class QuestionObjectives(BaseModel):
    """Record stored in `question_objectives`, keyed by the examination `_id` (as a
    string). Written by `objectives.tag_and_store`."""

    question_id: str
    section: str
    # Keys from `objective_catalog.OBJECTIVES`; the first is the main objective.
    objectives: list[str]
    level: ObjectiveLevel
    # 1-3, derived from `level` and `tempting` (`objectives.difficulty_of`).
    difficulty: int
    # Indices of the wrong answers that would partly work. Absent on records tagged
    # before prompt version 4.
    tempting: list[int] = []
    # One per answer, index-aligned with `prompt.answers`; None for a correct answer.
    distractors: list[Distractor | None]
    # `step_key.py`: what the record was tagged from (None on older records).
    input_key: str | None = None
    ica: CallMeta
    created_at: datetime
    updated_at: datetime


class QuestionStory(BaseModel):
    """Record stored in `question_story`, keyed by the examination `_id` (as a string).
    Written by `story.story_and_store` or loaded from `data/story_seed.json`."""

    question_id: str
    # `scenario_catalog.text_hash` of the question the record was written for.
    text_hash: str
    scenario: str
    # "text": the chapter the question's scenario paragraph names. "model": picked by
    # the model for a question without a paragraph.
    scenario_origin: Literal["text", "model"] = "text"
    stage: str
    # Position inside the stage, lowest first.
    order: int
    # Shown before the question: hand-written in a seed record, else written by the
    # key-free beat step (`beat.py`); "" until then (writing the story clears it).
    beat: str = ""
    win: str
    fail: str
    origin: Literal["seed", "ica"]
    # `step_key.py`: what a model-written record was written from (None for a seed).
    input_key: str | None = None
    # None for a seed record.
    ica: CallMeta | None = None
    # The beat step's call and input key (None for a seed beat and before it ran).
    beat_ica: CallMeta | None = None
    beat_input_key: str | None = None
    created_at: datetime
    updated_at: datetime


class EntitiesBackfill(BaseModel):
    """Result of starting an entity, icon, objectives or story backfill; `job_id` is None when
    nothing needs it."""

    job_id: str | None = None
    total: int


# Job modes (`stages.STAGES` lists the steps of each):
# "full": everything the game needs for a question, in the order objectives -> story ->
# decompose (with its parts and entities) -> beat -> icons -> flow -> resolve -> compose
# (the `game_question` document the game serves, `compose.py`). This is what an import
# starts. With `only_missing` each step is skipped where its result is current, so the
# same job resumes a broken one.
# "decompose": the decomposition and what is built on it (icons, flow, resolution).
# "icons", "flow", "resolve": one step of those (the flow also redoes its resolution).
# "playout": the play-out of the strategies, then the game document.
# "compose": only the game document, from the stored records.
# "objectives", "story": tag questions with learning objectives, or place them in their
# chapter's stages; each writes its own collection and needs its catalog first.
JobMode = Literal[
    "full",
    "icons",
    "objectives",
    "story",
    "beat",
    "decompose",
    "flow",
    "resolve",
    "playout",
    "compose",
]
# Which step a per-question job error comes from.
JobStage = Literal[
    "objectives",
    "story",
    "beat",
    "decompose",
    "icons",
    "flow",
    "resolve",
    "playout",
    "compose",
]


class SimplificationError(BaseModel):
    question_id: str
    # A `JobStage` (older jobs also name steps that no longer exist).
    stage: str = "simplify"
    status_code: int
    detail: str
    # What the model answered, when the failure is about its reply (cut at
    # `batch.MAX_REPLY_CHARS`); absent for other failures and for older jobs.
    reply: str | None = None


class SimplificationJob(BaseModel):
    """Progress of a simplification or entity job (see `JobMode`)."""

    id: str
    source: str
    # A plain string: a job of another provider's model still reads.
    model_id: str
    # Defaults cover jobs recorded before these fields existed.
    # A `JobMode` (older jobs also name modes that no longer exist).
    mode: str = "simplify"
    only_missing: bool = False
    status: Literal["queued", "running", "completed", "failed"]
    total: int
    processed: int
    succeeded: int
    # Every question with an error. `entities_failed` is kept for jobs recorded before
    # the entity step was built from the decomposition.
    failed: int
    entities_failed: int = 0
    # Questions whose earlier steps were stored but whose icon step failed.
    icons_failed: int = 0
    # Entity and icon jobs with `only_missing`: questions that already had them when reached.
    skipped: int = 0
    # Failures per step, every one counted (a question can fail more than one step of
    # a "full" job).
    stages_failed: dict[str, int] = {}
    errors: list[SimplificationError]
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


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
    it, so all of it names the same entity ids. Writing the decomposition clears the
    icons, flow and resolution; writing the flow clears the resolution."""

    question_id: str
    text_hash: str
    semantic: QuestionDecomposition
    semantic_ica: CallMeta
    # Built from `semantic` in code when it is written (`decompose.parts_from`,
    # `entities.derive_entities`); the icons are the `icon` fields inside `entities`.
    parts: list[SemanticPart] = []
    entities: PromptEntities = PromptEntities()
    # The icon picks by id (None before the icon step ran, or on a record written
    # before they were stored this way); `entities` carries the same keys.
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
    created_at: datetime
    updated_at: datetime

    @field_validator("flow", "resolution", "playout", mode="wrap")
    @classmethod
    def _outdated_part_reads_as_none(cls, value, handler):
        # A flow or resolution of an older shape (edges once said from/to) is outdated
        # anyway (its version differs); it must not make the whole record unreadable.
        try:
            return handler(value)
        except ValidationError as exc:
            logger.warning("ignoring a malformed stored flow, resolution or play-out: %s", exc)
            return None


class GamePart(BaseModel):
    role: str
    text: str
    entity_ids: list[str] = []


class GameFlow(BaseModel):
    """A flow for the game, flat and null-free (`DecisionFlow` with its visualization
    spread out). All lists are empty when the question has no flow."""

    primary: str = ""
    secondary: list[str] = []
    reason: str = ""
    trigger: str = ""
    nodes: list[FlowNode] = []
    edges: list[FlowEdge] = []


# ---------- /v2/game: the composed question (`compose.py`, collection `game_question`) ----------
# One document per question, built once by the pipeline's last step and served as it is.
# `GameCard` is everything shown before answering; `GameCardKey` is the answer key, kept
# in the round entry and sent only in the answer result. Flat and null-free (JsonUtility).


class GameCastMember(BaseModel):
    """One entity of the question's decomposition (concepts included), referenced by
    `ref` from the briefing, the ask, the tools and the map."""

    ref: str
    name: str
    # The decomposition type: actor, system, object, knowledge_source, artifact,
    # external_service or concept.
    type: str
    aliases: list[str] = []
    # Icon key from `icon_catalog.ICONS`; "" when the client should draw its default.
    icon: str = ""
    # Whether the scenario or the stem names it (False: only an answer does, so a client
    # should show it only on that answer's tool).
    scene: bool = True


class GameAction(BaseModel):
    """One event of the scenario, in the order it happened: who (`actor`) does what
    (`name`) to what (`target`), with what it reads and makes. The refs are cast refs
    ("" or empty when none)."""

    ref: str
    name: str
    sequence: int = 0
    actor: str = ""
    target: str = ""
    inputs: list[str] = []
    outputs: list[str] = []
    icon: str = ""


class GameAsk(BaseModel):
    text: str
    entity_ids: list[str] = []


class GameTool(BaseModel):
    """One answer as a tool the player can use: its text, what it proposes in a few
    words (`label`, unjudged) and the cast members it is made of."""

    index: int
    text: str
    label: str = ""
    icon: str = ""
    components: list[str] = []


class GameCard(BaseModel):
    """What the game shows before the question is answered, in the order a player meets
    it: the beat, the briefing item by item, the ask, the tools, and the map."""

    id: str
    section: str
    assessment_type: str
    scenario: str = ""
    stage: str = ""
    objectives: list[str] = []
    difficulty: int = 0
    # What a correct answer has to achieve (the same texts the key's outcomes list as
    # `supported_requirements`; which answer meets which stays in the key).
    requirements: list[str] = []
    icon: str = ""
    beat: str = ""
    # The full original text (a fallback); `stem` is it without the scenario paragraph.
    question: str
    stem: str = ""
    # How many cards answer it: 1, or the number of correct answers of a multi-select
    # question ("Select TWO"), which is played one pick at a time.
    pick_count: int = 1
    # The question's semantic parts without the ask: context, current state, constraint,
    # problem, consequence and goal, in that order.
    briefing: list[GamePart] = []
    ask: GameAsk
    cast: list[GameCastMember] = []
    # What happened in the scenario, step by step (the decomposition's events).
    actions: list[GameAction] = []
    tools: list[GameTool] = []
    map: GameFlow = Field(default_factory=lambda: GameFlow())
    # From the vault's last pushed pass (`findings/`): the problems listing the question
    # (vault order) and its tags. Never the question's vault title, which names the answer.
    problems: list[GameProblemRef] = []
    tags: list[str] = []


class GameOutcome(BaseModel):
    """What one answer leads to. Part of the answer key."""

    index: int
    verdict: Literal["correct", "incorrect"]
    impact: Impact
    # One line of story: what happens if the player uses this tool.
    consequence: str = ""
    # What picking it suggests the player got wrong ("" for the correct answer).
    misconception: str = ""
    reason: str = ""
    gaps: list[str] = []
    # The `answer_requirements` this answer meets, by their text.
    supported_requirements: list[str] = []
    # The strategy played out when the player tries this answer (`playout.py`): its
    # steps, what the attempt taught and what to look for next. Empty before that step.
    beats: list[PlayoutBeat] = []
    finding: str = ""
    next_move: str = ""


class GameCardKey(BaseModel):
    """The answer key of a composed question (never sent before answering)."""

    # The first correct answer; `correct_indices` has them all (one, or several on a
    # multi-select question). Keys composed before it existed have only `correct`.
    correct: int
    correct_indices: list[int] = []
    review: GameReview
    outcomes: list[GameOutcome]
    rule: str = ""
    answer_requirements: list[str] = []
    # The chapter's story lines after a correct / wrong answer ("" without them).
    win: str = ""
    fail: str = ""
    # The map continued with the correct mechanism (nodes and edges marked `added`).
    resolution_flow: GameFlow = Field(default_factory=lambda: GameFlow())


class GameCardList(BaseModel):
    items: list[GameCard]
    total: int


class GameCardRound(BaseModel):
    round_id: str
    items: list[GameCard]
    total: int
    fifty_fifty_charges: int


class GameCardBatch(BaseModel):
    batch_index: int
    items: list[GameCard]
    remaining: int


class GameCardRoundQuestion(BaseModel):
    item: GameCard


class GameCardAnswerResult(BaseModel):
    """The result of one answer. A multi-select question (`GameCard.pick_count` > 1) is
    answered one pick per call; the first `needed` picks are scored, all or nothing.
    Before the scoring pick (`scored` false) the key stays back: `is_correct` says only
    whether this card is one of the correct ones, `correct_index` is -1,
    `correct_indices` is [], `outcomes` hold the picked cards only, and each outcome
    keeps `index`, `verdict`, `impact`, `beats`, `finding` and `next_move`; the rest is
    empty. From the scoring pick on it is the whole key, as for a single answer."""

    question_id: str
    answer_index: int
    # The question's result: on a multi-select question, once scored, true only when the
    # scored picks are exactly the correct answers.
    is_correct: bool
    correct_index: int
    correct_indices: list[int] = []
    # The picks so far, in order (just `[answer_index]` for a single answer), the correct
    # ones among them, and how many picks are scored.
    picked: list[int] = []
    found: list[int] = []
    needed: int = 1
    scored: bool = True
    # Every correct answer has been picked (scored or not).
    solved: bool = False
    # The round after this answer: its 50/50 charges, and the correct answers in a row
    # towards the next one.
    fifty_fifty_remaining: int
    correct_streak: int
    # The outcome of the answer given, and the story line that follows it.
    outcome: GameOutcome
    # Every answer's outcome, by index (the key is out once the question is answered), so a
    # client can show what each tool would have led to.
    outcomes: list[GameOutcome] = []
    story_line: str = ""
    review: GameReview
    rule: str = ""
    answer_requirements: list[str] = []
    resolution_flow: GameFlow = Field(default_factory=lambda: GameFlow())


class GameRoundEliminated(BaseModel):
    """What the 50/50 removed from one question of a round."""

    question_id: str
    eliminated_indices: list[int]


class GameRoundState(BaseModel):
    """A round read back to be played on: its cards in the order added, the results of the
    answered questions only (so no key of an open one), and the round's counters."""

    round_id: str
    items: list[GameCard]
    answers: list[GameCardAnswerResult]
    # Multi-select questions picked but not scored yet: the result of the last pick
    # (partial, key held back).
    picks: list[GameCardAnswerResult] = []
    eliminated: list[GameRoundEliminated]
    fifty_fifty_remaining: int
    correct_streak: int
    # How many batches the round has; the next one to ask for.
    batch_count: int
    # Playable questions the round doesn't have yet.
    remaining: int


class HeldQuestion(BaseModel):
    """A question held for manual processing (`pipeline/hold.py`), as the evaluation
    page lists it: the start of its text and the steps it still needs."""

    id: str
    source: str
    section: str
    question: str
    missing: list[str]


class HeldQuestionList(BaseModel):
    items: list[HeldQuestion]
    total: int


class HoldState(BaseModel):
    id: str
    held: bool
    missing: list[str]


# --- What the vault's improvement passes found (`findings/`) ---------------------------
# Pushed by `scripts/push_findings.py` after a pass; the API only reads them.


class ProblemRef(BaseModel):
    key: str
    title: str


class ProblemGroup(BaseModel):
    """A problem that recurs across questions: a hub page in the vault."""

    key: str
    title: str
    summary: str = ""
    question_ids: list[str]
    see: list[str] = []
    synthesis: str = ""
    updated_at: datetime | None = None


class ProblemGroupList(BaseModel):
    items: list[ProblemGroup]
    total: int


class QuestionFindings(BaseModel):
    """A question's title and tags from the vault, and the problems that list it. `title`
    is None while no pass has named the question."""

    question_id: str
    title: str | None = None
    tags: list[str] = []
    problems: list[ProblemRef] = []
    updated_at: datetime | None = None


class PushedQuestion(BaseModel):
    question_id: str
    title: str
    tags: list[str] = []


class PushedProblem(BaseModel):
    # None for a problem the vault has not pushed before: the push gives it one.
    key: str | None = None
    title: str
    summary: str = ""
    question_ids: list[str]
    see: list[str] = []
    synthesis: str = ""


class VaultIteration(BaseModel):
    """One improvement pass of the vault, whole: every question note it names and every
    problem (a stored problem the pass does not list is deleted)."""

    questions: list[PushedQuestion]
    problems: list[PushedProblem]


class FindingChange(BaseModel):
    # A question id, or a problem key.
    ref: str
    title: str
    change: Literal["added", "changed", "removed"]
    fields: list[str] = []


class PushReport(BaseModel):
    dry_run: bool
    questions: list[FindingChange]
    problems: list[FindingChange]
    unchanged_questions: int
    unchanged_problems: int
    # Unchanged problems only moved in Wiki/problems.json (their `order`; not a change).
    moved: int = 0
    # Every pushed problem's key, by title (new ones included).
    keys: dict[str, str]
