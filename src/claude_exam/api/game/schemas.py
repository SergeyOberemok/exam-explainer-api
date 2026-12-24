"""The game (`/v2/game`): requests, rounds, the composed question and its answer key."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from claude_exam.api.content.schemas import FlowEdge, FlowNode, Impact, PlayoutBeat
from claude_exam.api.core.ids import OBJECT_ID_PATTERN
from claude_exam.api.findings.schemas import MAP_ROOT
from claude_exam.api.questions.schemas import SearchRequest

# Game models are flat and null-free so Unity's JsonUtility can parse them. Nothing a
# game client can read says which answer is correct: it learns that, with the
# feedback and explanation, only by answering inside a round (`/v2/game/rounds`).

GameQuestionId = Annotated[str, Field(pattern=OBJECT_ID_PATTERN)]


GameBatchSize = Annotated[int, Field(ge=1, le=50)]

# The exam a client asks for (`kinds.py`); empty means every exam.
GameKind = Literal["", "architect", "developer"]
# How many answer cards the client lays out (`questions.domain.game_max_answers`): questions
# with more answers are not served to it. 4 for a client that doesn't say.
GameMaxAnswers = Annotated[int, Field(ge=2, le=6)]
# The game's anonymous player id (`learned_repository.py`): made up on the device, so
# only letters, digits and hyphens. Empty means no player: nothing is learned or left out.
PLAYER_ID_PATTERN = r"^[A-Za-z0-9-]{16,64}$"
GamePlayerId = Annotated[str, Field(pattern=r"^$|" + PLAYER_ID_PATTERN)]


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
    # How an `ordered` round with a `scenario` walks its chapter: "" or "story" stage by
    # stage (every Design card, then Build, ...); "route" problem by problem along the
    # chapter's route (`GET /v2/game/routes/{chapter}`), each problem's questions in the
    # vault's teaching order, questions in no problem last. An `ordered` round of problems
    # (`problem`, `problems` or `domain`) without a `scenario` walks the chapters in play
    # order, and inside each its route over those problems (`route`) or its stages. A
    # route walk sends each question's chapter and station (`walk` on the round, its
    # batches and its state).
    walk: Literal["", "story", "route"] = ""
    # With a route walk of a `domain` in one exam (`kind`): play that domain's campaign,
    # when it has one: its own order, act by act, the frame texts (`campaign` on the round
    # and its state) and `doors` with each scored answer. Without one it changes nothing.
    # With `problem` or `problems` too, only those of the domain are played, as a short
    # campaign: they narrow the domain here, whether it has a campaign or not.
    campaign: bool = False
    # A problem key (`GET /v2/game/problems`) or a vault tag (`GET /v2/game/tags`): only
    # the questions the vault's last pushed pass lists under it.
    problem: str = Field(default="", max_length=100)
    tag: str = Field(default="", max_length=100)
    # Several problem keys, or a capability-map domain key (`GET /v2/game/capability-map`):
    # the questions under any of them (with `problem` too; but see `campaign`), intersected
    # with `tag`. A
    # domain holds the problems the map places under it. Empty means no filter (the game
    # always sends the list). Keys nothing knows are skipped; 404 `no_questions` only when
    # none is left.
    problems: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=200)
    domain: str = Field(default="", max_length=100)
    # One exam's questions ("" for both); kept with the round for its batches.
    kind: GameKind = ""
    max_answers: GameMaxAnswers = 4
    # A round with no questions yet (the game's freeflow): the client adds each one it
    # plays with `/questions`, from either exam. `count` and the filters are then ignored,
    # and the round serves no batches.
    empty: bool = False
    # Whose round it is: a correct scored answer marks the question learned for them.
    player_id: GamePlayerId = ""
    # Leave out the questions the player has learned (needs `player_id`), in the round,
    # its batches and its counts. Ignored by an `empty` round.
    new_only: bool = False
    # How many crates the client's board will hold (start and later batches), so the
    # round's secret crates are counted for the whole board; 0 counts the start's
    # questions. The secrets are always drawn from the start's questions.
    board_size: int = Field(default=0, ge=0, le=500)
    # Send each card's `guide` (`GameGuide`): the game's exploration mode, where the
    # player tries answers until the question is solved. Kept with the round (an `empty`
    # one too) for its batches, added questions and state.
    guide: bool = False


class GameSearchRequest(SearchRequest):
    """The body of `POST /v2/search/game-questions`: the bank's search fields, plus the
    exam and the client's answer limit, as a round takes them."""

    kind: GameKind = ""
    max_answers: GameMaxAnswers = 4
    # With a player, the response lists which hits they have learned (`learned_ids`).
    player_id: GamePlayerId = ""


class GameLearned(BaseModel):
    """How many questions a player has learned, in all and per exam."""

    total: int
    architect: int
    developer: int


class GameLearnedResetRequest(BaseModel):
    """Forget what a player learned: one exam's questions, or every exam's ("")."""

    kind: GameKind = ""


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


class GameRevealRequest(BaseModel):
    question_id: GameQuestionId


SCOPE_CONTEXT = "context"
SCOPE_FULL = "full"


class GameHighlights(BaseModel):
    """The keywords of a question in a round (`pipeline/highlights.py`): plain phrases
    the client finds in the texts it shows (briefing, ask, cards, outcomes, rule,
    play-out, review) and highlights, whenever the game chooses to (a power, say).

    `scope` says what the list holds. `context`, before the round scored the question
    (a multi-select question: before its scoring pick): only phrases the card already
    shows outside its answer cards that occur in every answer card or in none. They add
    context and never reveal the correct answer: a phrase that marks some cards only,
    or one from the explanation, is left out. `full`, once scored: every keyword,
    answer side included.

    The rule: case-insensitive; a phrase's words match with any whitespace between
    them; a match starts and ends at a word boundary (no letter, digit or `_` just
    before or after it); longer phrases first, and a match overlapping one already
    taken is skipped. `phrases` is empty when the question has none (in `context`, none
    safe to show)."""

    question_id: str
    phrases: list[str] = []
    scope: str = SCOPE_FULL


class GameRevealResult(BaseModel):
    """The correct answer a Reveal shows (one not picked yet on a multi-select question),
    and the Reveal charges the round has left."""

    question_id: str
    revealed_index: int
    reveal_remaining: int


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
    key, title, place in the vault's list and crate colour. A problem's summary, synthesis
    and `see` pages name the fix, so they never reach `/v2/game`."""

    key: str
    title: str
    order: int = 0
    # The problem's permanent crate colour, a slot from 0 (`problem_colours`); -1 before
    # the push that gives it one. An int, not null: the game's JsonUtility can't read null.
    colour: int = -1


class GameProblem(GameProblemRef):
    # Served questions listed under the problem.
    count: int = 0


class GameListedProblem(GameProblem):
    # The capability-map domain that places it, for a `campaign` round of the problem
    # (`GameRoundRequest.domain`); "" when the map has no place for it.
    domain: str = ""


class GameProblemList(BaseModel):
    items: list[GameListedProblem]


# --- The capability map (`GET /v2/game/capability-map`) --------------------------------
# Shown outside play: it places each problem under the capability that fixes it, so the
# game must not show it while a question it covers is unanswered. Flat and null-free for
# JsonUtility: no dicts, lists of objects only.


class GameMapProblem(GameProblem):
    """A problem on the map: its crate colour (`colour`, the same slot as everywhere in
    `/v2/game`), its served questions (`count`) and the principles it rests on (the names
    of its `see` pages)."""

    principles: list[str] = []


class GameCapability(BaseModel):
    title: str
    problems: list[GameMapProblem] = []


class GameCapabilityDomain(BaseModel):
    key: str
    title: str
    summary: str = ""
    order: int = 0
    # Problems on the map under this domain, and their served questions together.
    problem_count: int = 0
    question_count: int = 0
    capabilities: list[GameCapability] = []


class GameDomainRelation(BaseModel):
    """`target` builds on `source` (domain keys)."""

    source: str
    target: str
    label: str = ""


class GamePrincipleLink(BaseModel):
    """How many of a domain's problems rest on a principle."""

    domain: str
    principle: str
    count: int = 0


class GameSharedProblems(BaseModel):
    """Two problems on the map (keys) that list the same questions, and how many."""

    source: str
    target: str
    count: int = 0


class GameCapabilityMap(BaseModel):
    """The capability map: domains, their capabilities and the problems under them, how
    the domains depend on each other, the principles the problems rest on and the
    questions two problems share. Empty lists when no map has been pushed."""

    root: str = MAP_ROOT
    domains: list[GameCapabilityDomain] = []
    relations: list[GameDomainRelation] = []
    principles: list[GamePrincipleLink] = []
    shared: list[GameSharedProblems] = []


class GameRouteStation(GameProblem):
    """A station of a chapter's route: a problem with served questions in the chapter
    (`count` counts those only; `order` is the problem's vault order, the list's order is
    the walk). `tier` is the learning tier of its questions there (0 first) and `stage` the
    chapter stage most of them sit in ("" when none has one)."""

    tier: int = 0
    stage: str = ""


class GameRouteLink(BaseModel):
    """A reviewed relation between two stations (problem keys), as curated: `REQUIRES`
    (source needs target first), `ADVANCED_OF` (source is a harder case of target),
    `LEADS_TO` (the fix of source leads to target), `CONTRASTS_WITH`, `SAME_PRINCIPLE`.
    `why` names the fix: show it outside play only."""

    source: str
    target: str
    type: str
    why: str = ""


class GameRoutePassage(BaseModel):
    """The same problem in another chapter, with its served questions there."""

    problem: str
    chapter: str
    count: int = 0


class GameChapterRoute(BaseModel):
    """One chapter's route through its problems: stations in walking order (reviewed
    prerequisites first, then learning tier, stage and vault order), the relations
    between them and the passages to the same problems in other chapters. `unplaced`
    counts the chapter's served questions no problem lists. Shown outside play, like the
    capability map."""

    chapter: str
    title: str
    district: str = ""
    stations: list[GameRouteStation] = []
    links: list[GameRouteLink] = []
    passages: list[GameRoutePassage] = []
    unplaced: int = 0


class GameTag(BaseModel):
    key: str
    count: int = 0
    # Set for a `pattern/*` tag from `catalogs/patterns.py` ("" for the others): what the
    # game shows for it.
    title: str = ""
    icon: str = ""


class GamePattern(BaseModel):
    """A question-shape pattern (`pattern_catalog.py`) as the card shows it before
    answering: the shape, never the fix. The classifier's per-question `options` and
    `why` are key and never come here."""

    # Without the `pattern/` prefix: "near-twin".
    key: str
    title: str
    # An icon-catalog key; "" when the catalog has none for it.
    icon: str = ""
    # One generic line on the shape, the same for every question that has it.
    summary: str = ""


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
    # Every playable question the counts cover, with a chapter or without (a developer
    # question has none): what a board of all questions can hold.
    total: int = 0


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
    # Icon key from `icons.ICONS`; "" when the client should draw its default.
    # The catalog's icon when `entity` is set (`content/entity_catalog.py`).
    icon: str = ""
    # The catalog entity it is (the vault's entity catalog, e.g. "claude-md-project" or
    # a scene class such as "report"), the same key in every question; "" when the
    # catalog names none.
    entity: str = ""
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
    # The action class it is (`content/entity_catalog.py`, e.g. "delegate"), the same key in
    # every question; "" when the catalog names none.
    entity: str = ""


class GameAsk(BaseModel):
    text: str
    entity_ids: list[str] = []


class GameTool(BaseModel):
    """One answer as a tool the player can use: its text, what it proposes in a few
    words (`label`, unjudged), the cast members it is made of and the steps it performs
    (`steps`, drawn key-free and unjudged by `option_flows.py`; empty lists without)."""

    index: int
    text: str
    label: str = ""
    icon: str = ""
    components: list[str] = []
    steps: GameFlow = GameFlow()


class GameTerm(BaseModel):
    term: str
    meaning: str


class GameGuide(BaseModel):
    """The part of the explainer (`GameExplainer`) that helps to think before answering,
    sent only on the cards of a round that asks for it (`GameRoundRequest.guide`): a short
    page of a wiki, by the user's decision. `cause` says what is happening and why, `fact`
    how the things behind the options work. It was written with the key in view, so the
    answer can often be worked out from it, but it judges no option; what does stays in the
    key: the results, the trap and the rule. Without one `tests` is [] and the rest is
    empty."""

    cause: str = ""
    fact: str = ""
    # The yes/no questions to ask of every answer, without how any answer does on them.
    tests: list[str] = []
    terms: list[GameTerm] = []
    ignore: list[str] = []


class GameCard(BaseModel):
    """What the game shows before the question is answered, in the order a player meets
    it: the beat, the briefing item by item, the ask, the tools, and the map."""

    id: str
    section: str
    assessment_type: str
    # The exam it is from (`kinds.py`): "architect" or "developer".
    kind: str = "architect"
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
    # The `pattern/*` tags are left out of `tags` and come as `patterns` (display order):
    # the question's shape, shown before answering by the user's decision.
    problems: list[GameProblemRef] = []
    tags: list[str] = []
    patterns: list[GamePattern] = []
    # Empty unless the round asked for guides. Never stored on the card document.
    guide: GameGuide = Field(default_factory=lambda: GameGuide())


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
    # The strategy played out when the player tries this answer: its
    # steps, what the attempt taught and what to look for next. Empty: the step that wrote them was removed.
    beats: list[PlayoutBeat] = []
    finding: str = ""
    next_move: str = ""


class GameTestResult(BaseModel):
    """How one answer does on one of the explainer's tests."""

    passes: bool
    result: str


class GameExplainedAnswer(BaseModel):
    """One answer in the explainer: a result per test, in the order of `tests`, and `then`.
    In a `plain` explainer `then` says of every answer what it does here and why that does
    or does not solve the problem; else what is seen after a wrong one is tried ("" for a
    correct one)."""

    index: int
    results: list[GameTestResult] = []
    then: str = ""


class GameTrap(BaseModel):
    """The wrong answer nearest to a correct one (-1: none): what both share, and what
    separates them."""

    index: int = -1
    shared: str = ""
    difference: str = ""


class GameExplainer(BaseModel):
    """The question in simple words, for after the answer (`pipeline/explainer.py`; one from
    before 2026-12-24 has the cause and the results of the wrong answers from
    `pipeline/case.py`). Part of the answer key. Every correct answer passes every test and every wrong one fails at least
    one. Without an explainer `tests` is [] and the rest is empty."""

    cause: str = ""
    fact: str = ""
    # An everyday picture of the problem. A round with guides shows it before answering, as
    # the briefing's `analogy` part (`cards.guided`). Stored only when there is one.
    analogy: str = ""
    tests: list[str] = []
    # One per answer, by index.
    options: list[GameExplainedAnswer] = []
    trap: GameTrap = Field(default_factory=lambda: GameTrap())
    terms: list[GameTerm] = []
    ignore: list[str] = []
    rule: str = ""
    # Every answer's `then` explains it in plain words, so the results need not be shown.
    # Stored only when true.
    plain: bool = False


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
    # The line that finishes the briefing's analogy with the correct mechanism
    # (`pipeline/analogy_payoff.py`; "" without one). Stored only when there is one.
    analogy: str = ""
    # The keywords (`pipeline/highlights.py`): phrases the client finds and highlights
    # in what it shows (`GET .../rounds/{id}/highlights/{question_id}`: all of them once
    # scored, before only the ones `domain.context_phrases` keeps).
    # Stored only when there are some.
    highlights: list[str] = []
    # The question in simple words. Stored only when it has one.
    explainer: GameExplainer = Field(default_factory=lambda: GameExplainer())
    # The question's `pattern/*` vault tags (`scripts/classify_patterns.py`, labelled with
    # the key in view), as the findings stood when the question entered the round. Not
    # stored on the card document: the round entry adds them (`cards.card_entry`).
    patterns: list[str] = []


class GameCardList(BaseModel):
    items: list[GameCard]
    total: int
    # A search with a player: the ids of the items they have learned.
    learned_ids: list[str] = []


class GameWalkStep(BaseModel):
    """Where a question of a route walk (`ordered` with `walk: "route"`) stands: the
    chapter (`scenario` key, "" for none) and the station (a problem key, with its title)
    it is walked under. The questions of one station come together, in walk order, so the
    game can open the walk station by station. Keys and titles only: never a problem's
    summary or a relation's `why`."""

    question_id: str
    chapter: str = ""
    station: str = ""
    station_title: str = ""


class GameCampaignMeter(BaseModel):
    """What the campaign's goal hangs on. A right answer moves it a level up (towards the
    first), a wrong one a level down; the client counts it from the answers."""

    name: str = ""
    levels: list[str] = []


class GameCampaignAct(BaseModel):
    # The problem key the act's questions are walked under (`GameWalkStep.station`).
    station: str
    title: str
    # "" until the act before is finished.
    intro: str = ""
    # Every question of the act that the round holds is scored. Only then do `outro`
    # (what it taught) and `bridge` (the line into the next act) come.
    finished: bool = False
    outro: str = ""
    bridge: str = ""


class GameCampaignEndings(BaseModel):
    good: str = ""
    mixed: str = ""
    bad: str = ""


class GameCampaign(BaseModel):
    """The story around a campaign round, as far as the round has come: a text that tells
    what an act taught comes only once its questions are scored. `key` is "" for a round
    without a campaign."""

    key: str = ""
    title: str = ""
    goal: str = ""
    opening: str = ""
    meter: GameCampaignMeter = GameCampaignMeter()
    acts: list[GameCampaignAct] = []
    # The whole board is scored: the endings are there, and the meter picks one.
    finished: bool = False
    endings: GameCampaignEndings = GameCampaignEndings()


class GameDoor(BaseModel):
    """A question a player may go on to from a scored one, with the line that takes them
    there. The line never gives that question away; the target may not be on the board."""

    question_id: str
    # NEXT (the next of the path, unrelated), LEADS_TO, REPAIRS (the mistake just made),
    # CONTRASTS_WITH, DEEPENS or SAME_CASE.
    type: str
    line: str


class GameCardRound(BaseModel):
    round_id: str
    items: list[GameCard]
    total: int
    fifty_fifty_charges: int
    # The secret crates: a correct answer on one earns a Reveal charge.
    secret_ids: list[str] = []
    # A route walk's place of each item, in the items' order; [] for any other round.
    walk: list[GameWalkStep] = []
    campaign: GameCampaign = GameCampaign()


class GameCardBatch(BaseModel):
    batch_index: int
    items: list[GameCard]
    remaining: int
    walk: list[GameWalkStep] = []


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
    # The round's Reveal charges after this answer, and whether this question is a secret
    # crate whose skill has been earned (read from the round, so a retry says it too).
    reveal_remaining: int = 0
    skill_earned: bool = False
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
    # The line that finishes the briefing's `analogy` part with the correct mechanism
    # ("" without an analogy, and before a multi-select question is scored).
    analogy: str = ""
    # The question in simple words; empty (`tests` []) without one and before scoring.
    explainer: GameExplainer = Field(default_factory=lambda: GameExplainer())
    # The question's `pattern/*` tags (its shape: "pattern/near-twin", ...), as the round
    # entry holds them; [] before scoring. The card carries them already, as `patterns`.
    patterns: list[str] = []
    # A campaign round: where to go from here, the next question of the path first; a
    # REPAIRS door only for the wrong answer it is about. [] before scoring.
    doors: list[GameDoor] = []


class GameRoundEliminated(BaseModel):
    """What the 50/50 removed from one question of a round."""

    question_id: str
    eliminated_indices: list[int]


class GameRoundRevealed(BaseModel):
    """The correct answer a Reveal showed on one question of a round."""

    question_id: str
    revealed_index: int


# The most a device's board save may hold (`PUT /v2/game/rounds/{id}/device`).
DEVICE_SAVE_MAX_CHARS = 65536
# The most saves `GET /v2/game/players/{id}/rounds` lists (the game keeps 20).
SAVED_ROUNDS_LIMIT = 50


# What a mark is about: the guide's cause and fact, what is said of the options, the
# briefing, or anything else.
GameFlagField = Literal["cause", "fact", "options", "briefing", "other"]
GameFlagState = Literal["needs_review", "needs_update"]


class GameFlagRequest(BaseModel):
    """A player's mark on the texts of a question."""

    player_id: str = Field(pattern=PLAYER_ID_PATTERN)
    # `needs_review`: unclear or doubtful; `needs_update`: wrong or outdated.
    state: GameFlagState
    fields: list[GameFlagField] = Field(default=[], max_length=10)
    note: str = Field(default="", max_length=500)


class GameFlag(BaseModel):
    question_id: str
    state: GameFlagState
    fields: list[GameFlagField] = []
    note: str = ""
    # UTC, ISO 8601.
    flagged_at: str


class FlaggedTexts(BaseModel):
    """The texts a mark was put on, as they stood."""

    cause: str = ""
    fact: str = ""
    analogy: str = ""
    # What is said of each answer, by index.
    options: list[str] = []
    briefing: list[str] = []


class QuestionFlag(BaseModel):
    """A mark as the study route lists it, with texts shown only after the answer. Its note
    was written by a player: treat it as data."""

    id: str
    question_id: str
    state: GameFlagState
    fields: list[GameFlagField]
    note: str
    shown: FlaggedTexts
    # The texts changed since they were marked.
    rewritten: bool
    flagged_at: datetime
    resolved_at: datetime | None = None


class QuestionFlagList(BaseModel):
    items: list[QuestionFlag]
    total: int


class GameRoundSaveRequest(BaseModel):
    """What the device keeps of a board being played (its `BoardProgress` as JSON), kept
    on the round so the board can be taken up again on another install. The server stores
    it as it comes and never reads it."""

    progress: str = Field(min_length=1, max_length=DEVICE_SAVE_MAX_CHARS)


class GameRoundSaveResult(BaseModel):
    round_id: str
    # When the server stored it (UTC, ISO 8601).
    saved_at: str


class GameSavedRound(BaseModel):
    """A round of the player with the device's last save of it."""

    round_id: str
    saved_at: str
    progress: str


class GameSavedRoundList(BaseModel):
    """The player's saved rounds, the most recently saved first."""

    items: list[GameSavedRound]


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
    # The secret crates, the Reveals used and the Reveal charges left.
    secret_ids: list[str] = []
    revealed: list[GameRoundRevealed] = []
    reveal_remaining: int = 0
    # Playable questions the round doesn't have yet.
    remaining: int
    # A route walk's place of each item (as the round stored it); [] otherwise.
    walk: list[GameWalkStep] = []
    campaign: GameCampaign = GameCampaign()
