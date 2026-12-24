"""What the vault MCP tools return: typed, so each tool also sends structured content."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from claude_exam.rag.search import Hit


class IndexInfo(BaseModel):
    pending: str = Field(description='What the index still lacks from the vault; "" when it is current.')
    changed: int = Field(description="Vault files changed or new since the last index.")
    removed: int = Field(description="Indexed files no longer in the vault.")
    synced: bool = Field(default=False, description="This call brought the index up to date first.")


class HitOut(BaseModel):
    note_id: str = Field(description="A question's id, else the page's vault path.")
    path: str = Field(description="Vault path; pass it to get_note.")
    title: str
    kind: str = Field(
        description="question, objective, chapter, problem, story, synthesis, overview, index or page."
    )
    section: str
    chunk_id: str
    score: float = Field(description="Comparable only within one search mode.")
    text: str = Field(description="A snippet of the matching chunk (or all of it).")
    chapter: str = ""
    objectives: list[str] = []
    option: str = Field(default="", description="The answer letter of an option chunk.")
    is_correct: bool = False
    matches: int = Field(default=1, description="Chunks of this note among the results.")

    @classmethod
    def of(cls, hit: Hit) -> "HitOut":
        return cls(**hit.as_dict())


class SearchResult(BaseModel):
    hits: list[HitOut]
    mode_used: str = Field(description="hybrid, vector or text (after any fallback).")
    index: IndexInfo
    warnings: list[str] = []


class SimilarResult(BaseModel):
    hits: list[HitOut]
    index: IndexInfo
    warnings: list[str] = []


class GroupOut(BaseModel):
    size: int
    cohesion: float = Field(description="Mean similarity between the members.")
    members: list[HitOut] = Field(
        description="The member closest to the others first; score is its mean similarity to them."
    )


class GroupsResult(BaseModel):
    groups: list[GroupOut]
    stats: dict[str, float] = Field(
        description="Pairwise similarity percentiles, items and the threshold used."
    )
    index: IndexInfo
    warnings: list[str] = []


class NearOut(BaseModel):
    group: str
    score: float = Field(description="Cosine similarity to the group's centroid.")


class DistanceGroupOut(BaseModel):
    group: str
    size: int
    cohesion: float | None = Field(description="Mean similarity between its items; null for a single item.")
    nearest: list[NearOut] = Field(description="The other groups nearest its centroid.")


class MisfitOut(BaseModel):
    item: str = Field(description="A question's note id, or a hub title (domain, capability).")
    title: str
    path: str
    group: str
    own: float = Field(description="Similarity to its own group, itself left out.")
    best: NearOut = Field(description="The nearest group it is not in.")
    margin: float = Field(description="best - own: how much nearer the other group is.")


class PairOut(BaseModel):
    a: str
    b: str
    score: float = Field(description="Centroid similarity: merge or contrast candidates.")
    shared: list[str] = Field(description="Items in both groups.")


class PlacementOut(BaseModel):
    item: str
    title: str
    path: str
    nearest: list[NearOut]
    no_close_group: bool = Field(
        description="Even the best score is below what members usually score against "
        "their own group (own_p10): its right group may not exist."
    )


class DistancesResult(BaseModel):
    by: str
    groups: list[DistanceGroupOut] = Field(description="Tightest first.")
    misfits: list[MisfitOut] = Field(description="Largest margin first; read before moving.")
    pairs: list[PairOut] = Field(description="Closest group pairs first.")
    placements: list[PlacementOut] = Field(
        description="Ungrouped items (for domain/capability: hubs the map does not place)."
    )
    stats: dict[str, Any] = Field(
        description="Counts, own_p10 / own_median (members against their own group), "
        "pair_mean / pair_p95 (between group centroids)."
    )
    index: IndexInfo
    warnings: list[str] = []


class NoteOut(BaseModel):
    path: str
    note_id: str
    kind: str
    title: str
    frontmatter: dict[str, Any] = Field(description="Properties, with wikilinks as plain names.")
    headings: list[str] = Field(description="Every heading of the note, in order.")
    markdown: str = Field(description="The note's body (or only the asked sections) without the frontmatter.")


class RawOut(BaseModel):
    id: str
    path: str = Field(description="Vault path of the export.")
    keys: list[str] = Field(description="Every top-level field of the export.")
    data: dict[str, Any] = Field(description="The export, or only the asked fields.")


class ChapterOut(BaseModel):
    key: str = ""
    title: str
    district: str = ""
    intro: str = ""
    questions: int = 0
    by_stage: dict[str, int] = {}


class ObjectiveOut(BaseModel):
    key: str = ""
    title: str
    section: str = ""
    statement: str = ""
    questions: int = 0


class CatalogOut(BaseModel):
    company: str = ""
    company_intro: str = ""
    stages: list[dict[str, str]] = Field(
        default=[], description="The five stages every chapter has, in play order."
    )
    chapters: list[ChapterOut] = Field(
        description="The story's chapters (exam scenarios) in play order; `title` is the chapter filter."
    )
    objectives: list[ObjectiveOut] = Field(
        description="Learning objectives; `title` is the objective filter."
    )
    categories: dict[str, int] = Field(description="Question notes per category folder.")
    questions: int


class IndexStatus(BaseModel):
    vault: str
    index: str
    meta: dict[str, str]
    pending: str
    settings: dict[str, Any]
    files: int
    chunks: int
    by_kind: dict[str, int]
    by_section_kind: dict[str, int]
    changed_since: list[str]
    removed_since: list[str]
    writes: bool = Field(description="This server may update the index and notes.")


class ReindexResult(BaseModel):
    files_seen: int
    files_changed: list[str]
    files_removed: list[str]
    chunks_total: int
    chunks_embedded: int
    chunks_reused: int
    chunks_deleted: int
    rebuilt: str
    dry_run: bool
    seconds: float
    warnings: list[str]
    changed: bool


class GraphRelationOut(BaseModel):
    type: str = Field(description="REQUIRES, CONTRASTS_WITH, SAME_PRINCIPLE, LEADS_TO or ADVANCED_OF.")
    direction: Literal["out", "in"] = Field(
        description="out: this node is the source (it REQUIRES / LEADS_TO / is ADVANCED_OF the other); "
        "in: the other is. CONTRASTS_WITH and SAME_PRINCIPLE read the same both ways."
    )
    other: str = Field(description="The other end's key.")
    other_title: str
    why: str
    status: str = Field(description="proposed (from ICA, not reviewed yet) or reviewed.")
    evidence: list[str] = Field(default=[], description="Question ids showing it.")


class GraphNeighbourOut(BaseModel):
    key: str
    title: str
    score: float
    confusions: int = Field(
        description="Wrong answers in one hub that would be right for an objective of the other."
    )
    shared_objectives: list[str] = []
    related: bool = Field(description="A curated relation already joins the two.")


class GraphNodeOut(BaseModel):
    kind: Literal["hub", "objective"]
    key: str
    title: str
    questions: int = 0
    tier: int | None = Field(
        default=None,
        description="Objective learning tier from REQUIRES (0 needs nothing); a hub's is its questions' median.",
    )
    relations: list[GraphRelationOut] = []
    neighbours: list[GraphNeighbourOut] = Field(
        default=[], description="A hub's nearest other hubs by the bank's own signals (relation candidates)."
    )
    chapters: dict[str, int] = Field(default={}, description="Questions of this node per chapter key.")
    routes: list["GraphRoutePlaceOut"] = Field(
        default=[],
        description="A hub's place on each chapter route it is a station of (reviewed relations unless reviewed_only is false).",
    )


class QuestionLinkOut(BaseModel):
    direction: Literal["out", "in"] = Field(
        description="out: the player goes from this question to the other; in: comes from it."
    )
    type: str = Field(
        description="LEADS_TO, REPAIRS, CONTRASTS_WITH, DEEPENS, SAME_CASE, or NEXT (the path's next question, unrelated)."
    )
    other: str = Field(description="The other question's id.")
    other_title: str
    answer: str | None = Field(
        default=None, description="REPAIRS: the source's wrong answer it follows from."
    )
    line: str = Field(description="What the player reads on the way, before answering the target.")
    why: str = Field(default="", description="Why the two are linked (ICA; names the fixes).")
    audit: str = Field(
        default="",
        description="The blind second opinion: AGREE, or how it differed; empty when never judged.",
    )
    audit_reason: str = ""
    served: bool = Field(description="The game offers it as a door (a campaign holds it).")


class CampaignPlaceOut(BaseModel):
    campaign: str
    domain: str
    act: str
    position: int = Field(description="1-based place on the campaign's path.")
    of: int
    previous: str = Field(default="", description="The question played just before (id).")
    next: str = Field(default="", description="The question played just after (id).")


class GraphQuestionOut(BaseModel):
    kind: Literal["question"] = "question"
    id: str
    title: str
    problems: list[str] = Field(default=[], description="Its problem hubs (keys).")
    case: dict = Field(
        default={},
        description="Its inputs and outputs: starts_from, symptom, cause, fixed, leaves_open, if_wrong.",
    )
    explainer: dict = Field(
        default={},
        description="The question in simple words, {} when not written: fact, tests, options, trap, terms, ignore, rule.",
    )
    links: list[QuestionLinkOut] = Field(
        default=[], description="Links kept, out first, the path's next question at the top."
    )
    dropped: list[QuestionLinkOut] = Field(
        default=[], description="Links ICA proposed and the audit rejected."
    )
    campaigns: list[CampaignPlaceOut] = []


class GraphFindingOut(BaseModel):
    level: Literal["fault", "warn"] = Field(
        description="fault: must be fixed before the game uses it; warn: for the review."
    )
    code: str = Field(
        description="UNKNOWN_KEY, CYCLE, EVIDENCE_OUTSIDE, TIERS_DISAGREE, MULTI_TYPE_PAIR, "
        "ADVANCED_REQUIRES_CLASH, TIER_INVERTED, NO_SIGNAL, REDUNDANT_REQUIRES, HUB_WITHOUT_RELATION "
        "or PROPOSED_LEFT (knowledge/checks.py)."
    )
    message: str


class GraphSummaryOut(BaseModel):
    relations: dict[str, int] = Field(description='Curated relations by "<side> <type> <status>".')
    question_links: dict[str, int] = Field(
        default={}, description="Links between questions by type; `dropped` counts those the audit rejected."
    )
    campaigns: dict[str, int] = Field(default={}, description="Campaign title -> questions on its path.")
    objective_tiers: list[list[str]] = Field(
        default=[], description="Objective keys per REQUIRES tier, 0 first."
    )
    cycles: list[str] = Field(default=[], description="REQUIRES / ADVANCED_OF cycles (must be none).")
    hubs_without_relation: list[str] = []
    unrelated_pairs: int = Field(default=0, description="Hub pairs ICA judged unrelated (not asked again).")
    findings: list[GraphFindingOut] = Field(
        default=[], description="Consistency of the relations against the graph."
    )


class RouteStationOut(BaseModel):
    key: str = Field(description="The problem hub's key.")
    title: str
    count: int = Field(description="Its questions in this chapter.")
    tier: int = Field(description="Low median learning tier of those questions (0 needs nothing first).")
    stage: str = Field(description="Low median stage of those questions; empty when none has one.")
    also_in: dict[str, int] = Field(
        default={}, description="Other chapters holding this hub, with its questions there (passages)."
    )


class RouteLinkOut(BaseModel):
    source: str
    target: str
    type: str = Field(
        description="REQUIRES, ADVANCED_OF, LEADS_TO (these order the walk), CONTRASTS_WITH or SAME_PRINCIPLE."
    )
    why: str
    status: str = Field(description="reviewed, or proposed (only with reviewed_only false).")


class RouteOut(BaseModel):
    chapter: str
    title: str
    district: str = ""
    reviewed_only: bool = Field(
        description="True: the route the game serves; false: a preview with the proposed relations."
    )
    stations: list[RouteStationOut] = Field(default=[], description="The chapter's hubs in walking order.")
    links: list[RouteLinkOut] = Field(default=[], description="Relations whose two ends are both stations.")
    unplaced: int = Field(default=0, description="Questions of the chapter in no hub.")


class RouteBriefOut(BaseModel):
    chapter: str
    title: str
    stations: int
    links: int
    unplaced: int
    first: list[str] = Field(default=[], description="The first stations of the walk (keys).")


class RoutesSummaryOut(BaseModel):
    reviewed_only: bool
    chapters: list[RouteBriefOut] = []
    thin: list[str] = Field(default=[], description="Chapters with one station or none.")
    hubs_on_no_route: list[str] = []
    shared_hubs: int = Field(default=0, description="Hubs that are stations in 2+ chapters.")


class GraphRoutePlaceOut(BaseModel):
    chapter: str
    position: int = Field(description="1-based place of the hub in the chapter's walk.")
    of: int = Field(description="Stations on that route.")
    previous: str = Field(default="", description="The station walked just before (key).")
    next: str = Field(default="", description="The station walked just after (key).")


GraphNodeOut.model_rebuild()
