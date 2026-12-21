"""What the vault's improvement passes found (`findings/`)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

# The capability map's root when it names none (the vault's, the export's and the game's).
MAP_ROOT = "Claude"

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


class PushedCapability(BaseModel):
    title: str
    # Problem keys; a problem the vault has not pushed before may be named by its title,
    # which the push resolves to the key it gives it.
    problems: list[str]


class PushedDomain(BaseModel):
    key: str
    title: str
    summary: str = ""
    capabilities: list[PushedCapability]


class PushedRelation(BaseModel):
    """`target` builds on `source` (a domain key each)."""

    source: str
    target: str
    label: str = ""


class PushedCapabilityMap(BaseModel):
    """The vault's capability map (`Wiki/capability_map.json`): the domains, their
    capabilities with the problems placed under each, and how the domains depend on each
    other. Counts, colours, principles and shared questions are derived when it is read."""

    root: str = MAP_ROOT
    domains: list[PushedDomain]
    relations: list[PushedRelation] = []


EntityKind = Literal["claude", "scene", "action"]


class CatalogEntity(BaseModel):
    """One entity of the vault's entity catalog (`Wiki/entities.json`).

    `claude`: a Claude, Claude API, Claude Code, Agent SDK or MCP thing, drawn with
    `icons[0]` in every question. `scene`: a generic scenario class (a report, a ticket,
    a customer); its `icons` are tried in order, so in a card it gives way to an icon a
    Claude entity holds. `action`: a verb class for the scenario's events."""

    key: str
    name: str
    kind: EntityKind
    # The decomposition type it usually has (`DecompEntityType`; "" for an action).
    type: str = ""
    icons: list[str]
    # Every other name it goes by, matched whole after `text.normalize`.
    aliases: list[str] = []
    summary: str = ""


class EntityCatalog(BaseModel):
    """The vault's entity catalog, whole (`entity_catalog`, one document)."""

    entities: list[CatalogEntity] = []


class EntityLink(BaseModel):
    """A question's cast member (`e*`) or event (`ev*`) linked to a catalog entity.
    `name` is the decomposition name the link was made for: a link whose ref now names
    something else (the question was decomposed again) is ignored."""

    ref: str
    name: str
    key: str


class PushedLinkedQuestion(BaseModel):
    question_id: str
    entities: list[EntityLink]


# The types of a curated relation (`Wiki/relations.json`), by side. Between problem hubs:
# REQUIRES (the source needs the target understood first), CONTRASTS_WITH (the same
# symptom, a different fix; symmetric), SAME_PRINCIPLE (one rule fixes both; symmetric),
# LEADS_TO (the source's fix opens the target's problem), ADVANCED_OF (the source is the
# harder case of the target). Between learning objectives: REQUIRES only.
HubRelationType = Literal["REQUIRES", "CONTRASTS_WITH", "SAME_PRINCIPLE", "LEADS_TO", "ADVANCED_OF"]
ObjectiveRelationType = Literal["REQUIRES"]
SYMMETRIC_RELATIONS = ("CONTRASTS_WITH", "SAME_PRINCIPLE")
# Acyclic types: their edges, per side, form no cycle (a learning order).
ORDERED_RELATIONS = ("REQUIRES", "ADVANCED_OF")
RelationStatus = Literal["proposed", "reviewed"]


class KnowledgeEdge(BaseModel):
    """One curated relation: `source` → `target` (problem keys, or objective keys).
    `why` names the fix, so like a hub's synthesis it never reaches a card before the
    question is answered. `evidence`: question ids of the two ends that show it.
    Only `reviewed` edges reach the game."""

    source: str
    target: str
    type: str
    why: str
    evidence: list[str] = []
    status: RelationStatus = "proposed"


class KnowledgeRelations(BaseModel):
    """The vault's curated relations, whole (`knowledge_relations`, one document)."""

    hubs: list[KnowledgeEdge] = []
    objectives: list[KnowledgeEdge] = []


class VaultIteration(BaseModel):
    """One improvement pass of the vault, whole: every question note it names and every
    problem (a stored problem the pass does not list is deleted). `capability_map` None
    leaves the stored map as it is; so does `entity_catalog` None for the catalog, and
    `entity_links` None for every question's links (a list replaces them all: a
    question it does not name has none)."""

    questions: list[PushedQuestion]
    problems: list[PushedProblem]
    capability_map: PushedCapabilityMap | None = None
    entity_catalog: EntityCatalog | None = None
    entity_links: list[PushedLinkedQuestion] | None = None
    # None leaves the stored relations as they are (`relations` replaces them whole).
    relations: KnowledgeRelations | None = None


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
    # Problems given a crate colour for the first time (a dry run: would be given).
    colours_assigned: int = 0
    # Every pushed problem's key, by title (new ones included).
    keys: dict[str, str]
    # What the push did to the capability map ("none": the pass carries no map).
    capability_map: Literal["added", "changed", "unchanged", "none"] = "none"
    # Titles of pushed problems the map places under no capability (listed, not refused).
    unmapped: list[str] = []
    # A pass without a map: keys the stored map still places that this pass does not push
    # (the map is stale until a pass carries one again; the game leaves them out).
    map_stale: list[str] = []
    # What the push did to the entity catalog ("none": the pass carries no catalog).
    entity_catalog: Literal["added", "changed", "unchanged", "none"] = "none"
    # Questions whose entity links changed (a dry run: would change).
    entity_links_changed: int = 0
    # What the push did to the curated relations ("none": the pass carries none).
    relations: Literal["added", "changed", "unchanged", "none"] = "none"
    # A pass without relations: stored hub relations naming a key this pass does not
    # push (stale until a pass carries the relations again; the graph leaves them out).
    relations_stale: list[str] = []
