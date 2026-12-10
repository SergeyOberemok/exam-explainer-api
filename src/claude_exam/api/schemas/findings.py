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


class VaultIteration(BaseModel):
    """One improvement pass of the vault, whole: every question note it names and every
    problem (a stored problem the pass does not list is deleted). `capability_map` None
    leaves the stored map as it is."""

    questions: list[PushedQuestion]
    problems: list[PushedProblem]
    capability_map: PushedCapabilityMap | None = None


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
