"""What the vault's improvement passes found (`findings/`)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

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
    # Problems given a crate colour for the first time (a dry run: would be given).
    colours_assigned: int = 0
    # Every pushed problem's key, by title (new ones included).
    keys: dict[str, str]
