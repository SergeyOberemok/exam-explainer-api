"""Pipeline jobs, backfills and the questions held for manual processing."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class BackfillStarted(BaseModel):
    """Result of starting a backfill (any job mode, `PipelineService.backfill`): the job
    and how many questions it takes; `job_id` is None when nothing needs it."""

    job_id: str | None = None
    total: int


# Job modes (`stages.STAGES` lists the steps of each):
# "full": everything the game needs for a question, in the order objectives -> story ->
# decompose -> entities -> background -> background_check -> analogy -> analogy_payoff -> briefing -> beat -> flow -> option_flows ->
# resolve -> playout -> highlights -> compose
# (the `game_question` document the game serves, `compose.py`). This is what an import
# starts. With `only_missing` each step is skipped where its result is current, so the
# same job resumes a broken one.
# "decompose": the decomposition and what is built on it (entities, background,
# briefing, flow, answer steps, resolution, play-out). Icons are no step: compose draws
# them from the vault's entity catalog (`entity_catalog.py`).
# "flow", "resolve": one step of those (the flow also redoes its resolution).
# "playout": the play-out of the strategies, then the game document.
# "option_flows": the step diagram of each answer, then the game document.
# "entities": the visual entities (no model call, `entities.py`), then the game document.
# "briefing": the semantic parts (no model call, `briefing.py`), then the game document.
# "background_check": the check of the stored background against the explanation
# (`background_check.py`), then the analogy, the briefing and the game document.
# "analogy": the analogy (key-free) and its payoff, the briefing, the game document.
# "highlights": the keywords (`highlights.py`), then the game document.
# "case": each question's inputs and outputs (`case.py`), for the question links.
# "explainer": each question in simple words, after the answer (`explainer.py`), then
# the game document.
# "compose": only the game document, from the stored records.
# "objectives", "story": tag questions with learning objectives, or place them in their
# chapter's stages; each writes its own collection and needs its catalog first.
JobMode = Literal[
    "full",
    "objectives",
    "story",
    "beat",
    "frame",
    "decompose",
    "flow",
    "resolve",
    "playout",
    "option_flows",
    "briefing",
    "background",
    "background_check",
    "analogy",
    "entities",
    "highlights",
    "case",
    "explainer",
    "compose",
]
# Which step a per-question job error comes from.
JobStage = Literal[
    "objectives",
    "story",
    "beat",
    "frame",
    "decompose",
    "entities",
    "background",
    "background_check",
    "analogy",
    "analogy_payoff",
    "briefing",
    "flow",
    "resolve",
    "playout",
    "option_flows",
    "highlights",
    "case",
    "explainer",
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
    # Questions whose earlier steps were stored but whose icon step failed (jobs from
    # before the icon step was removed).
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
