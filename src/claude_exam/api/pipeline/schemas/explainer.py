"""A question explained in simple words, before and after it is answered
(`pipeline/steps/explainer.py`), and the grade of that text (`steps/grade.py`)."""

from datetime import datetime

from pydantic import BaseModel

from claude_exam.api.llm.types import CallMeta


class TestResult(BaseModel):
    """How one answer does on one test: whether it passes, and what is seen."""

    __test__ = False  # not a pytest class

    passes: bool
    result: str


class Term(BaseModel):
    term: str
    meaning: str


class OptionResultsReply(BaseModel):
    # The answer's letter, as the prompt lists it.
    answer: str
    # One per test, in the order of `tests`.
    results: list[TestResult]
    # What the option does here, and why that does or does not remove the cause.
    why: str


class TrapReply(BaseModel):
    answer: str
    shared: str
    difference: str


class ExplainerReply(BaseModel):
    """What the model answers."""

    # What is happening, where the problem is, and what is wanted (before answering).
    problem: str
    # How the feature works, and what each setting, command or file of the options does
    # (before answering).
    fact: str
    # An everyday picture of the problem, without a way out (before answering).
    analogy: str
    tests: list[str]
    options: list[OptionResultsReply]
    trap: TrapReply
    terms: list[Term]
    ignore: list[str]
    rule: str


class OptionResults(BaseModel):
    """The results of the answer `index`, one per test, and what it does in plain words
    ("" on records from before 2026-12-24)."""

    index: int
    results: list[TestResult]
    why: str = ""


class Trap(BaseModel):
    """The wrong answer nearest to a correct one: what both share, and what separates them."""

    index: int
    shared: str
    difference: str


class GradeVerdict(BaseModel):
    """Whether the texts pass one check of `grade.CHECKS`, and what is wrong if not."""

    check: str
    passes: bool
    reason: str


class GradeReply(BaseModel):
    """What the grader answers: one verdict per check."""

    verdicts: list[GradeVerdict]


class ExplainerGrade(BaseModel):
    """The grade of an explainer (`steps/grade.py`). Not passed: a person should read it."""

    passed: bool
    verdicts: list[GradeVerdict]
    input_key: str | None = None
    ica: CallMeta


class QuestionExplainer(BaseModel):
    """Record stored in `question_explainer`, keyed by the examination `_id` (as a
    string). Part of the answer key: before the question is scored only `problem`, `fact`,
    `analogy`, `tests`, `terms` and `ignore` may be sent, to a round that asks for guides."""

    question_id: str
    # `scenarios.text_hash` of the question the record was written for.
    text_hash: str
    # "" on records from before 2026-12-24, which show the case's cause instead.
    problem: str = ""
    fact: str = ""
    # "" on records from before it was a field of its own (2026-12-24).
    analogy: str = ""
    # A record can hold `analogy` alone (copied from the removed analogy step): then
    # `tests` and `options` are empty and `trap`, `ica` None.
    tests: list[str] = []
    options: list[OptionResults] = []
    trap: Trap | None = None
    terms: list[Term] = []
    ignore: list[str] = []
    rule: str = ""
    input_key: str | None = None
    ica: CallMeta | None = None
    grade: ExplainerGrade | None = None
    created_at: datetime
    updated_at: datetime
