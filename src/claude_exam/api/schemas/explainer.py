"""A question explained in simple words after it is answered (`pipeline/explainer.py`)."""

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


class TrapReply(BaseModel):
    answer: str
    shared: str
    difference: str


class ExplainerReply(BaseModel):
    """What the model answers."""

    # "" when the question can be solved from what it says.
    fact: str
    tests: list[str]
    options: list[OptionResultsReply]
    trap: TrapReply
    terms: list[Term]
    ignore: list[str]
    rule: str


class OptionResults(BaseModel):
    """The results of the answer `index`, one per test."""

    index: int
    results: list[TestResult]


class Trap(BaseModel):
    """The wrong answer nearest to a correct one: what both share, and what separates them."""

    index: int
    shared: str
    difference: str


class QuestionExplainer(BaseModel):
    """Record stored in `question_explainer`, keyed by the examination `_id` (as a
    string). Part of the answer key, never sent before the question is scored."""

    question_id: str
    # `scenario_catalog.text_hash` of the question the record was written for.
    text_hash: str
    fact: str = ""
    tests: list[str]
    options: list[OptionResults]
    trap: Trap
    terms: list[Term] = []
    ignore: list[str] = []
    rule: str
    input_key: str | None = None
    ica: CallMeta
    created_at: datetime
    updated_at: datetime
