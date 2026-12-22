"""A question as one step of a story: its inputs and outputs (`pipeline/case.py`)."""

from datetime import datetime

from pydantic import BaseModel

from claude_exam.api.llm.types import CallMeta


class WrongOutcomeReply(BaseModel):
    # The wrong answer's letter, as the prompt lists it.
    answer: str
    then: str


class CaseReply(BaseModel):
    """What the model answers."""

    starts_from: str
    symptom: str
    cause: str
    fixed: str
    # "" when no problem follows from the fix.
    leaves_open: str
    if_wrong: list[WrongOutcomeReply]


class WrongOutcome(BaseModel):
    """What is seen after the wrong answer `index` is tried."""

    index: int
    then: str


class QuestionCase(BaseModel):
    """Record stored in `question_case`, keyed by the examination `_id` (as a string).
    It names the fix: part of the answer key, never sent before the question is scored."""

    question_id: str
    # `scenario_catalog.text_hash` of the question the record was written for.
    text_hash: str
    starts_from: str
    symptom: str
    cause: str
    fixed: str
    leaves_open: str = ""
    if_wrong: list[WrongOutcome]
    input_key: str | None = None
    ica: CallMeta
    created_at: datetime
    updated_at: datetime
