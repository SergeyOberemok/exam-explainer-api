"""The learning-objective and story records of a question."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from claude_exam.api.llm.types import CallMeta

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
    # the model for a question without a paragraph. "map": a chapter placed by the
    # question's hub and its capability-map domain (`scenario_catalog.domain_chapter`).
    # "none": a kind without chapters (`kinds.py`), placed by stage alone (`scenario` is "").
    scenario_origin: Literal["text", "model", "map", "none"] = "text"
    stage: str
    # Position inside the stage, lowest first.
    order: int
    # Shown before the question: hand-written in a seed record, else written by the
    # key-free beat step (`beat.py`); "" until then (writing the story clears it).
    beat: str = ""
    # Shown after a correct / wrong answer; written by the story step, switched off and
    # pruned since 2026-12-20 ("" then).
    win: str = ""
    fail: str = ""
    # "frame": created by the frame step (`frame.py`) for a question without a record.
    origin: Literal["seed", "ica", "frame"]
    # `step_key.py`: what a model-written record was written from (None for a seed).
    input_key: str | None = None
    # None for a seed record.
    ica: CallMeta | None = None
    # The beat step's call and input key (None for a seed beat and before it ran).
    beat_ica: CallMeta | None = None
    beat_input_key: str | None = None
    # The frame step's call and input key (`frame.py`: the beat and, for a new record,
    # the stage), None before it ran.
    frame_ica: CallMeta | None = None
    frame_input_key: str | None = None
    created_at: datetime
    updated_at: datetime
