"""The repositories one pipeline run reads and writes, as one value (`Stores`)."""

from typing import NamedTuple

from claude_exam.api import collections
from claude_exam.api.pipeline.records import (
    DecompositionRepository,
    GameQuestionRepository,
    ObjectivesRepository,
    StoryRepository,
)
from claude_exam.api.pipeline.records_service import QuestionRecords
from claude_exam.api.questions.repository import QuestionRepository


class Stores(NamedTuple):
    """The question bank and the records derived from it."""

    examination: QuestionRepository
    objectives: ObjectivesRepository
    story: StoryRepository
    decomposition: DecompositionRepository
    # `game_question`, the composed documents the game serves (`compose.py`).
    game_question: GameQuestionRepository

    @classmethod
    def from_db(cls, db) -> "Stores":
        """Every repository, over the collections of `db`."""
        return cls(
            QuestionRepository(db[collections.EXAMINATION]),
            ObjectivesRepository(db[collections.OBJECTIVES]),
            StoryRepository(db[collections.STORY]),
            DecompositionRepository(db[collections.DECOMPOSITION]),
            GameQuestionRepository(db[collections.GAME_QUESTION]),
        )

    @property
    def records(self) -> QuestionRecords:
        return QuestionRecords(self.objectives, self.story, self.decomposition, self.game_question)
