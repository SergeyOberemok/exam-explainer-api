"""Reading what the pipeline stored for one question, across its record repositories
(`records.py`). The steps write through their own `*_and_store` functions; this is what
the job (`batch`), the examination routes and the evaluation page read back.
"""

from pydantic import ValidationError

from claude_exam.api.pipeline.errors import MissingInput
from claude_exam.api.pipeline.keys import Records
from claude_exam.api.pipeline.records import (
    DecompositionRepository,
    GameQuestionRepository,
    ObjectivesRepository,
    StoryRepository,
)
from claude_exam.api.schemas.decomposition import DecompositionRecord


class QuestionRecords:
    """The record repositories of one database (`Stores.records`)."""

    def __init__(
        self,
        objectives: ObjectivesRepository,
        story: StoryRepository,
        decomposition: DecompositionRepository,
        game_question: GameQuestionRepository,
    ) -> None:
        self.objectives = objectives
        self.story = story
        self.decomposition = decomposition
        self.game_question = game_question

    async def load(self, question_id: str) -> Records:
        """The question's stored records (None where it has none)."""

        return Records(
            objectives=await self.objectives.get(question_id),
            story=await self.story.get(question_id),
            decomposition=await self.decomposition.get(question_id),
            game_question=await self.game_question.get(question_id),
        )

    async def decomposition_record(self, question_id: str) -> DecompositionRecord:
        """The stored decomposition, flow and resolution; `MissingInput` (404) when there
        is none, or only one of an older shape (outdated anyway)."""
        record = await self.decomposition.get(question_id)
        if record is None:
            raise MissingInput("question has no decomposition")
        try:
            return DecompositionRecord(**record)
        except ValidationError as exc:
            raise MissingInput(
                "the stored decomposition is outdated or malformed; decompose it again"
            ) from exc
