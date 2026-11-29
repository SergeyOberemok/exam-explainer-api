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
from claude_exam.api.schemas import DecompositionRecord


class QuestionRecords:
    """The record repositories of one database; one left None reads as no record."""

    def __init__(
        self,
        objectives: ObjectivesRepository | None = None,
        story: StoryRepository | None = None,
        decomposition: DecompositionRepository | None = None,
        game_question: GameQuestionRepository | None = None,
    ) -> None:
        self.objectives = objectives
        self.story = story
        self.decomposition = decomposition
        self.game_question = game_question

    async def load(self, question_id: str) -> Records:
        """The question's stored records (None where it has none)."""

        async def get(repository) -> dict | None:
            return await repository.get(question_id) if repository is not None else None

        return Records(
            objectives=await get(self.objectives),
            story=await get(self.story),
            decomposition=await get(self.decomposition),
            game_question=await get(self.game_question),
        )

    async def decomposition_record(self, question_id: str) -> DecompositionRecord:
        """The stored decomposition, flow and resolution; `MissingInput` (404) when there
        is none, or only one of an older shape (outdated anyway)."""
        record = await self.decomposition.get(question_id) if self.decomposition else None
        if record is None:
            raise MissingInput("question has no decomposition")
        try:
            return DecompositionRecord(**record)
        except ValidationError as exc:
            raise MissingInput(
                "the stored decomposition is outdated or malformed; decompose it again"
            ) from exc
