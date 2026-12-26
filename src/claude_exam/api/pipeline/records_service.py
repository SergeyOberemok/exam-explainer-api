"""Reading what the pipeline stored for one question, across its record repositories
(`records.py`). The steps write through their own `*_and_store` functions; this is what
the job (`batch`), the examination routes and the evaluation page read back.
"""

from pydantic import ValidationError

from claude_exam.api.content.schemas import DecompositionRecord
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.pipeline.records import (
    CaseRepository,
    DecompositionRepository,
    EvidenceRepository,
    ExplainerRepository,
    GameQuestionRepository,
    NeedsRepository,
    ObjectivesRepository,
    QualityRepository,
    Records,
    StoryRepository,
)


class QuestionRecords:
    """The record repositories of one database (`Stores.records`)."""

    def __init__(
        self,
        objectives: ObjectivesRepository,
        story: StoryRepository,
        decomposition: DecompositionRepository,
        game_question: GameQuestionRepository,
        findings: QuestionFindingsRepository,
        entity_catalog: EntityCatalogRepository,
        problems: ProblemRepository | None = None,
        capability_map: CapabilityMapRepository | None = None,
        case: CaseRepository | None = None,
        explainer: ExplainerRepository | None = None,
        evidence: EvidenceRepository | None = None,
        needs: NeedsRepository | None = None,
        quality: QualityRepository | None = None,
    ) -> None:
        self.objectives = objectives
        self.story = story
        self.decomposition = decomposition
        self.game_question = game_question
        self.findings = findings
        self.entity_catalog = entity_catalog
        self.problems = problems
        self.capability_map = capability_map
        self.case = case
        self.explainer = explainer
        self.evidence = evidence
        self.needs = needs
        self.quality = quality

    async def load(self, question_id: str) -> Records:
        """The question's stored records (None where it has none)."""

        return Records(
            objectives=await self.objectives.get(question_id),
            story=await self.story.get(question_id),
            decomposition=await self.decomposition.get(question_id),
            game_question=await self.game_question.get(question_id),
            entity_catalog=await self.entity_catalog.get(),
            entity_links=await self.findings.links(question_id),
            problems=await self.problems.with_question(question_id) if self.problems else None,
            capability_map=await self.capability_map.get() if self.capability_map else None,
            case=await self.case.get(question_id) if self.case else None,
            explainer=await self.explainer.get(question_id) if self.explainer else None,
            evidence=await self.evidence.get(question_id) if self.evidence else None,
            needs=await self.needs.get(question_id) if self.needs else None,
            quality=await self.quality.get(question_id) if self.quality else None,
        )

    async def decomposition_record(self, question_id: str) -> DecompositionRecord:
        """The stored decomposition and what is built on it; `MissingInput` (404) when there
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
