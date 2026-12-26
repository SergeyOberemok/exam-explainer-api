"""The repositories one pipeline run reads and writes, as one value (`Stores`)."""

from typing import NamedTuple

from claude_exam.api.core import collections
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
    # The vault's findings compose reads: each question's entity links and the catalog.
    findings: QuestionFindingsRepository
    entity_catalog: EntityCatalogRepository
    # The vault's problem hubs, which place a developer question (None: none read).
    problems: ProblemRepository | None = None
    # The vault's capability map, which places developer questions in their chapters
    # (None: none read, so they get no chapter).
    capability_map: CapabilityMapRepository | None = None
    # `question_case`, each question's inputs and outputs (`case.py`).
    case: CaseRepository | None = None
    # `question_explainer`, each question in simple words (`explainer.py`).
    explainer: ExplainerRepository | None = None
    # `question_evidence`, `question_needs` and `question_quality`: how good its texts are
    # (`needs.py`, `measure.py`).
    evidence: EvidenceRepository | None = None
    needs: NeedsRepository | None = None
    quality: QualityRepository | None = None

    @classmethod
    def from_db(cls, db) -> "Stores":
        """Every repository, over the collections of `db`."""
        return cls(
            QuestionRepository(db[collections.EXAMINATION]),
            ObjectivesRepository(db[collections.OBJECTIVES]),
            StoryRepository(db[collections.STORY]),
            DecompositionRepository(db[collections.DECOMPOSITION]),
            GameQuestionRepository(db[collections.GAME_QUESTION]),
            QuestionFindingsRepository(db[collections.QUESTION_FINDINGS]),
            EntityCatalogRepository(db[collections.ENTITY_CATALOG]),
            ProblemRepository(db[collections.PROBLEMS]),
            CapabilityMapRepository(db[collections.CAPABILITY_MAP]),
            CaseRepository(db[collections.CASE]),
            ExplainerRepository(db[collections.EXPLAINER]),
            EvidenceRepository(db[collections.EVIDENCE]),
            NeedsRepository(db[collections.NEEDS]),
            QualityRepository(db[collections.QUALITY]),
        )

    @property
    def records(self) -> QuestionRecords:
        return QuestionRecords(
            self.objectives,
            self.story,
            self.decomposition,
            self.game_question,
            self.findings,
            self.entity_catalog,
            self.problems,
            self.capability_map,
            self.case,
            self.explainer,
            self.evidence,
            self.needs,
            self.quality,
        )
