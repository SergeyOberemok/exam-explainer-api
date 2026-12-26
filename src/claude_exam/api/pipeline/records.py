"""The repositories of the records the pipeline derives from a question: one record per
question, keyed by `question_id` (the examination `_id` as a string). Nothing else in
the pipeline or the routers talks to these collections.

- `ObjectivesRepository` (`question_objectives`), `StoryRepository` (`question_story`),
  `DecompositionRepository` (`question_decomposition`: also what the
  steps after it build on the decomposition), `CaseRepository` (`question_case`), `ExplainerRepository` (`question_explainer`) and `GameQuestionRepository` (`game_question`,
  the composed documents; the game reads them through its own `CardRepository`).

Two kinds of write (`RecordRepository`):
- `upsert`: the step owns the whole record (objectives, story, decomposition) and
  replaces it, creating it the first time.
- `set_if_unchanged`: the step adds fields to a record another step wrote (the flow
  on the decomposition; the beat on the story). It is conditional on the
  record's `updated_at` as it was read, because what is written was built from that
  version: a record rewritten meanwhile answers `RecordChanged` (409), which the caller
  may retry.
"""

from typing import NamedTuple

from claude_exam.api.content.records import matches
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.core.repository import RecordRepository


class Records(NamedTuple):
    """One question's stored records (None when it has none), as the input keys
    (`keys.py`) and the step table (`step_table.py`) read them."""

    objectives: dict | None = None
    story: dict | None = None
    decomposition: dict | None = None
    # The question's game document (`compose.py`, collection `game_question`).
    game_question: dict | None = None
    # The vault's entity catalog (`entity_catalog` document) and the question's links to
    # it (`question_findings.entities`): what compose draws the icons from.
    entity_catalog: dict | None = None
    entity_links: list | None = None
    # The problem hubs the question is in (`problems`) and the vault's capability map
    # (`capability_map` document): what places a developer question in its chapter
    # (`scenarios.domain_chapter`).
    problems: list | None = None
    capability_map: dict | None = None
    # The question as a step of a story, its inputs and outputs (`case.py`).
    case: dict | None = None
    # The question explained in simple words, after the answer (`explainer.py`).
    explainer: dict | None = None
    # The documentation passages chosen for the question (`scripts/quality.py`).
    evidence: dict | None = None
    # What a reader must be told (`needs.py`) and how the texts do (`measure.py`).
    needs: dict | None = None
    quality: dict | None = None


class ObjectivesRepository(RecordRepository):
    """`question_objectives`: the learning objectives of a question (`objectives.py`)."""


class StoryRepository(RecordRepository):
    """`question_story`: chapter, stage and beat (`frame.py`, `story_record.py`)."""


class DecompositionRepository(RecordRepository):
    """`question_decomposition`: the decomposition and what is built on it: entities,
    background, briefing, icons, flow, answer steps
    (`decompose.py` and the step module of each)."""

    async def current(self, doc: dict) -> dict:
        """The question's decomposition record, written for its text as it is
        (`matches`): what the steps built on the decomposition start from.
        `MissingInput` (404) when there is none."""
        record = await self.get(str(doc["_id"]))
        if not matches(record, doc):
            raise MissingInput("question has no current decomposition")
        return record


class CaseRepository(RecordRepository):
    """`question_case`: the question as a step of a story, its inputs and outputs
    (`case.py`). Part of the answer key."""


class ExplainerRepository(RecordRepository):
    """`question_explainer`: the question explained in simple words (`explainer.py`).
    Part of the answer key."""


class EvidenceRepository(RecordRepository):
    """`question_evidence`: the documentation passages of a question, written by
    `scripts/quality.py evidence` from the documentation index (`rag/docs.py`)."""


class NeedsRepository(RecordRepository):
    """`question_needs`: what a reader must be told to judge the options (`needs.py`).
    Part of the answer key."""


class QualityRepository(RecordRepository):
    """`question_quality`: the scores of the texts read before answering and what they rest
    on (`measure.py`). Part of the answer key."""


class GameQuestionRepository(RecordRepository):
    """`game_question`, as the pipeline writes it (`compose.py`). The game reads the
    same documents through `game.card_repository.CardRepository` (served ones only,
    never the key)."""

    async def replace(self, question_id: str, fields: dict) -> None:
        """Store the composed document of `question_id` (`fields` carry `updated_at`)."""
        await self.collection.find_one_and_update({"question_id": question_id}, {"$set": fields}, upsert=True)

    async def set_held(self, question_id: str, held: bool) -> None:
        await self.collection.update_one({"question_id": question_id}, {"$set": {"held": held}})
