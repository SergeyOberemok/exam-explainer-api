"""The repositories of the records the pipeline derives from a question: one record per
question, keyed by `question_id` (the examination `_id` as a string). Nothing else in
the pipeline or the routers talks to these collections.

- `ObjectivesRepository` (`question_objectives`), `StoryRepository` (`question_story`),
  `DecompositionRepository` (`question_decomposition`: also the icons, flow and
  resolution built on the decomposition), `CaseRepository` (`question_case`), `ExplainerRepository` (`question_explainer`) and `GameQuestionRepository` (`game_question`,
  the composed documents; the game reads them through its own `CardRepository`).

Two kinds of write (`RecordRepository`):
- `upsert`: the step owns the whole record (objectives, story, decomposition) and
  replaces it, creating it the first time.
- `set_if_unchanged`: the step adds fields to a record another step wrote (icons, flow and
  resolution on the decomposition; the beat on the story). It is conditional on the
  record's `updated_at` as it was read, because what is written was built from that
  version: a record rewritten meanwhile answers `RecordChanged` (409), which the caller
  may retry.
"""

from collections.abc import AsyncIterator
from datetime import datetime
from typing import NamedTuple

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.clock import utc_now
from claude_exam.api.pipeline.errors import MissingInput, RecordChanged
from claude_exam.api.scenario_catalog import text_hash


class Records(NamedTuple):
    """One question's stored records (None when it has none), as the input keys
    (`keys.py`) and the step table (`steps.py`) read them."""

    objectives: dict | None = None
    story: dict | None = None
    decomposition: dict | None = None
    # The question's game document (`compose.py`, collection `game_question`).
    game_question: dict | None = None
    # The vault's entity catalog (`entity_catalog` document) and the question's links to
    # it (`question_findings.entities`): what compose draws the icons from.
    entity_catalog: dict | None = None
    entity_links: list | None = None
    # The problem hubs the question is in (`problems`, with their synthesis) and its
    # vault title (`question_findings.title`): what the highlights step reads of the
    # vault's passes (`highlights.contrast_of`).
    problems: list | None = None
    title: str | None = None
    # The vault's capability map (`capability_map` document): with `problems`, what places
    # a developer question in its chapter (`scenario_catalog.domain_chapter`).
    capability_map: dict | None = None
    # The question as a step of a story, its inputs and outputs (`case.py`).
    case: dict | None = None
    # The question explained in simple words, after the answer (`explainer.py`).
    explainer: dict | None = None


def upsert_fields(fields: dict, now: datetime) -> dict:
    """The update that stores `fields` on a record, stamping `updated_at` (and
    `created_at` when the record is new)."""
    return {"$set": {**fields, "updated_at": now}, "$setOnInsert": {"created_at": now}}


def matches(record: dict | None, doc: dict) -> bool:
    """Whether a stored record was written for the question's text as it is (an edited
    question has none until that step runs again)."""
    return record is not None and record.get("text_hash") == text_hash(doc)


class RecordRepository:
    """One collection of per-question records."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self, question_id: str) -> dict | None:
        return await self.collection.find_one({"question_id": question_id})

    async def find(self, query: dict | None = None) -> AsyncIterator[dict]:
        """The records matching `query` (all by default)."""
        async for record in self.collection.find(query or {}):
            yield record

    async def question_ids(self, query: dict | None = None) -> AsyncIterator[str]:
        """The question ids of the records matching `query` (all by default); a record
        without one is left out."""
        async for record in self.collection.find(query or {}, {"question_id": 1}):
            if record.get("question_id"):
                yield record["question_id"]

    async def upsert(self, question_id: str, fields: dict) -> dict:
        """Write `fields` on the record of `question_id`, creating it when there is
        none; returns the record as stored."""
        return await self.collection.find_one_and_update(
            {"question_id": question_id},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def set_if_unchanged(self, record: dict, fields: dict, conflict: str) -> dict:
        """Write `fields` on `record` unless it was rewritten since it was read (then
        `RecordChanged` with `conflict` as its detail); returns the record as stored."""
        stored = await self.collection.find_one_and_update(
            {"question_id": record["question_id"], "updated_at": record["updated_at"]},
            {"$set": {**fields, "updated_at": utc_now()}},
            return_document=ReturnDocument.AFTER,
        )
        if stored is None:
            raise RecordChanged(conflict)
        return stored

    async def delete(self, question_id: str) -> None:
        await self.collection.delete_one({"question_id": question_id})


class ObjectivesRepository(RecordRepository):
    """`question_objectives`: the learning objectives of a question (`objectives.py`)."""


class StoryRepository(RecordRepository):
    """`question_story`: chapter, stage, beat and story lines (`story.py`, `beat.py`)."""


class DecompositionRepository(RecordRepository):
    """`question_decomposition`: the decomposition and what is built on it: entities,
    background, briefing, icons, flow, answer steps, resolution, play-out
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


class GameQuestionRepository(RecordRepository):
    """`game_question`, as the pipeline writes it (`compose.py`). The game reads the
    same documents through `game.card_repository.CardRepository` (served ones only,
    never the key)."""

    async def replace(self, question_id: str, fields: dict) -> None:
        """Store the composed document of `question_id` (`fields` carry `updated_at`)."""
        await self.collection.find_one_and_update(
            {"question_id": question_id}, {"$set": fields}, upsert=True
        )

    async def set_held(self, question_id: str, held: bool) -> None:
        await self.collection.update_one({"question_id": question_id}, {"$set": {"held": held}})
