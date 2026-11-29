"""How a step writes its result: one record per question, keyed by `question_id`.

Two kinds of write:
- `upsert_record`: the step owns the whole record (objectives, story, decomposition) and
  replaces it, creating it the first time.
- `set_if_unchanged`: the step adds fields to a record another step wrote (icons, flow and
  resolution on the decomposition; the beat on the story). It is conditional on the
  record's `updated_at` as it was read, because what is written was built from that
  version: a record rewritten meanwhile answers `RecordChanged` (409), which the caller
  may retry.
"""

from datetime import datetime, timezone

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.pipeline.errors import RecordChanged


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def upsert_fields(fields: dict, now: datetime) -> dict:
    """The update that stores `fields` on a record, stamping `updated_at` (and
    `created_at` when the record is new)."""
    return {"$set": {**fields, "updated_at": now}, "$setOnInsert": {"created_at": now}}


async def upsert_record(store: AsyncCollection, question_id: str, fields: dict) -> dict:
    """Write `fields` on the record of `question_id`, creating it when there is none;
    returns the record as stored."""
    return await store.find_one_and_update(
        {"question_id": question_id},
        upsert_fields(fields, utc_now()),
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )


async def set_if_unchanged(
    store: AsyncCollection, record: dict, fields: dict, conflict: str
) -> dict:
    """Write `fields` on `record` unless it was rewritten since it was read (then
    `RecordChanged` with `conflict` as its detail); returns the record as stored."""
    stored = await store.find_one_and_update(
        {"question_id": record["question_id"], "updated_at": record["updated_at"]},
        {"$set": {**fields, "updated_at": utc_now()}},
        return_document=ReturnDocument.AFTER,
    )
    if stored is None:
        raise RecordChanged(conflict)
    return stored
