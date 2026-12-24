"""MongoDB access to the pipeline's job documents, the `simplification_jobs` collection.
Nothing else talks to it: the job runner (`batch`) records progress here, the pipeline
service (`service.py`) queues jobs and reads them back, and the app's startup fails the
jobs a dead process left behind.

A job document (`SimplificationJob` reads it):

    {
      "_id": ObjectId,
      "source": str, "model_id": str, "mode": JobMode, "only_missing": bool,
      "status": "queued" | "running" | "completed" | "failed",
      "total", "processed", "succeeded", "failed", "icons_failed", "skipped": int,
      "stages_failed": {stage: int},
      "errors": [{"question_id", "stage", "status_code", "detail", "reply"?}],
      "created_at", "heartbeat_at": datetime, "started_at", "finished_at": datetime | None,
    }
"""

import logging
from datetime import timedelta

from bson import ObjectId
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core import collections
from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.ids import object_id
from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.errors import JobNotFound
from claude_exam.api.pipeline.schemas.jobs import JobMode, SimplificationJob

logger = logging.getLogger(__name__)

# A live job refreshes `heartbeat_at` every `batch.HEARTBEAT_SECONDS`, waiting or running;
# one that has been quiet this long died with its process.
STALE_JOB_SECONDS = 5 * 60


def new_job(
    source: str,
    model_id: ModelId,
    total: int,
    mode: JobMode,
    only_missing: bool = False,
) -> dict:
    """A queued job document (the layout above)."""
    now = utc_now()
    return {
        "source": source,
        "model_id": model_id,
        "mode": mode,
        "only_missing": only_missing,
        "status": "queued",
        "total": total,
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "icons_failed": 0,
        "skipped": 0,
        "stages_failed": {},
        "errors": [],
        "created_at": now,
        "heartbeat_at": now,
        "started_at": None,
        "finished_at": None,
    }


def to_job(doc: dict) -> SimplificationJob:
    return SimplificationJob(**{**doc, "id": str(doc["_id"])})


class JobRepository:
    def __init__(self, jobs: AsyncCollection) -> None:
        self.jobs = jobs

    @classmethod
    def from_db(cls, db) -> "JobRepository":
        return cls(db[collections.JOBS])

    async def create(
        self,
        source: str,
        model_id: ModelId,
        total: int,
        mode: JobMode,
        only_missing: bool = False,
    ) -> ObjectId:
        """Queue a job; returns its id."""
        inserted = await self.jobs.insert_one(new_job(source, model_id, total, mode, only_missing))
        return inserted.inserted_id

    async def get(self, job_id: ObjectId) -> dict | None:
        return await self.jobs.find_one({"_id": job_id})

    async def read(self, job_id: str | ObjectId) -> SimplificationJob:
        """The job; `JobNotFound` for an unknown or malformed id. One whose process died is
        failed here, so a client that polls it sees it end without an API restart."""
        found = object_id(job_id, JobNotFound)
        await self.fail_stale({"_id": found})
        doc = await self.get(found)
        if doc is None:
            raise JobNotFound()
        return to_job(doc)

    async def heartbeat(self, job_id: ObjectId) -> None:
        await self.jobs.update_one({"_id": job_id}, {"$set": {"heartbeat_at": utc_now()}})

    async def mark_running(self, job_id: ObjectId) -> None:
        now = utc_now()
        await self.jobs.update_one(
            {"_id": job_id},
            {"$set": {"status": "running", "started_at": now, "heartbeat_at": now}},
        )

    async def record_question(self, job_id: ObjectId, update: dict) -> None:
        """Count one processed question (`update`: the counters and errors `batch` built)."""
        await self.jobs.update_one({"_id": job_id}, update)

    async def finish(self, job_id: ObjectId, status: str) -> None:
        await self.jobs.update_one({"_id": job_id}, {"$set": {"status": status, "finished_at": utc_now()}})

    async def fail_stale(self, which: dict | None = None) -> None:
        """Fail the queued or running jobs (all, or those matching `which`) whose heartbeat
        has gone quiet: background jobs die with their process, and only a quiet one is
        dead (a worker starting up must not kill jobs live in another one)."""
        now = utc_now()
        result = await self.jobs.update_many(
            {
                **(which or {}),
                "status": {"$in": ["queued", "running"]},
                "heartbeat_at": {"$lt": now - timedelta(seconds=STALE_JOB_SECONDS)},
            },
            {"$set": {"status": "failed", "finished_at": now}},
        )
        if getattr(result, "modified_count", 0):
            logger.warning(
                "failed %d stale job(s) whose heartbeat was quiet for %.0fs: the process "
                "running them died (restart or dev reload?)",
                result.modified_count,
                STALE_JOB_SECONDS,
            )
