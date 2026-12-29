"""What must hold when something goes wrong around a request or a job: a process that dies,
a provider that answers nonsense, a setting that is missing or wrong, a lost response."""

import asyncio
import inspect
from datetime import timedelta

import httpx
import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from pydantic import ValidationError

from claude_exam.api import main
from claude_exam.api.core import config
from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.security import RateLimiter, require_api_key
from claude_exam.api.game.domain import FIFTY_FIFTY_CHARGES, STREAK_FOR_CHARGE
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.round_rules import RoundRules
from claude_exam.api.llm.errors import LlmUnavailable
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.types import ChatRequest
from claude_exam.api.main import app
from claude_exam.api.pipeline import batch, switches
from claude_exam.api.pipeline import jobs as pipeline_jobs
from claude_exam.api.pipeline.jobs import JobRepository, new_job
from fakes import FakeRounds, FakeStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- jobs ------------------------------------------------------------------------------


def stored_job(**fields) -> dict:
    return {"_id": ObjectId(), **new_job("t", "claude-sonnet-5-5", 1, "full"), **fields}


async def start(jobs: JobRepository, job_id, lock) -> asyncio.Task:
    """A job over no questions, started as a task."""
    run = batch.run_simplification_job(None, jobs, None, lock, job_id, [], "claude-sonnet-5-5")
    task = asyncio.create_task(run)
    await asyncio.sleep(0.05)
    return task


async def test_a_job_waiting_for_its_turn_stays_alive(monkeypatch):
    monkeypatch.setattr(batch, "HEARTBEAT_SECONDS", 0.01)
    old = utc_now() - timedelta(hours=1)
    doc = stored_job(heartbeat_at=old)
    store = FakeStore([doc])
    lock = asyncio.Semaphore(0)
    task = await start(JobRepository(store), doc["_id"], lock)
    assert store.docs[0]["status"] == "queued" and store.docs[0]["heartbeat_at"] > old
    lock.release()
    await task
    assert store.docs[0]["status"] == "completed"
    last = store.docs[0]["heartbeat_at"]
    await asyncio.sleep(0.05)
    assert store.docs[0]["heartbeat_at"] == last  # the heartbeat ends with the job


async def test_a_cancelled_job_is_recorded_as_failed():
    doc = stored_job()
    store = FakeStore([doc])
    task = await start(JobRepository(store), doc["_id"], asyncio.Semaphore(0))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.docs[0]["status"] == "failed" and store.docs[0]["finished_at"]


async def test_reading_a_dead_job_reports_it_failed():
    quiet = utc_now() - timedelta(seconds=pipeline_jobs.STALE_JOB_SECONDS + 1)
    dead, live = stored_job(status="running", heartbeat_at=quiet), stored_job(status="running")
    done = stored_job(status="completed", heartbeat_at=quiet)
    jobs = JobRepository(FakeStore([dead, live, done]))
    assert (await jobs.read(dead["_id"])).status == "failed"
    assert (await jobs.read(live["_id"])).status == "running"
    assert (await jobs.read(done["_id"])).status == "completed"


# --- the model provider ----------------------------------------------------------------


@pytest.mark.parametrize("body", ["<html>gateway</html>", "", "[1, 2]", "null"])
async def test_a_reply_that_is_no_json_object_is_a_provider_failure_worth_a_retry(body):
    client = IcaClient("http://ica.test", "k")
    client._http = httpx.AsyncClient(
        base_url="http://ica.test", transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    )
    with pytest.raises(LlmUnavailable) as failed:
        await client.chat_model("claude-sonnet-5-5", "hi")
    assert failed.value.retryable and failed.value.status_code in batch.RETRIES_BY_STATUS


async def test_without_ica_settings_the_api_starts_and_only_the_model_calls_fail(monkeypatch):
    for name in ("ICA_API_KEY", "ICA_URL"):
        monkeypatch.delenv(name, raising=False)
    settings = config.Settings(_env_file=None, database_url="mongodb://x/y")
    llm = build_llm(settings)
    with pytest.raises(LlmUnavailable) as failed:
        await llm.complete(ChatRequest(model="claude-sonnet-5-5", system="", user="hi"))
    assert (failed.value.status_code, failed.value.code) == (503, "llm_not_configured")
    assert not failed.value.retryable
    await llm.aclose()
    monkeypatch.setattr(app.state, "llm", llm, raising=False)
    monkeypatch.setattr(app.state, "ica_client", None, raising=False)
    assert TestClient(app).get("/ica/agents").json()["code"] == "llm_not_configured"


# --- settings and startup --------------------------------------------------------------


def test_a_wrong_setting_is_not_hidden(monkeypatch):
    monkeypatch.setenv("PIPELINE_DISABLED_STEPS", "compose")
    with pytest.raises(ValueError, match="compose"):
        switches._from_settings()


def test_the_pipeline_settings_need_no_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("PIPELINE_DISABLED_STEPS", "option_flows")
    with pytest.raises(ValidationError):
        config.Settings(_env_file=None)
    assert switches._from_settings() == {"option_flows"}


async def test_mongo_is_closed_when_the_startup_fails(monkeypatch):
    closed = []

    class Mongo:
        def __init__(self, url):
            pass

        def get_default_database(self):
            return {}

        async def close(self):
            closed.append(True)

    async def refuse(db):
        raise RuntimeError("no database")

    monkeypatch.setattr(main, "AsyncMongoClient", Mongo)
    monkeypatch.setattr(main, "configure_logging", lambda *_: None)
    monkeypatch.setattr(main, "ensure_indexes", refuse)
    monkeypatch.setattr(
        main, "get_settings", lambda: config.Settings(_env_file=None, database_url="mongodb://x/y")
    )
    with pytest.raises(RuntimeError, match="no database"):
        async with main.lifespan(app):
            pass
    assert closed


# --- requests --------------------------------------------------------------------------


def test_the_guards_run_on_the_event_loop():
    """A sync dependency runs in the thread pool, where two requests could change the
    limiter's table at the same time."""
    assert inspect.iscoroutinefunction(RateLimiter(1, 1).__call__)
    assert inspect.iscoroutinefunction(require_api_key)


class Rules(RoundRules):
    def __init__(self, rounds):
        self.rounds = RoundRepository(rounds)

    def _result(self, question_id, answer_index, entry, round_doc):
        return round_doc["fifty_fifty_remaining"], round_doc["correct_streak"]


@pytest.mark.parametrize("read_back", [False, True])
@pytest.mark.parametrize("multi", [False, True])
async def test_a_charge_the_streak_earned_survives_a_crash_before_it_was_granted(multi, read_back):
    """The answer is recorded with a full streak, then the process stops: the retry (or the
    read-back) grants the charge, once."""
    q = str(ObjectId())
    entry = {"correct": 0, "correct_indices": [0, 1] if multi else [0], "count": 4}
    rounds = FakeRounds()
    inserted = await rounds.insert_one(
        {
            "questions": {q: entry},
            "answers": {q: 0},
            "picks": {q: [0, 1]} if multi else {},
            "fifty_fifty_remaining": FIFTY_FIFTY_CHARGES - 1,
            "correct_streak": STREAK_FOR_CHARGE,
        }
    )
    rules, round_id = Rules(rounds), inserted.inserted_id
    for _ in range(2):
        again = rules.recorded_answer(round_id, q) if read_back else rules.answer(round_id, q, int(multi))
        assert await again == (FIFTY_FIFTY_CHARGES, 0)
