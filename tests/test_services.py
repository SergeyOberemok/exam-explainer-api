"""The services between the routes and the repositories: `PipelineService` (jobs,
backfills, single steps), `IngestService` (an upload), `EvaluationService` (the
evaluation page), `JobRepository`, and the ICA chat route over `IcaClient.ask_assistant`. The routes'
behaviour is covered in `test_jobs.py` and `test_pipeline.py`; these pin what the
services decide on their own."""

import asyncio
import json

import pytest
from bson import ObjectId
from test_jobs import (
    MODEL,
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    in_chapter,
    question,
)

from claude_exam.api.clock import utc_now
from claude_exam.api.game.domain import difficulty_of
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.pipeline import hold
from claude_exam.api.pipeline.errors import JobNotFound
from claude_exam.api.pipeline.evaluation_service import (
    EvaluationRunRequest,
    EvaluationService,
)
from claude_exam.api.pipeline.hold_service import HoldService
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.story import ICA_ORDER
from claude_exam.api.questions.errors import InvalidImport
from claude_exam.api.questions.ingest_service import IngestService
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.service import QuestionService

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Tasks:
    """Records what a route would run after its response (`BackgroundTasks`)."""

    def __init__(self):
        self.tasks = []

    def add_task(self, func, *args, **kwargs):
        self.tasks.append((func, args, kwargs))


def service(mongo, ica=None, tasks=None) -> PipelineService:
    db = mongo.get_default_database()
    return PipelineService(
        Stores.from_db(db),
        JobRepository.from_db(db),
        ica or ScriptedIca(),
        asyncio.Semaphore(1),
        background_tasks=tasks or Tasks(),
    )


async def test_a_single_step_reads_the_same_inputs_as_the_job():
    # The story route used to write without the question's difficulty (order 1000 for
    # every question); it now runs the job's step, which orders by it.
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    pipeline = service(mongo)
    tags = await pipeline.run_step("objectives", q, MODEL)
    story = await pipeline.run_step("story", q, MODEL)
    assert story.order == ICA_ORDER + difficulty_of(tags.model_dump())
    assert difficulty_of(tags.model_dump()) > 0


async def test_backfill_picks_what_needs_work_up_to_the_limit_and_skips_held():
    held = {**question(), hold.FIELD: hold.MANUAL}
    questions = [question(), question(), question(), held]
    mongo, tasks = FakeMongo(questions), Tasks()
    pipeline = service(mongo, tasks=tasks)

    started = await pipeline.backfill("objectives", MODEL, label="b", limit=2)
    assert started.total == 2 and started.job_id is not None
    _, args, _ = tasks.tasks[0]
    assert args[5] == [questions[0]["_id"], questions[1]["_id"]] and args[7] == "objectives"

    everything = await pipeline.backfill("objectives", MODEL, label="b", include_manual=True)
    assert everything.total == 4


async def test_backfill_of_decomposed_questions_only_and_none_to_do():
    a, b = question(), question()
    mongo = FakeMongo([a, b])
    db = mongo.get_default_database()
    await db["question_decomposition"].insert_one({"question_id": str(b["_id"])})
    await db["question_decomposition"].insert_one({"question_id": "not-an-id"})
    pipeline = service(mongo)
    started = await pipeline.backfill("compose", MODEL, label="i", decomposed_only=True)
    assert started.total == 1

    nothing = await pipeline.backfill("compose", MODEL, label="i", query={"source": "none"})
    assert (nothing.total, nothing.job_id) == (0, None)


class Pipeline:
    def __init__(self):
        self.started = []

    async def start_job(self, source, ids, model_id, mode, only_missing=False):
        self.started.append((source, ids, mode))
        return "job"


def ingest(mongo):
    db = mongo.get_default_database()
    pipeline = Pipeline()
    return IngestService(QuestionService(QuestionRepository(db["examination"])), pipeline), pipeline


def upload_bytes(*items):
    return json.dumps({"results": list(items)}).encode()


def item():
    q = question()
    return {k: v for k, v in q.items() if k not in ("_id", "text_hash")}


@pytest.mark.parametrize(
    ("kw", "started"),
    [({}, 1), ({"simplify": False}, 0), ({"manual": True}, 0), ({"dry_run": True}, 0)],
)
async def test_an_import_starts_the_pipeline_only_when_asked(kw, started):
    mongo = FakeMongo()
    service_, pipeline = ingest(mongo)
    result = await service_.import_file(upload_bytes(item()), "architect-f.json", model_id=MODEL, **kw)
    assert len(pipeline.started) == started
    stored = len(mongo.get_default_database()["examination"].docs)
    assert stored == (0 if kw.get("dry_run") else 1)
    assert result.job_id == ("job" if started else None)
    if started:
        assert pipeline.started[0][2] == "full"


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"results": 1}', b'{"results": [1]}'])
async def test_an_import_refuses_a_file_of_another_shape(raw):
    service_, pipeline = ingest(FakeMongo())
    with pytest.raises(InvalidImport):
        await service_.import_file(raw, "architect-f.json", model_id=MODEL)
    assert pipeline.started == []


async def test_job_repository_reads_and_refuses_unknown_ids():
    mongo = FakeMongo()
    jobs = JobRepository.from_db(mongo.get_default_database())
    job_id = await jobs.create("t", MODEL, 2, "full")
    await jobs.mark_running(job_id)
    await jobs.finish(job_id, "completed")
    job = await jobs.read(str(job_id))
    assert (job.status, job.total, job.mode) == ("completed", 2, "full")
    assert job.started_at is not None and job.finished_at is not None
    for bad in ("nope", str(ObjectId())):
        with pytest.raises(JobNotFound):
            await jobs.read(bad)
    assert utc_now() >= job.created_at


def evaluation(mongo, ica=None) -> EvaluationService:
    pipeline = service(mongo, ica)
    return EvaluationService(pipeline.stores.records, pipeline, HoldService(pipeline.stores), pipeline.llm)


def written(mongo):
    db = mongo.get_default_database()
    return {name: len(c.docs) for name, c in db.items() if name != "examination" and c.docs}


async def test_an_evaluation_dry_run_writes_nothing_and_a_persisted_one_writes():
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    evaluate = evaluation(mongo)
    dry = [e async for e in evaluate.run(q, EvaluationRunRequest(stages=["decompose"]))]
    assert [e.stage for e in dry] == ["decompose", "done"] and dry[0].status == "ok"
    assert dry[-1].result["decomposition"] is not None and written(mongo) == {}

    saved = [
        e async for e in evaluate.run(q, EvaluationRunRequest(stages=["decompose"], persist=True))
    ]
    assert [(e.stage, e.status) for e in saved] == [("decompose", "ok or current"), ("done", "done")]
    assert written(mongo)["question_decomposition"] == 1
    view = await evaluate.view(q)
    assert view.stored["decomposition"] is not None and "decompose" not in view.original["missing"]


class Ica(IcaClient):
    """The ICA client with its two HTTP calls answered in memory."""

    def __init__(self):
        self.asked = []

    async def resolve_assistant_id(self, name_or_id):
        return f"id-of-{name_or_id}"

    async def chat(self, assistant_id, prompt, max_tokens=None, system=None):
        self.asked.append((assistant_id, prompt))
        return {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 7},
        }


def test_the_ica_chat_route_asks_the_assistant_or_refuses_without_one():
    from fastapi.testclient import TestClient

    from claude_exam.api.config import get_settings
    from claude_exam.api.dependencies import get_ica_client
    from claude_exam.api.main import app

    client = TestClient(app)
    assert client.get("/ica/agents").json()["code"] == "provider_not_ica"
    ica = Ica()
    app.dependency_overrides[get_ica_client] = lambda: ica
    app.dependency_overrides[get_settings] = lambda: type("S", (), {"ica_assistant": None})()
    refused = client.post("/ica/chat", json={"prompt": "hello"})
    assert (refused.status_code, refused.json()["code"]) == (400, "no_assistant")
    reply = client.post("/ica/chat", json={"prompt": "hello", "assistant": "tutor"}).json()
    assert reply == {
        "reply": "hi", "finish_reason": "stop", "total_tokens": 7, "assistant_id": "id-of-tutor"
    }
    assert ica.asked == [("id-of-tutor", "hello")]


def _ica_answering(status, body="", exc=None):
    """The real `IcaClient` with its HTTP layer answered by `status` / `body` (or `exc`)."""
    import httpx

    def handler(request):
        if exc is not None:
            raise exc
        return httpx.Response(status, text=body)

    ica = IcaClient("https://ica.test", "key")
    ica._http = httpx.AsyncClient(
        base_url="https://ica.test", transport=httpx.MockTransport(handler)
    )
    return ica


@pytest.mark.parametrize(
    "status, body, exc, expected",
    [
        (200, '{"data": [{"id": "a"}, {"id": "b"}]}', None, "ok"),
        (401, '{"error":"Unknown icaKey"}', None, "key_rejected"),
        (403, "forbidden", None, "key_rejected"),
        (400, '{"detail":"Authentication Error - Expired Key."}', None, "key_rejected"),
        (429, "slow down", None, "rate_limited"),
        (500, "boom", None, "error"),
        (0, "", "connect", "unreachable"),
        (0, "", "timeout", "timeout"),
    ],
)
def test_ica_health_sorts_what_ica_answers(status, body, exc, expected):
    import httpx
    from fastapi.testclient import TestClient

    from claude_exam.api.dependencies import get_ica_client
    from claude_exam.api.main import app

    error = {
        "connect": httpx.ConnectError("no route"),
        "timeout": httpx.ReadTimeout("slow"),
    }.get(exc)
    app.dependency_overrides[get_ica_client] = lambda: _ica_answering(status, body, error)
    response = TestClient(app).get("/ica/health")
    result = response.json()
    assert result["status"] == expected
    assert result["ok"] is (expected == "ok")
    assert response.status_code == (200 if expected == "ok" else 503)
    assert result["upstream_status"] == (status if status not in (0, 200) else None)
    if expected == "ok":
        assert result["detail"] == "2 assistant(s) visible"


def test_ica_health_needs_the_ica_provider():
    from fastapi.testclient import TestClient

    from claude_exam.api.main import app

    response = TestClient(app).get("/ica/health")
    assert (response.status_code, response.json()["code"]) == (503, "provider_not_ica")


def test_text_hash_is_pinned():
    # Stored on every question (unique index), and what the story seed finds questions
    # by: a refactor of the text helpers must not change it.
    from claude_exam.api.scenario_catalog import text_hash

    doc = {
        "prompt": {
            "question": "SCENARIO:  A team ships\n an agent. QUESTION: What  next?",
            "answers": ["Add  a hook", "Ask", None],
        }
    }
    assert text_hash(doc) == "092cfeb170694f62"


def test_object_ids_from_text():
    from claude_exam.api.ids import object_id, object_id_or_none

    oid = ObjectId()
    assert object_id_or_none(str(oid)) == oid and object_id_or_none(oid) == oid
    for bad in (None, "", "nope", "x" * 24, 12):
        assert object_id_or_none(bad) is None
    with pytest.raises(JobNotFound):
        object_id("nope", JobNotFound)


def test_truncate_cuts_to_the_limit():
    from claude_exam.api.text import truncate

    assert truncate("short", 10) == "short"
    assert truncate("one two three", 8) == "one two..."
    assert truncate("one two three", 4, ellipsis="") == "one"
