"""The visual entities as their own step (`entities.py`): built in code from the
decomposition, stored with an input key, cleared by a new decomposition, rebuilt by a
backfill without a model call. They carry no icons: the icon step stores its picks
apart and needs only the decomposition."""

import pytest
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    client_for,
    in_chapter,
    question,
    run_job,
)

from claude_exam.api.pipeline import batch, entities
from claude_exam.api.pipeline.hold import OPTIONAL_STAGES
from claude_exam.api.pipeline.preview import DRY_STAGES, Result, run_dry
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.stores import Stores

pytestmark = pytest.mark.anyio
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_the_step_comes_right_after_the_decomposition_and_is_optional():
    assert STAGES["full"].index("entities") == STAGES["full"].index("decompose") + 1
    assert STAGES["full"].index("entities") < STAGES["full"].index("icons")
    assert STAGES["decompose"][:2] == ("decompose", "entities")
    assert STAGES["entities"] == ("entities", "compose")
    assert batch._NEEDS["entities"] == "decompose"
    assert "entities" in OPTIONAL_STAGES and "entities" in DRY_STAGES


async def done():
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "full")
    return q, mongo, job


def record_of(mongo) -> dict:
    return mongo.get_default_database()["question_decomposition"].docs[0]


async def test_a_full_job_stores_the_entities_with_their_key_and_no_icons():
    q, mongo, job = await done()
    assert job.failed == 0
    record = record_of(mongo)
    assert record["entities_input_key"] and record["entities"]["answers"]
    stores = Stores.from_db(mongo.get_default_database())
    assert await is_current("entities", stores, q)
    # The icon step's picks are stored by id, never inside the entities.
    assert record["icons"]["entities"]
    assert all(e["icon"] is None for e in record["entities"]["question"])


async def test_a_new_decomposition_clears_the_entities():
    q, mongo, _ = await done()
    client = client_for(mongo, ScriptedIca())
    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    assert record_of(mongo)["entities"] == {} and record_of(mongo)["entities_input_key"] is None
    assert not await is_current("entities", Stores.from_db(mongo.get_default_database()), q)


async def test_a_derivation_change_outdates_them_and_the_backfill_asks_nothing(monkeypatch):
    q, mongo, _ = await done()
    stores = Stores.from_db(mongo.get_default_database())
    before = record_of(mongo)["entities"]
    monkeypatch.setattr(entities, "CODE_VERSION", "test")
    assert not await is_current("entities", stores, q)
    ica = ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"]], "entities", only_missing=True)
    assert ica.calls == [] and job.failed == 0
    assert await is_current("entities", stores, q)
    # Same derivation, same entities; the icons are not touched and stay current
    # (their key does not read these entities).
    assert record_of(mongo)["entities"] == before
    assert await is_current("icons", stores, q)
    assert await is_current("compose", stores, q)


async def test_the_route_builds_the_entities_of_one_question_without_a_model():
    q, mongo, _ = await done()
    record_of(mongo).update(entities={}, entities_input_key=None)
    ica = ScriptedIca()
    got = client_for(mongo, ica).post(f"/examination/{q['_id']}/entities")
    assert got.status_code == 200 and ica.calls == []
    assert got.json()["entities"]["answers"] and got.json()["entities_input_key"]


async def test_the_route_needs_a_decomposition():
    q = question()
    got = client_for(FakeMongo([q]), ScriptedIca()).post(f"/examination/{q['_id']}/entities")
    assert got.status_code == 404 and got.json()["code"] == "missing_input"


async def test_the_backfill_route_starts_an_entities_job():
    _, mongo, _ = await done()
    record_of(mongo).update(entities={}, entities_input_key=None)
    got = client_for(mongo, ScriptedIca()).post("/examination/entities/backfill")
    assert got.status_code == 202 and got.json()["total"] == 1
    assert record_of(mongo)["entities"]["answers"]


async def test_a_dry_run_builds_the_entities_shows_them_with_the_stored_icons_and_writes_nothing():
    q, mongo, _ = await done()
    stored = record_of(mongo)
    result = Result.from_records(q, stored)
    result.entities = None
    steps = [s async for s in run_dry(ScriptedIca(), q, result, None, ["entities"], MODEL)]
    assert steps[0]["status"] == "ok"
    assert result.entities.model_dump() == stored["entities"]
    assert record_of(mongo) is stored and stored["entities_input_key"]
    # Shown with the picks laid over them, by ref.
    shown = result.as_json()["entities"]
    picks = stored["icons"]["entities"]
    assert [e["icon"] for e in shown["question"]] == [picks[e["ref"]] for e in shown["question"]]
    assert shown["question_icon"] == stored["icons"]["question"]


async def test_the_icons_need_only_the_decomposition():
    assert batch._NEEDS["icons"] == "decompose"
    q, mongo, _ = await done()
    client = client_for(mongo, ScriptedIca())
    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    got = client.post(f"/examination/{q['_id']}/icons")
    assert got.status_code == 200 and got.json()["icons"]["answers"]
    # Picking them leaves the entities as they were (none, until their step runs).
    assert record_of(mongo)["entities"] == {}
