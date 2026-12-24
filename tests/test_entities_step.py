"""The visual entities as their own step (`entities.py`): built in code from the
decomposition, stored with an input key, cleared by a new decomposition, rebuilt by a
backfill without a model call. They carry no icons: shown, they take the icons compose
draws (`content/entity_catalog.py`)."""

import pytest

from claude_exam.api.evaluation.preview import DRY_STAGES, run_dry
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.draft import Draft
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.steps import entities
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.switches import OPTIONAL_STAGES
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    client_for,
    in_chapter,
    question,
    run_job,
)

pytestmark = pytest.mark.anyio
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_the_step_comes_right_after_the_decomposition_and_is_optional():
    assert STAGES["full"].index("entities") == STAGES["full"].index("decompose") + 1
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
    # No icons are picked, and none are stored inside the entities.
    assert record["icons"] is None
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
    # Same derivation, same entities, same game document.
    assert record_of(mongo)["entities"] == before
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


async def test_a_dry_run_builds_the_entities_shows_them_with_the_game_icons_and_writes_nothing():
    q, mongo, _ = await done()
    stored = record_of(mongo)
    result = Draft.from_records(q, stored)
    result.entities = None
    steps = [s async for s in run_dry(ScriptedIca(), q, result, None, ["entities"], MODEL)]
    assert steps[0]["status"] == "ok"
    assert result.entities.model_dump() == stored["entities"]
    assert record_of(mongo) is stored and stored["entities_input_key"]
    # Shown with the icons the game card draws for the same members, by ref.
    shown = result.as_json(q)["entities"]
    card = mongo.get_default_database()["game_question"].docs[0]["public"]
    cast = {c["ref"]: c["icon"] for c in card["cast"]}
    drawn = [*shown["question"], *(e for a in shown["answers"] for e in a["entities"])]
    assert [e["icon"] for e in drawn] == [cast[e["ref"]] for e in drawn]
    assert [a["icon"] or "" for a in shown["answers"]] == [t["icon"] for t in card["tools"]]
    assert shown["question_icon"] == card["icon"]
