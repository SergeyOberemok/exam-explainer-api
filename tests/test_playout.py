"""The play-out of a question's strategies (`playout.py`): its gate (above all, a wrong
strategy must not hand over the right one), how it is stored, cleared and composed."""

import json

import pytest
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    client_for,
    decomposition_with_plan_mode,
    in_chapter,
    playout_reply,
    question,
    reply,
    run_job,
)

from claude_exam.api.errors import ApiError
from claude_exam.api.pipeline import batch, playout
from claude_exam.api.pipeline.stages import is_current
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.schemas.decomposition import QuestionDecomposition
from claude_exam.api.schemas.game import GameCardKey

pytestmark = pytest.mark.anyio

# Answer B (correct) is "plan mode", which only it names.
DOC = question()
DECOMPOSITION = QuestionDecomposition.model_validate(decomposition_with_plan_mode())


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


def errors(parsed) -> str:
    return "\n".join(playout.playout_errors(DOC, DECOMPOSITION, parsed, None))


def changed(option=0, **fields):
    parsed = playout_reply()
    parsed["options"][option].update(fields)
    return parsed


def beats(*pairs):
    return [{"kind": kind, "text": text} for kind, text in pairs]


def test_a_good_play_out_passes():
    assert errors(playout_reply()) == ""


@pytest.mark.parametrize(
    ("parsed", "fault"),
    [
        ({"options": playout_reply()["options"][:1]}, "one item per answer"),
        (changed(beats=beats(("action", "The team tries it."))), "2 to 4 beats"),
        (changed(beats=beats(("signal", "A log."), ("action", "Go."))), 'first beat must be an "action"'),
        (changed(beats=beats(("action", "Go."), ("effect", "More."))), 'must be a "signal"'),
        (changed(finding=""), "finding is empty"),
        (changed(finding="word " * 36), "at most 35"),
        (changed(beats=beats(("action", "word " * 25), ("signal", "A log."))), "at most 24"),
        (changed(next_move="Try option B next."), "answer letter"),
        (changed(finding="Only 73 reviews pass."), "numbers are not in the question"),
    ],
)
def test_the_gate_names_what_is_wrong(parsed, fault):
    assert fault in errors(parsed)


@pytest.mark.parametrize("field", ["finding", "next_move"])
def test_a_wrong_strategy_may_not_hand_over_the_right_one(field):
    found = errors(changed(0, **{field: "Switch the session to plan mode."}))
    assert "only the correct answer mentions" in found and "option A" in found
    # The correct strategy may name what it does.
    assert errors(changed(1, **{field: "Plan mode keeps the files unchanged."})) == ""


def test_a_wrong_strategy_may_name_what_its_own_answer_names():
    assert errors(changed(0, finding="The acceptEdits mode lets edits land.")) == ""


async def test_options_sent_as_a_string_are_decoded():
    as_string = {"options": json.dumps(playout_reply()["options"])}
    assert errors(playout.decode_options(as_string)) == ""
    assert playout.decode_options({"options": "not json"}) == {"options": "not json"}
    _, mongo, job = await done(playout=[reply(as_string)])
    assert job.failed == 0
    assert len(mongo.get_default_database()["question_decomposition"].docs[0]["playout"]["options"]) == 2


async def done(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(**ica), [q["_id"]], "full")
    return q, mongo, job


async def test_a_full_job_stores_the_play_out_and_composes_it_into_the_key():
    q, mongo, job = await done()
    assert job.failed == 0
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["playout_input_key"] and len(record["playout"]["options"]) == 2
    assert await is_current("playout", Stores.from_db(db), q)
    game = db["game_question"].docs[0]
    outcome = GameCardKey.model_validate(game["key"]).outcomes[0]
    assert [b.kind for b in outcome.beats] == ["action", "signal"]
    assert outcome.finding and outcome.next_move
    public = json.dumps(game["public"])
    assert outcome.finding not in public and outcome.beats[1].text not in public


async def test_a_question_without_a_play_out_is_still_composed():
    _, mongo, job = await done(playout=[ApiError("x")])
    assert job.stages_failed == {"playout": 1}
    game = mongo.get_default_database()["game_question"].docs[0]
    outcome = game["key"]["outcomes"][0]
    assert (outcome["beats"], outcome["finding"], outcome["next_move"]) == ([], "", "")


@pytest.mark.parametrize("step", ["decompose", "flow", "resolve"])
async def test_what_the_play_out_continues_clears_it_when_written_again(step):
    q, mongo, _ = await done()
    client = client_for(mongo, ScriptedIca())
    assert client.post(f"/examination/{q['_id']}/{step}").status_code == 200
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert record["playout"] is None and record["playout_input_key"] is None


async def test_the_play_out_backfill_asks_nothing_upstream():
    q, mongo, _ = await done(playout=[ApiError("x")])
    ica = ScriptedIca()
    client = client_for(mongo, ica)
    assert client.post("/examination/playout/backfill", params={"source": "other"}).json()["total"] == 0
    assert client.post("/examination/playout/backfill").json()["total"] == 1
    assert ica.calls == ["playout", "highlights"]
    game = mongo.get_default_database()["game_question"].docs[0]
    assert game["key"]["outcomes"][0]["finding"]
    assert client.post("/examination/playout/backfill").json()["total"] == 0


async def test_the_route_needs_a_resolution():
    q = question()
    mongo = FakeMongo([q])
    client = client_for(mongo, ScriptedIca(decompose=[reply(decomposition_with_plan_mode())]))
    assert client.post(f"/examination/{q['_id']}/playout").status_code == 404
    client.post(f"/examination/{q['_id']}/decompose")
    assert client.post(f"/examination/{q['_id']}/playout").status_code == 404
    client.post(f"/examination/{q['_id']}/flow")
    client.post(f"/examination/{q['_id']}/resolve")
    stored = client.post(f"/examination/{q['_id']}/playout")
    assert stored.status_code == 200 and stored.json()["playout"]["options"]


async def test_a_held_question_does_not_wait_for_its_play_out():
    q = in_chapter(section=TAGGABLE, pipeline_mode="manual")
    mongo = FakeMongo([q])
    await run_job(mongo, ScriptedIca(playout=[ApiError("x")]), [q["_id"]], "full")
    db = mongo.get_default_database()
    assert "pipeline_mode" not in db["examination"].docs[0]
    assert db["game_question"].docs[0]["held"] is False
