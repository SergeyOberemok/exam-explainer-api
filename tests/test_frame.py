"""The frame step (`frame.py`, key-free: the beat and the place in the story) and the
game document while the steps whose results were barely read are switched off
(2026-12-20: story, beat, resolve, play-out, keywords)."""

import pytest
from test_jobs import TAGGABLE, FakeMongo, ScriptedIca, in_chapter, question, reply, run_job

from claude_exam.api.game.domain import difficulty_of
from claude_exam.api.pipeline import frame, hold
from claude_exam.api.pipeline.keys import is_current
from claude_exam.api.pipeline.question_view import key_free
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.story import ICA_ORDER
from claude_exam.api.scenario_catalog import COMPANY, COMPANY_INTRO, text_hash

OFF = frozenset({"highlights", "story", "beat", "resolve", "playout"})


def sentinel_question(**kw):
    q = in_chapter(**kw)
    q["prompt"]["feedbacks"] = ["SENTINEL-FEEDBACK-A", "SENTINEL-FEEDBACK-B"]
    q["prompt"]["explanation"] = "SENTINEL-EXPLANATION"
    return q


# ---------- the messages and the gate ----------


def test_the_messages_are_key_free_and_carry_no_theme_text():
    q = sentinel_question()
    system, user = frame.messages(key_free(q))
    sent = system + user
    assert "SENTINEL" not in sent and "CORRECT" not in sent
    # No company or chapter intro: a reskin outdates no frame.
    assert COMPANY not in sent and COMPANY_INTRO not in sent
    assert '"scenario"' not in system  # the paragraph names the chapter

    picked, _ = frame.messages(key_free(question()), pick_chapter=True)
    assert '"scenario": "dev-tools"' in picked and "- support: customer support resolution agent" in picked


def test_the_gate_wants_a_known_stage_a_chapter_when_asked_and_a_good_beat():
    q = key_free(question())
    good = {"stage": "build", "beat": "Edits land before anyone reads them."}
    assert frame.frame_errors(q, good) == []
    assert "stage" in frame.frame_errors(q, {**good, "stage": "launch"})[0]
    assert "scenario" in frame.frame_errors(q, good, pick_chapter=True)[0]
    assert frame.frame_errors(q, {**good, "scenario": "support"}, pick_chapter=True) == []
    assert any("longer than" in e for e in frame.frame_errors(q, {**good, "beat": "word " * 30}))


def test_the_key_covers_the_chapter_placed_by_domain():
    dev = question(kind="developer", section="Applications and Integration")
    keys = {frame.input_key(dev, None, c) for c in ("", "dev-api", "dev-release")}
    assert len(keys) == 3
    # A chapter claiming a paragraph is no domain chapter: not in the key.
    assert frame.input_key(in_chapter(), None, "support") == frame.input_key(in_chapter(), None, "")


def test_a_seed_record_with_a_beat_needs_no_frame():
    q = in_chapter()
    seed = {"origin": "seed", "stage": "build", "beat": "Hand-written.", "text_hash": text_hash(q)}
    assert is_current("frame", q, Records(story=seed))
    assert not is_current("frame", q, Records(story={**seed, "beat": ""}))


# ---------- a job with the steps switched off ----------


@pytest.mark.anyio
async def test_a_full_job_frames_the_question_and_composes_verdicts_from_the_key(monkeypatch):
    monkeypatch.setattr(hold, "DISABLED", OFF)
    q = sentinel_question(section=TAGGABLE)
    mongo, ica = FakeMongo([q]), ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"]], "full")
    assert (job.failed, job.errors) == (0, [])
    assert ica.calls == ["objectives", "decompose", "background", "analogy", "frame", "flow", "option_flows"]

    db = mongo.get_default_database()
    story = db["question_story"].docs[0]
    tags = db["question_objectives"].docs[0]
    assert (story["origin"], story["stage"], story["scenario"]) == ("frame", "build", "pipeline")
    assert story["order"] == ICA_ORDER + difficulty_of(tags)
    assert story["beat"] and story["frame_input_key"] and (story["win"], story["fail"]) == ("", "")

    doc = db["game_question"].docs[0]
    assert doc["public"]["beat"] == story["beat"] and doc["stage"] == "build"
    assert doc["public"]["requirements"] == []
    key = doc["key"]
    assert [o["verdict"] for o in key["outcomes"]] == ["incorrect", "correct"]
    assert [o["impact"] for o in key["outcomes"]] == ["failure", "success"]
    for o in key["outcomes"]:
        assert o["consequence"] == o["misconception"] == o["reason"] == o["finding"] == ""
        assert o["beats"] == [] and o["gaps"] == []
    assert (key["win"], key["fail"], key["rule"], key["answer_requirements"]) == ("", "", "", [])
    assert key["resolution_flow"]["nodes"] == [] and "highlights" not in key
    # The review (the question's explanation) stays.
    assert "SENTINEL-EXPLANATION" in str(key["review"])
    assert "SENTINEL" not in str(doc["public"])

    # Run again: nothing is missing.
    again = ScriptedIca()
    await run_job(mongo, again, [q["_id"]], "full", only_missing=True)
    assert again.calls == []


@pytest.mark.anyio
async def test_a_usable_story_record_keeps_its_place_and_gets_the_beat(monkeypatch):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    # Written with every step on: the story step placed it.
    await run_job(mongo, ScriptedIca(), [q["_id"]], "full")
    db = mongo.get_default_database()
    placed = dict(db["question_story"].docs[0])
    assert placed["origin"] == "ica"

    monkeypatch.setattr(hold, "DISABLED", OFF)
    ica = ScriptedIca(frame=[reply({"stage": "incident", "beat": "Runs keep editing files before review."})])
    await run_job(mongo, ica, [q["_id"]], "frame")
    story = db["question_story"].docs[0]
    assert ica.calls == ["frame"]
    assert (story["stage"], story["order"], story["origin"]) == (
        placed["stage"], placed["order"], "ica"
    )
    assert story["beat"] == "Runs keep editing files before review."
    assert db["game_question"].docs[0]["public"]["beat"] == story["beat"]
