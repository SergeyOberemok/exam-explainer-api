"""Switching optional pipeline steps off (`PIPELINE_DISABLED_STEPS`, `switches.DISABLED`)."""

import asyncio

import pytest

from claude_exam.api.pipeline import switches
from claude_exam.api.pipeline.errors import StepDisabled
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stages import missing_stages, stages_of
from claude_exam.api.pipeline.stores import Stores
from test_jobs import TAGGABLE, FakeMongo, ScriptedIca, in_chapter, run_job


def test_only_optional_steps_can_be_switched_off():
    assert switches.parse_disabled(" option_flows , ") == {"option_flows"}
    assert switches.parse_disabled("") == frozenset()
    for required in ("frame", "objectives", "decompose", "flow", "briefing", "compose"):
        with pytest.raises(ValueError, match=required):
            switches.parse_disabled(f"option_flows,{required}")


def test_the_removed_steps_are_ignored_with_a_warning(caplog):
    """An environment written while they could be switched off still starts the API."""
    assert switches.parse_disabled("highlights,story,beat,resolve,playout,option_flows") == {"option_flows"}
    assert "removed steps" in caplog.text and "playout" in caplog.text


@pytest.mark.anyio
async def test_a_switched_off_step_is_not_run_not_needed_and_refused(monkeypatch):
    monkeypatch.setattr(switches, "DISABLED", frozenset({"option_flows"}))
    assert "option_flows" not in stages_of("full")
    assert stages_of("option_flows") == ("compose",)

    q = in_chapter(section=TAGGABLE)
    mongo, script = FakeMongo([q]), ScriptedIca()
    job = await run_job(mongo, script, [q["_id"]], "full")
    assert (job.failed, job.errors) == (0, []) and "option_flows" not in script.calls
    db = mongo.get_default_database()
    stores = Stores.from_db(db)
    assert await missing_stages("full", stores, q) == []

    service = PipelineService(stores, JobRepository.from_db(db), script, asyncio.Semaphore(1))
    with pytest.raises(StepDisabled):
        await service.run_step("option_flows", q)
    with pytest.raises(StepDisabled):
        await service.backfill("option_flows", "claude-sonnet-5-5", label="x")
