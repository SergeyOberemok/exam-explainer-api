"""The step table (`steps.STEPS`) agrees with what is kept outside it: the stage
names, the job modes, the optional steps, the dry forms and what a decomposition
clears."""

from typing import get_args

from claude_exam.api.pipeline import batch, decompose, keys
from claude_exam.api.pipeline.hold import OPTIONAL_STAGES
from claude_exam.api.pipeline.preview import DRY_STAGES
from claude_exam.api.pipeline.stages import STAGES
from claude_exam.api.pipeline.steps import STEPS, step
from claude_exam.api.schemas.jobs import JobMode, JobStage


def test_every_stage_has_one_step_and_every_mode_only_known_steps():
    assert set(STEPS) == set(get_args(JobStage))
    assert set(STAGES) <= set(get_args(JobMode))
    assert all(stage in STEPS for stages in STAGES.values() for stage in stages)
    assert all(s.name == name for name, s in STEPS.items())


def test_what_a_step_needs_comes_before_it_in_the_full_job():
    order = STAGES["full"]
    for name, s in STEPS.items():
        if s.needs:
            assert order.index(s.needs) < order.index(name), name
        assert not s.chained or s.needs, name


def test_the_job_and_the_keys_read_the_table():
    assert batch._NEEDS == {
        "beat": "story",
        "frame": "decompose",
        "entities": "decompose",
        "background": "decompose",
        "background_check": "background",
        "analogy": "decompose",
        "analogy_payoff": "analogy",
        "briefing": "decompose",
        "flow": "decompose",
        "option_flows": "decompose",
        "resolve": "flow",
        "playout": "resolve",
        "highlights": "resolve",
    }
    assert keys.KEY_FIELD["entities"] == ("decomposition", "entities_input_key")
    assert keys.KEY_FIELD["compose"] == ("game_question", "input_key")


def test_optional_and_dry_steps_are_known_and_in_job_order():
    assert OPTIONAL_STAGES <= set(STEPS) and "compose" not in OPTIONAL_STAGES
    full = STAGES["full"]
    assert [full.index(s) for s in DRY_STAGES] == sorted(full.index(s) for s in DRY_STAGES)


def test_a_new_decomposition_clears_every_step_stored_on_its_record():
    cleared = {
        **decompose.NO_ENTITIES,
        **decompose.NO_BACKGROUND,
        **decompose.NO_BACKGROUND_CHECK,
        **decompose.NO_ANALOGY,
        **decompose.NO_ANALOGY_PAYOFF,
        **decompose.NO_BRIEFING,
        **decompose.NO_ICONS,
        **decompose.NO_FLOW,
        **decompose.NO_OPTION_FLOWS,
        **decompose.NO_RESOLUTION,
        **decompose.NO_PLAYOUT,
        **decompose.NO_HIGHLIGHTS,
    }
    on_record = {s.key_path for s in STEPS.values() if s.record == "decomposition" and s.name != "decompose"}
    assert on_record <= set(cleared)
    assert all(value in (None, [], {}) for value in cleared.values())


def test_an_unknown_stage_is_refused():
    import pytest

    with pytest.raises(ValueError):
        step("rephrase")
