"""Every pipeline step by name (`STEPS`), as its module declares it (`STEP`). The job runner
(`batch`), the input keys (`keys`), the switches and the dry run read this table, so a new
step is one module with a `STEP`, listed here, plus its name in `schemas.jobs.JobStage` (a
literal, so the API's schema names the steps) and its place in `stages.STAGES`.
`tests/test_steps.py` checks that these agree.
"""

from claude_exam.api.pipeline.schemas.jobs import JobStage
from claude_exam.api.pipeline.step import Step
from claude_exam.api.pipeline.steps import (
    analogy,
    analogy_payoff,
    background,
    background_check,
    briefing,
    case,
    compose,
    decompose,
    entities,
    explainer,
    flow,
    frame,
    grade,
    measure,
    needs,
    objectives,
    option_flows,
)

_MODULES = (
    objectives,
    frame,
    decompose,
    entities,
    background,
    background_check,
    analogy,
    analogy_payoff,
    briefing,
    flow,
    option_flows,
    case,
    explainer,
    grade,
    needs,
    measure,
    compose,
)

STEPS: dict[JobStage, Step] = {module.STEP.name: module.STEP for module in _MODULES}


def step(stage: str) -> Step:
    """The step named `stage`; ValueError for an unknown one."""
    try:
        return STEPS[stage]
    except KeyError:
        raise ValueError(f"unknown stage {stage!r}") from None
