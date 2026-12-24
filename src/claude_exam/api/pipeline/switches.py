"""Which pipeline steps are optional, and which `PIPELINE_DISABLED_STEPS` switches off."""

import logging

from claude_exam.api.core.config import PipelineSettings

logger = logging.getLogger(__name__)

# Steps the game document (`compose.py`, the last step of the "full" job) can do without: a
# held question may still lack them when it is released, and they can be switched off.
OPTIONAL_STAGES: frozenset[str] = frozenset(
    {
        "option_flows",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "entities",
        "case",
        "explainer",
    }
)
# Steps that no longer exist. A setting written while they could be switched off may still
# name them: that is what the setting asks for, so it is no fault.
REMOVED_STAGES: frozenset[str] = frozenset({"story", "beat", "resolve", "playout", "highlights"})


def parse_disabled(value: str) -> frozenset[str]:
    """The steps a `PIPELINE_DISABLED_STEPS` value names; ValueError for a step that is
    not optional (a required one would leave the game document without its inputs)."""
    names = frozenset(s.strip() for s in value.split(",") if s.strip())
    gone = names & REMOVED_STAGES
    if gone:
        logger.warning("PIPELINE_DISABLED_STEPS names removed steps, ignored: %s", ", ".join(sorted(gone)))
    wrong = names - OPTIONAL_STAGES - gone
    if wrong:
        raise ValueError(
            f"PIPELINE_DISABLED_STEPS may name only optional steps "
            f"({', '.join(sorted(OPTIONAL_STAGES))}), got {', '.join(sorted(wrong))}"
        )
    return names - gone


def _from_settings() -> frozenset[str]:
    return parse_disabled(PipelineSettings().pipeline_disabled_steps)


# Optional steps switched off (`PipelineSettings.pipeline_disabled_steps`, read once). Read it
# as `switches.DISABLED` (not imported by name) so tests can replace it.
DISABLED: frozenset[str] = _from_settings()


def is_disabled(stage: str) -> bool:
    return stage in DISABLED


def enabled(stages):
    """`stages` without the switched-off ones, in order."""
    return tuple(s for s in stages if s not in DISABLED)
