"""Questions held out of the game until they are processed by hand.

An import with `manual=true` stores its questions with `pipeline_mode: "manual"` and starts
no job: the questions are processed one by one from the evaluation page. While held, a
question is not playable (`game.domain.is_playable`; its game document is `held`) and the backfills
leave it alone unless asked (`include_manual`). It is released (the field removed) as soon
as a real run leaves none of its steps missing (`HoldService.release_if_ready`, `hold_service.py`), or by
hand (`POST /evaluate/questions/{id}/release`).
"""

import logging

from claude_exam.api.config import PipelineSettings

logger = logging.getLogger(__name__)

FIELD = "pipeline_mode"
MANUAL = "manual"
# Matches every question that is not held (also those without the field).
NOT_HELD: dict = {FIELD: {"$ne": MANUAL}}
HELD: dict = {FIELD: MANUAL}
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
# as `hold.DISABLED` (not imported by name) so tests can replace it.
DISABLED: frozenset[str] = _from_settings()


def is_disabled(stage: str) -> bool:
    return stage in DISABLED


def enabled(stages):
    """`stages` without the switched-off ones, in order."""
    return tuple(s for s in stages if s not in DISABLED)


def is_held(doc: dict) -> bool:
    return doc.get(FIELD) == MANUAL


def with_hold(query: dict, include_manual: bool) -> dict:
    """A backfill's question filter, without held questions unless `include_manual`."""
    return query if include_manual else {**query, **NOT_HELD}
