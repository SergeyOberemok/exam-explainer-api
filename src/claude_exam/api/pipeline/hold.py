"""Questions held out of the game until they are processed by hand.

An import with `manual=true` stores its questions with `pipeline_mode: "manual"` and starts
no job: the questions are processed one by one from the evaluation page. While held, a
question is not playable (`game.domain.is_playable`; its game document is `held`) and the backfills
leave it alone unless asked (`include_manual`). It is released (the field removed) as soon
as a real run leaves none of its steps missing (`HoldService.release_if_ready`, `hold_service.py`), or by
hand (`POST /evaluate/questions/{id}/release`).
"""

FIELD = "pipeline_mode"
MANUAL = "manual"
# Matches every question that is not held (also those without the field).
NOT_HELD: dict = {FIELD: {"$ne": MANUAL}}
HELD: dict = {FIELD: MANUAL}
# Steps of the "full" job a held question may still lack when it is released: the
# play-out, the keywords, the answer steps, the background, the analogy with its payoff and the visual
# entities, which the game document (`compose.py`, the last step) can do without. It needs every other one.
# The story, beat and resolution are listed too: since 2026-12-20 they can be switched off
# (the frame step writes the story record, compose builds the verdicts from the key), and
# a held question is released without them only while they are off (an "on" step stays
# needed by compose).
OPTIONAL_STAGES: frozenset[str] = frozenset(
    {
        "story",
        "beat",
        "resolve",
        "playout",
        "option_flows",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "entities",
        "highlights",
        "case",
        "explainer",
    }
)


def parse_disabled(value: str) -> frozenset[str]:
    """The steps a `PIPELINE_DISABLED_STEPS` value names; ValueError for a step that is
    not optional (a required one would leave the game document without its inputs)."""
    names = frozenset(s.strip() for s in value.split(",") if s.strip())
    wrong = names - OPTIONAL_STAGES
    if wrong:
        raise ValueError(
            f"PIPELINE_DISABLED_STEPS may name only optional steps "
            f"({', '.join(sorted(OPTIONAL_STAGES))}), got {', '.join(sorted(wrong))}"
        )
    return names


# The user's choice (2026-12-20): the steps whose results were barely read are off.
DEFAULT_DISABLED = "highlights,story,beat,resolve,playout"


def _from_settings() -> frozenset[str]:
    from claude_exam.api.config import get_settings

    try:
        value = get_settings().pipeline_disabled_steps
    except Exception:  # no settings (a script or test without .env): the default
        value = DEFAULT_DISABLED
    return parse_disabled(value)


# Optional steps switched off (`Settings.pipeline_disabled_steps`, read once). Read it as
# `hold.DISABLED` (not imported by name) so tests can replace it.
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
