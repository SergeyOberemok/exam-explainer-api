"""The icon catalog. Icons are picked by no step of their own: compose draws them from
the vault's entity catalog (`tests/test_entity_catalog.py`); only flow nodes are picked by
the flow prompts, from the pickable keys."""

from claude_exam.api.catalogs.icons import (
    ICON_KEYS,
    ICONS,
    KIND_FALLBACK,
    PICKABLE,
    TYPE_ALTERNATES,
    TYPE_FALLBACK,
    known,
)
from claude_exam.api.pipeline.stages import STAGES
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.pipeline.steps.flow import icon_keys


def test_catalog_is_consistent():
    assert len(ICON_KEYS) == len(ICONS) > 100
    assert all(icon.meaning and icon.lucide for icon in ICONS)
    assert set(KIND_FALLBACK) == {"actor", "object", "action"}
    assert known("subagent") == "subagent"
    assert known("nope") is None and known(None) is None and known(3) is None


def test_every_type_has_alternates_starting_with_its_fallback():
    assert set(TYPE_ALTERNATES) == set(TYPE_FALLBACK)
    for kind, options in TYPE_ALTERNATES.items():
        assert options[0] == TYPE_FALLBACK[kind] and len(set(options)) == len(options) > 2
        assert set(options) <= ICON_KEYS


def test_the_flow_prompts_offer_only_the_pickable_keys():
    block = icon_keys()
    assert all(f"- {icon.key}: {icon.meaning}" in block for icon in PICKABLE)
    # Keys only the entity catalog gives are never offered, so adding one keeps every
    # flow step's input key.
    unpicked = [icon for icon in ICONS if not icon.pick]
    assert unpicked and not any(f"- {icon.key}:" in block for icon in unpicked)


def test_no_job_picks_icons_through_a_model():
    assert "icons" not in STEPS
    assert all("icons" not in stages for stages in STAGES.values())
