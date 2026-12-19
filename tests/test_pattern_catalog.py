import importlib.util
import sys
from pathlib import Path

from claude_exam.api import pattern_catalog as pc
from claude_exam.api.game.card_findings import FindingsIndex, game_pattern
from claude_exam.api.icon_catalog import ICONS, PICKABLE

ROOT = Path(__file__).resolve().parents[1]


def classifier():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "classify_patterns", ROOT / "scripts" / "classify_patterns.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_catalog_names_every_label_the_classifier_gives():
    assert {p.key for p in pc.PATTERNS} == set(classifier().TAGS)


def test_pattern_icons_are_in_the_icon_catalog_but_never_offered_to_a_model():
    keys = {i.key for i in ICONS}
    picked = {i.key for i in PICKABLE}
    for p in pc.PATTERNS:
        assert p.icon in keys and p.icon not in picked


def test_an_unknown_label_gets_a_title_from_its_key_and_no_icon():
    pattern = game_pattern("pattern/new-shape")
    assert (pattern.key, pattern.title, pattern.icon, pattern.summary) == (
        "new-shape", "New shape", "", ""
    )
    assert game_pattern("pattern/near-twin").title == "Near twin"


def test_patterns_come_once_each_in_display_order():
    index = FindingsIndex(
        tags={"q": ["support", "pattern/evident", "pattern/near-twin", "pattern/evident", "pattern/"]}
    )
    assert index.patterns("q") == ["pattern/near-twin", "pattern/evident"]
