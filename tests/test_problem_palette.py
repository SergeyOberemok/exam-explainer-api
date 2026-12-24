"""The palette copy matches the game's, so the capability map has the crates' colours."""

import re
from pathlib import Path

import pytest

from claude_exam.api.catalogs.palette import PALETTE, hex_of

GAME_USS = (
    Path(__file__).resolve().parents[2]
    / "exam-cards-game"
    / "Assets"
    / "UI"
    / "PickOne"
    / "ProblemPalette.uss"
)


def test_palette_shape():
    assert len(PALETTE) == 128
    assert len(set(PALETTE)) == len(PALETTE)
    assert all(re.fullmatch(r"[0-9a-f]{6}", h) for h in PALETTE)


def test_hex_of():
    assert hex_of(-1) == ""
    assert hex_of(0) == PALETTE[0] == "cfe3ff"
    assert hex_of(len(PALETTE)) == PALETTE[0]


@pytest.mark.skipif(not GAME_USS.exists(), reason="the game repository is not next to this one")
def test_palette_matches_the_game():
    uss = GAME_USS.read_text(encoding="utf8")
    game = {int(slot): hex_ for slot, hex_ in re.findall(r"--problem-(\d+): #([0-9a-f]{6})", uss)}
    assert [game[i] for i in range(len(game))] == list(PALETTE)
