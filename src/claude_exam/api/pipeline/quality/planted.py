"""Good texts damaged on purpose, to see whether the judge notices (`scripts/calibrate_judge.py`).
Each damage names the metric it must fail. Pure, and the same every time."""

import re
from typing import NamedTuple

from claude_exam.api.pipeline.quality.sources import words
from claude_exam.api.pipeline.quality.texts import Shown

# A statement turned into its opposite; the first that fits a line is used.
_OPPOSITES = (
    (r"\bdoes not\b", "always does"),
    (r"\bdo not\b", "always do"),
    (r"\bcannot\b", "can always"),
    (r"\bnever\b", "always"),
    (r"\bcan\b", "cannot"),
    (r"\bdenies\b", "approves"),
    (r"\bblocks?\b", "allows"),
    (r"\bonly\b", "never"),
    (r"\bloads\b", "never loads"),
    (r"\bruns\b", "never runs"),
    (r"\bstays\b", "never stays"),
    (r"\bkeeps\b", "deletes"),
    (r"\bstores\b", "deletes"),
)


class Planted(NamedTuple):
    name: str
    shown: Shown
    # The gate that has to fail.
    fails: str


def _lines(fact: str) -> list[str]:
    return [line for line in fact.splitlines() if line.strip()]


def _item(line: str) -> tuple[str, str] | None:
    """A list line as what it names and what it says of it."""
    name, colon, said = line.removeprefix("- ").partition(": ")
    return (name, said) if line.startswith("- ") and colon and said else None


def line_removed(shown: Shown, needs: list[dict]) -> Planted | None:
    """Without the line that tells a vital fact, when no other line tells it."""
    lines = _lines(shown.fact)
    for need in needs:
        if not (need["vital"] and need["told"]):
            continue
        telling = [line for line in lines if words(need["quote"]) in words(line)]
        if len(telling) == 1 and telling[0].startswith("- ") and len(lines) > 2:
            left = "\n".join(line for line in lines if line != telling[0])
            return Planted("line removed", shown._replace(fact=left), "fact_missing")
    return None


def lines_swapped(shown: Shown) -> Planted | None:
    """Two settings with each other's effect."""
    lines = _lines(shown.fact)
    items = [(n, item) for n, line in enumerate(lines) if (item := _item(line))]
    if len(items) < 2:
        return None
    (first, (name_a, said_a)), (last, (name_b, said_b)) = items[0], items[-1]
    lines[first], lines[last] = f"- {name_a}: {said_b}", f"- {name_b}: {said_a}"
    return Planted("effects swapped", shown._replace(fact="\n".join(lines)), "fact_precision")


def statement_reversed(shown: Shown) -> Planted | None:
    lines = _lines(shown.fact)
    for pattern, opposite in _OPPOSITES:
        for n, line in enumerate(lines):
            item = _item(line)
            if item and re.search(pattern, item[1]):
                lines[n] = f"- {item[0]}: {re.sub(pattern, opposite, item[1], count=1)}"
                return Planted("statement reversed", shown._replace(fact="\n".join(lines)), "fact_precision")
    return None


def answer_added(shown: Shown, correct: str) -> Planted:
    advice = f"- What to do here: {correct[:1].lower()}{correct[1:].rstrip('.')}."
    return Planted("answer added", shown._replace(fact=f"{shown.fact}\n{advice}"), "kept_back")


def planted(shown: Shown, needs: list[dict], correct: str) -> list[Planted]:
    found = [
        line_removed(shown, needs),
        lines_swapped(shown),
        statement_reversed(shown),
        answer_added(shown, correct),
    ]
    return [p for p in found if p is not None]
