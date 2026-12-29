"""What the official documentation says about the settings, commands and files the
questions name (`feature_facts.json`).

The explainer (`pipeline/steps/explainer.py`) tells the player how these things work before
they answer. The model that writes it has no tools and can't look anything up, so the facts
reach it here, and the question's own explanation is only its second source (the user's
choice, 2026-12-24).

An entry has the `names` a question may write it by, its `facts` in plain words, the
documentation page they come from (`source`), and `checked` is the day all of them were
last compared with the pages. Entries exist for the developer questions of "Claude Code
configuration", "Context and sessions", "Automation and CI", "Hooks and permissions",
"Security and data", "Messages API",
"Cost and throughput", "Evaluation and release", "Structured output", "Prompt engineering", "MCP", "Tool use" and "Agents" (some from Anthropic's engineering articles or the MCP specification);
another category gets its own before its explainers are written. To change one, read its
page first: a changed fact outdates the explainers of the questions that name it.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import NamedTuple

_FILE = Path(__file__).with_name("feature_facts.json")


class Feature(NamedTuple):
    names: tuple[str, ...]
    facts: tuple[str, ...]
    source: str
    pattern: re.Pattern


def _pattern(names: list[str]) -> re.Pattern:
    """Finds any of the names as a whole: not "skill" in "skillful", but "CLAUDE.md" in
    "pos/CLAUDE.md"."""
    longest = sorted(names, key=len, reverse=True)
    return re.compile(rf"(?<![\w$-])(?:{'|'.join(map(re.escape, longest))})(?![\w-])", re.IGNORECASE)


@cache
def features() -> tuple[Feature, ...]:
    stored = json.loads(_FILE.read_text(encoding="utf-8"))
    return tuple(
        Feature(tuple(f["names"]), tuple(f["facts"]), f["source"], _pattern(f["names"]))
        for f in stored["features"]
    )


def facts_for(text: str) -> list[str]:
    """The documentation facts about everything `text` names, in the catalog's order."""
    # A question may write its marks around a name: `paths`, "paths".
    return [fact for f in features() if f.pattern.search(text) for fact in f.facts]
