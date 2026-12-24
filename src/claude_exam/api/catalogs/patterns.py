"""The question-shape patterns as the game shows them: a title, an icon key and a one-line
summary per `pattern/<key>` tag (`scripts/classify_patterns.py` labels the questions).

A pattern names a question's *shape* ("a wrong answer nearly copies a right one"), never
its fix, and the game shows it on the card before answering, by the user's decision: it is
the player's context, like the Reveal. Only the key, title, icon and this generic summary
leave the backend. The classifier ledger's per-question `options` (wrong letters) and `why`
are part of the key and never reach the game.

`PATTERNS` lists them in display order; `TAGS` in `classify_patterns.py` must name the same
keys (`tests/test_pattern_catalog.py`). An unknown label is still served, with a title made
from its key and no icon.
"""

from typing import NamedTuple

from claude_exam.api.catalogs.icons import known

PATTERN_PREFIX = "pattern/"


class PatternDef(NamedTuple):
    key: str
    title: str
    icon: str
    summary: str


PATTERNS: tuple[PatternDef, ...] = (
    PatternDef(
        "version-trap",
        "Version trap",
        "pattern-version-trap",
        "A wrong answer was true on an older model or API, not on the one named.",
    ),
    PatternDef(
        "near-twin",
        "Near twin",
        "pattern-near-twin",
        "A wrong answer nearly copies a right one; one clause decides.",
    ),
    PatternDef(
        "one-clause",
        "One clause",
        "pattern-one-clause",
        "A wrong pick reads as a sensible step but fails on one clause.",
    ),
    PatternDef(
        "read-the-trace",
        "Read the trace",
        "pattern-read-the-trace",
        "The evidence in the question rules out a tempting answer; read it closely.",
    ),
    PatternDef(
        "partial",
        "Partial fix",
        "pattern-partial",
        "A tempting answer makes the symptom go away but loses a guarantee.",
    ),
    PatternDef(
        "real-name-misused",
        "Real name, wrong role",
        "pattern-real-name-misused",
        "A wrong answer uses a real API or Claude Code name where it doesn't belong.",
    ),
    PatternDef(
        "evident",
        "Evident",
        "pattern-evident",
        "Some answers are bad practice on their face.",
    ),
)

BY_KEY: dict[str, PatternDef] = {p.key: p for p in PATTERNS}
ORDER: dict[str, int] = {p.key: i for i, p in enumerate(PATTERNS)}

assert len(BY_KEY) == len(PATTERNS), "pattern keys must be unique"
assert all(known(p.icon) for p in PATTERNS), "every pattern icon is in the icon catalog"


def is_pattern(tag: str) -> bool:
    return tag.startswith(PATTERN_PREFIX)


def key_of(tag: str) -> str:
    """`pattern/near-twin` -> `near-twin`."""
    return tag[len(PATTERN_PREFIX) :] if is_pattern(tag) else tag


def title_of(key: str) -> str:
    """The catalog title, or one made from the key ("new-shape" -> "New shape")."""
    known_def = BY_KEY.get(key)
    if known_def is not None:
        return known_def.title
    words = key.replace("/", " ").replace("-", " ").strip()
    return words[:1].upper() + words[1:]


def sort_key(tag: str) -> tuple[int, str]:
    key = key_of(tag)
    return (ORDER.get(key, len(PATTERNS)), key)
