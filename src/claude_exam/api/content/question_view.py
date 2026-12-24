"""The question as the steps that write pre-answer content may read it: without the key.

Everything a player can see before answering (the decomposition, its parts and
entities, the icons, the flow, the beat) is written from a `KeyFreeQuestion`. It has no field for the correct
answer, the feedback or the explanation, so a prompt builder that takes it cannot leak
them: only the objectives and the steps that see the key read the examination record itself.
"""

import re
from dataclasses import dataclass

from claude_exam.api.catalogs.kinds import has_chapters
from claude_exam.api.catalogs.scenarios import scenario_of, split_scenario
from claude_exam.api.core.text import normalize, squash
from claude_exam.api.questions.normalization import clean_plain, clean_question

_SENTENCE_END = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"'`(])")


@dataclass(frozen=True)
class KeyFreeQuestion:
    id: str
    section: str
    # The scenario paragraph ("" without one) and the question without it, cleaned.
    paragraph: str
    stem: str
    # The whole question as written (paragraph and stem), cleaned.
    question: str
    answers: tuple[str, ...]
    # Whether the paragraph is a chapter's (shared by several questions); the
    # decomposition prompt calls such a paragraph background.
    shared: bool
    # Whether the paragraph is background shared by several questions, a chapter's or
    # not: also any paragraph of a kind without chapters (the developer packs give one
    # paragraph to about seven questions). Only the stem's values are then required
    # (`stated_values`). Kept apart from `shared` so the prompts stay as they were.
    shared_paragraph: bool = False


def key_free(doc: dict) -> KeyFreeQuestion:
    """The key-free view of an `examination` record."""
    prompt = doc.get("prompt") or {}
    question = clean_question(prompt.get("question", ""))
    paragraph, stem = split_scenario(question)
    shared = scenario_of(doc) is not None
    return KeyFreeQuestion(
        id=str(doc.get("_id", "")),
        section=doc.get("section") or "",
        paragraph=paragraph,
        stem=stem,
        question=question,
        answers=tuple(clean_plain(a) for a in prompt.get("answers", [])),
        shared=shared,
        shared_paragraph=shared or (bool(paragraph) and not has_chapters(doc)),
    )


def as_view(question: "KeyFreeQuestion | dict") -> KeyFreeQuestion:
    """`question` as a view; a record is reduced to one first, so a helper that accepts
    either still reads only what the view holds."""
    return question if isinstance(question, KeyFreeQuestion) else key_free(question)


def the_ask(question: "KeyFreeQuestion | dict") -> str:
    """The question's own ask: the last sentence of the stem that ends with "?" ("" when
    it has none)."""
    sentences = _SENTENCE_END.split(squash(as_view(question).stem))
    asks = [s for s in sentences if s.endswith("?")]
    return asks[-1] if asks else ""


# What the question states that the player needs to read (the briefing shows it, the
# decomposition gate wants a scenario fact to carry it): a quoted
# name ("create_listing"), an identifier (stop_reason, settings.json, --max-turns,
# /compact) or a number.
_QUOTED = re.compile(r"[\"“]([^\"”]{2,40})[\"”]")
_IDENTIFIER = re.compile(r"(?<![\w/.-])(?:--?[a-z][\w-]+|/[a-z][\w-]+|[A-Za-z][\w-]*(?:[_.][\w-]+)+)")
# A number on its own: not part of a word or code ("80K", "5xx", "20th", "E-4013",
# "config-2026-07-01", "80_000").
_NUMBER = re.compile(r"(?<![\w.,-])\d+(?:[.,]\d+)*%?(?!\w)")
# A quoted name, not a quoted piece of code ("paths: [").
_NAME = re.compile(r"\w[\w .@/$-]*\w|\w")


def stated_values(question: KeyFreeQuestion | dict) -> list[str]:
    """The values the scenario paragraph and stem state, normalized, in order and once:
    quoted names of at most four words (not a key of quoted code), identifiers and
    numbers standing on their own. A paragraph shared by several questions (a chapter's,
    or a developer question's) is background: only the stem's values count then."""
    q = as_view(question)
    text = q.stem if q.shared_paragraph else f"{q.paragraph}\n{q.stem}"
    found: list[str] = []
    for match in _QUOTED.finditer(text):
        quoted = match.group(1)
        # A key in a code snippet ({"role": "system"}) is not a value the scenario states.
        key = text[match.end() :].lstrip().startswith(":")
        if not key and len(quoted.split()) <= 4 and _NAME.fullmatch(quoted.strip()):
            found.append(quoted)
    found += _IDENTIFIER.findall(text)
    found += _NUMBER.findall(text)
    seen: list[str] = []
    for value in found:
        value = normalize(value).strip("'")
        if len(value) >= 1 and value not in seen:
            seen.append(value)
    return seen


def names_value(text: str, value: str) -> bool:
    """Whether `text` (any form) states `value` (normalized) as a whole word. A number may
    touch a hyphen ("a 300-ticket set", "2026-07-01"), not another digit or a decimal
    ("300" is not in "3000" or "300.5"); a name may not ("max" is not in "--max-turns")."""
    if value[:1].isdigit():
        pattern = rf"(?<![\w.,]){re.escape(value)}(?![\w%]|[.,]\d)"
    else:
        pattern = rf"(?<![\w-]){re.escape(value)}(?![\w-])"
    return re.search(pattern, normalize(text)) is not None
