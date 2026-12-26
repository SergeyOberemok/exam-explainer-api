"""The numbered sources a verdict may rest on, and whether a quote stands in one.

Ids say where a source is from: `Q` a sentence of the question, `F` the feedback of an
answer, `X` a sentence of the explanation, `C` a fact of the catalog, `D` a passage of the
documentation. The answers themselves are no source: a wrong one states false things."""

import re
from typing import NamedTuple

from claude_exam.api.catalogs.feature_facts import features
from claude_exam.api.content.records import matches
from claude_exam.api.content.source import explained_text, source_parts
from claude_exam.api.questions.domain import letter
from claude_exam.api.questions.normalization import clean_plain

DOCUMENTATION = ("C", "D")
FROM_QUESTION = ("Q", "F", "X")

_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_WORDS = re.compile(r"[a-z0-9]+")
_REFERENCES = re.compile(r"\s*References?:\s*https?://.*", re.DOTALL)
# The address of a Markdown link: a reader who copies the sentence leaves it out.
_ADDRESS = re.compile(r"\]\([^)\s]*\)?")
# Fewer words than this prove nothing.
MIN_QUOTE_WORDS = 3


class Source(NamedTuple):
    id: str
    kind: str
    text: str
    url: str = ""
    section: str = ""


def words(text: str) -> str:
    """The text as its words in order, " a b c ": marks, quotes, case and line breaks are how a
    source is written, not what it says."""
    return f" {' '.join(_WORDS.findall(text.lower()))} "


def stands_in(quote: str, text: str) -> bool:
    """Whether the quote's words stand in the text in this order, with or without the addresses
    of its links."""
    if len(words(quote).split()) < MIN_QUOTE_WORDS:
        return False
    bare_quote, bare_text = (words(_ADDRESS.sub("] ", t)) for t in (quote, text))
    return words(quote) in words(text) or (bool(bare_quote.strip()) and bare_quote in bare_text)


def sentences(text: str) -> list[str]:
    """The sentences of a text that say something (a stray mark or "Yes." is none)."""
    return [s.strip() for s in _SENTENCES.split(text) if len(_WORDS.findall(s.lower())) >= 2]


def passages_of(doc: dict, evidence: dict | None) -> list[dict]:
    return (evidence or {}).get("passages") or [] if matches(evidence, doc) else []


def sources_of(doc: dict, evidence: dict | None) -> list[Source]:
    """Every source of a question, numbered in a fixed order: the same question, catalog and
    passages always give the same ids."""
    paragraph, stem, _answers = source_parts(doc)
    prompt = doc.get("prompt") or {}
    explanation = _REFERENCES.sub("", clean_plain(prompt.get("explanation") or ""))
    found = [
        Source(f"Q{n}", "question", s)
        for n, s in enumerate(sentences("\n".join(t for t in (paragraph, stem) if t)), start=1)
    ]
    found += [
        Source(f"F{letter(i)}", "feedback", clean_plain(f))
        for i, f in enumerate(prompt.get("feedbacks") or [])
        if f and f.strip()
    ]
    found += [Source(f"X{n}", "explanation", s) for n, s in enumerate(sentences(explanation), start=1)]
    asked = explained_text(doc)
    facts = [(fact, f.source) for f in features() if f.pattern.search(asked) for fact in f.facts]
    found += [Source(f"C{n}", "catalog", fact, url) for n, (fact, url) in enumerate(facts, start=1)]
    found += [
        Source(f"D{n}", "documentation", p["text"], p["url"], p["section"])
        for n, p in enumerate(passages_of(doc, evidence), start=1)
    ]
    return found


def is_from(source_id: str, kinds: tuple[str, ...]) -> bool:
    return source_id[:1] in kinds


def sources_block(sources: list[Source]) -> str:
    lines = []
    for s in sources:
        where = f" ({s.url}{', ' + s.section if s.section else ''})" if s.url else ""
        lines.append(f"[{s.id}] {s.kind}{where}: {s.text}")
    return "SOURCES\n" + "\n".join(lines)


def cite_error(source_id: str, quote: str, by_id: dict[str, Source]) -> str:
    """What is wrong with a citation, or ""."""
    if source_id not in by_id:
        return f"there is no source {source_id!r}"
    if not stands_in(quote, by_id[source_id].text):
        return (
            f"{quote!r} does not stand in {source_id}: copy at least {MIN_QUOTE_WORDS} words of it exactly, "
            "without leaving words out"
        )
    return ""
