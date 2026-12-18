"""Text forms the API compares, stores and shows: whitespace squashed, the normalized
form the pipeline's checks compare, and previews cut to a length. Catalogs, the question
bank and the pipeline share it, so it lives above all of them."""

import re
from collections.abc import Iterable

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "`": ""})


def squash(text: str) -> str:
    """`text` with every run of whitespace made one space, trimmed."""
    return " ".join(text.split())


def truncate(text: str, limit: int, ellipsis: str = "...") -> str:
    """`text` cut to `limit` characters (then without trailing space, plus `ellipsis`)."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + ellipsis


def normalize(text: str) -> str:
    """Text as the checks compare it: lower case, straight quotes without backticks or
    double quotes, whitespace collapsed, no trailing punctuation."""
    text = text.translate(_QUOTES).replace('"', "").lower()
    return re.sub(r"\s+", " ", text).strip(" .,;:")


def content_words(text: str) -> set[str]:
    """The words of `text` (normalized) of at least four characters."""
    return {w for w in re.findall(r"[a-z0-9_'-]+", normalize(text)) if len(w) >= 4}


# The keywords' matching rule (`pipeline/highlights.py`; the game and `scripts/qlib.py`
# apply the same): case-insensitive, a phrase's words match with any whitespace between
# them, a match starts and ends at a word boundary, longer phrases first, a match
# overlapping one already taken skipped.


def phrase_pattern(phrase: str) -> re.Pattern | None:
    """The pattern of one phrase by the matching rule (None for an empty phrase)."""
    words = phrase.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def find_spans(text: str, phrases: Iterable[str]) -> list[tuple[int, int]]:
    """The (start, end) of every match of `phrases` in `text`, in text order: longer
    phrases first, a match overlapping one already taken skipped."""
    ordered = sorted({p.strip() for p in phrases if p and p.strip()}, key=lambda p: (-len(p), p.lower()))
    taken: list[tuple[int, int]] = []
    for phrase in ordered:
        pattern = phrase_pattern(phrase)
        if pattern is None:
            continue
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            taken.append((start, end))
    return sorted(taken)


