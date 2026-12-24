"""Text forms the API compares, stores and shows: whitespace squashed, the normalized
form the pipeline's checks compare, and previews cut to a length. Catalogs, the question
bank and the pipeline share it, so it lives above all of them."""

import re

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


def phrase_pattern(phrase: str) -> re.Pattern | None:
    """Finds a phrase whatever its case and the whitespace between its words, from word
    boundary to word boundary (None for an empty phrase)."""
    words = phrase.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)
