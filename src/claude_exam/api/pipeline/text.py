"""Text forms the steps compare and store."""

import re

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "`": ""})


def squash(text: str) -> str:
    """`text` with every run of whitespace made one space, trimmed."""
    return " ".join(text.split())


def normalize(text: str) -> str:
    """Text as the checks compare it: lower case, straight quotes without backticks or
    double quotes, whitespace collapsed, no trailing punctuation."""
    text = text.translate(_QUOTES).replace('"', "").lower()
    return re.sub(r"\s+", " ", text).strip(" .,;:")


def content_words(text: str) -> set[str]:
    """The words of `text` (normalized) of at least four characters."""
    return {w for w in re.findall(r"[a-z0-9_'-]+", normalize(text)) if len(w) >= 4}
