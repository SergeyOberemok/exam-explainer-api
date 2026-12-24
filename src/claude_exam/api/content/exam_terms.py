"""Checks on a text a model writes from a question: it keeps the question's numbers
(`lost_numbers`, the decomposition gate) and does not widen its claims (`widened`, the
beat gate).
"""

import re

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

# Words that state a number: a text written from the question may give it as digits
# ("wrong about half the time" became "about 50% wrong", and the gate refused the
# decomposition on every retry, since the model's reply repeats).
NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "one": ("1",),
    "two": ("2",),
    "three": ("3",),
    "four": ("4",),
    "five": ("5",),
    "six": ("6",),
    "seven": ("7",),
    "eight": ("8",),
    "nine": ("9",),
    "ten": ("10",),
    "eleven": ("11",),
    "twelve": ("12",),
    "dozen": ("12",),
    "thirteen": ("13",),
    "fourteen": ("14",),
    "fifteen": ("15",),
    "sixteen": ("16",),
    "seventeen": ("17",),
    "eighteen": ("18",),
    "nineteen": ("19",),
    "twenty": ("20",),
    "thirty": ("30",),
    "forty": ("40",),
    "fifty": ("50",),
    "sixty": ("60",),
    "seventy": ("70",),
    "eighty": ("80",),
    "ninety": ("90",),
    "hundred": ("100",),
    "thousand": ("1000", "1,000"),
    "half": ("50",),
    "quarter": ("25",),
    "twice": ("2",),
    "double": ("2",),
    "triple": ("3",),
}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)

# "<a|one|2> <unit> and a half" states n.5 ("within a second and a half" became "1.5
# seconds", and the gate refused the decomposition on every retry); "half a <unit>" 0.5.
_AND_A_HALF = re.compile(
    r"\b(an?|\d+|" + "|".join(NUMBER_WORDS) + r")\s+(?:[a-z-]+\s+)?and\s+a\s+half\b",
    re.IGNORECASE,
)
_HALF_A = re.compile(r"\bhalf\s+an?\b", re.IGNORECASE)


def _whole(word: str) -> str | None:
    word = word.lower()
    if word in ("a", "an"):
        return "1"
    if word.isdigit():
        return word
    digits = NUMBER_WORDS.get(word, ())
    return digits[0] if digits else None


def _numbers(text: str) -> set[str]:
    """The numbers `text` states, as digits: its digits, its number words and its
    halves ("a second and a half" 1.5, "half an hour" 0.5)."""
    found = set(_NUMBER.findall(text))
    for word in _NUMBER_WORD.findall(text):
        found.update(NUMBER_WORDS[word.lower()])
    for word in _AND_A_HALF.findall(text):
        whole = _whole(word)
        if whole is not None:
            found.add(f"{whole}.5")
    if _HALF_A.search(text):
        found.add("0.5")
    return found


def lost_numbers(original: str, rewrite: str) -> list[str]:
    """The numbers `original` gives as digits that `rewrite` does not state, as digits
    or as a number word (`NUMBER_WORDS`)."""
    have = _numbers(rewrite)
    return [n for n in dict.fromkeys(_NUMBER.findall(original)) if n not in have]


# Words that turn "most" or "these" into "all": a text a model writes from the question
# may not use one the question does not (a rewrite said the agent posts "every" finding
# as definitive; the question says it posts "these", the false positives).
# "never" and "none" are left out: a rewrite says "never edits" for "does not edit".
_SWEEPING = re.compile(r"\b(every|everything|all|always)\b", re.IGNORECASE)


def widened(original: str, rewrite: str) -> list[str]:
    """The sweeping words (`_SWEEPING`) of `rewrite` that `original` does not use."""
    have = {w.lower() for w in _SWEEPING.findall(original)}
    return [w for w in dict.fromkeys(w.lower() for w in _SWEEPING.findall(rewrite)) if w not in have]
