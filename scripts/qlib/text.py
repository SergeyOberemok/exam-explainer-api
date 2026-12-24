"""Text as the notes write it: Markdown and YAML escapes, titles, file names and links."""

import json
import re

SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def norm(s):
    return re.sub(r"\W+", "", s.replace("==", "")).lower()


def yq(s):
    """Escape a string for use inside a YAML double-quoted scalar."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def plain(s):
    return (s or "").replace("\r\n", "\n").strip()


_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)


_TAG_OPEN = re.compile(r"(?<!\\)<(?=[A-Za-z/])")


def md(s):
    """Prose for a note: a `<` that Obsidian would read as the start of an HTML tag (and
    hide, with what follows) is escaped. Code spans and fences are left as they are."""
    parts = _CODE.split(plain(s))  # odd items are the code
    return "".join(p if i % 2 else _TAG_OPEN.sub(r"\\<", p) for i, p in enumerate(parts))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "so",
    "and",
    "in",
    "for",
    "that",
    "with",
    "is",
    "are",
    "on",
    "by",
    "or",
    "it",
    "its",
    "this",
    "as",
    "at",
    "from",
    "which",
    "when",
    "than",
    "has",
    "have",
}


def make_title(stem, limit=70):
    """First clause of the stem, cut at a word boundary."""
    s = re.sub(r"\s+", " ", plain(stem))
    s = re.split(r"(?<=[.?;!])\s|\s—\s", s, maxsplit=1)[0]
    s = s.rstrip(".?;!").replace("/", " ").replace("\\", " ")
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0]
    words = s.strip(" ,:-–—").split(" ")
    while len(words) > 1 and words[-1].lower().strip(",:;") in STOPWORDS:
        words.pop()  # do not end a title on a dangling article/preposition
    return " ".join(words).strip(" ,:-–—") or "Untitled question"


def safe_filename(name):
    """Remove characters illegal on Windows or awkward in wikilinks."""
    name = re.sub(r'[\\/:*?"<>|\[\]#^]', "", name)
    name = re.sub(r"[\x00-\x1f]", "", name)
    return re.sub(r"\s+", " ", name).strip().rstrip(". ")


def folder_ok(folder):
    """True if `folder` is a single plain directory name (no separators, drive, '..')."""
    f = str(folder)
    return bool(f) and f == safe_filename(f) and f not in (".", "..")


def page_name(title):
    """The file name (and so the wikilink target) of a wiki page with this title."""
    return safe_filename(title or "")


def link(title):
    name = page_name(title)
    return f"[[{name}]]" if name else ""
