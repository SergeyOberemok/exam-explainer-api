"""The rules a finding follows (pure). Titles are Obsidian page names in the vault, so they
follow `scripts/qlib.py` `safe_filename`/`page_name` (`tests/test_findings.py` pins the two
together), and a question title may not be the name of a page the vault builds."""

import re

from claude_exam.api.objective_catalog import OBJECTIVES
from claude_exam.api.scenario_catalog import COMPANY, SCENARIOS

# Characters `qlib.safe_filename` removes: illegal on Windows or awkward in wikilinks.
_FORBIDDEN = re.compile(r'[\\/:*?"<>|\[\]#^\x00-\x1f]')
# A tag as the vault writes them: kebab-case, optionally nested with "/".
_TAG = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")
# Pages `build_wiki.py` always writes (`qlib.WIKI_FIXED_PAGES`).
FIXED_PAGES = ("index", "log", "Misconceptions", "CLAUDE")


def title_faults(title: str) -> list[str]:
    """Why `title` cannot be a page name (empty when it can)."""
    if not title.strip():
        return ["is empty"]
    faults = []
    if _FORBIDDEN.search(title):
        faults.append('holds one of \\ / : * ? " < > | [ ] # ^')
    if title != re.sub(r"\s+", " ", title).strip():
        faults.append("has leading, trailing or repeated spaces")
    if title.endswith(".") or title.lower().endswith(".md"):
        faults.append("ends in '.' or '.md'")
    return faults


def tag_faults(tags: list[str]) -> list[str]:
    faults = [f"tag {t!r} is not kebab-case" for t in tags if not _TAG.fullmatch(t)]
    if len(set(tags)) != len(tags):
        faults.append("a tag is listed twice")
    return faults


def reserved_titles() -> set[str]:
    """The page names the vault builds from the catalogs (lower case): a question note may
    not share one, since Obsidian resolves links by name."""
    names = {*FIXED_PAGES, COMPANY, *(s.title for s in SCENARIOS), *(o.title for o in OBJECTIVES)}
    return {n.lower() for n in names}


def key_of(title: str, taken: set[str]) -> str:
    """A stable key for a new problem: its title as a slug, made unique against `taken`."""
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "problem"
    key, n = base, 2
    while key in taken:
        key, n = f"{base}-{n}", n + 1
    return key
