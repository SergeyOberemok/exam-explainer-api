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


# A domain key of the capability map: a short slug.
_DOMAIN_KEY = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def resolve_ref(key_of_ref: dict[str, str], ref: str) -> str | None:
    """The problem key a capability map ref names: a key, else a title (any case)."""
    return key_of_ref.get(ref) or key_of_ref.get(ref.lower())


def capability_map_faults(cmap, key_of_ref: dict[str, str]) -> list[str]:
    """Why a pushed capability map (`PushedCapabilityMap`) cannot be stored (empty when it
    can). `key_of_ref` resolves a problem ref of the pass (its key, or its title in lower
    case) to its key. A problem of the pass the map does not place is not a fault."""
    faults: list[str] = []
    if not cmap.root.strip():
        faults.append("capability map: the root is empty")
    if not cmap.domains:
        faults.append("capability map: no domain")
    domain_keys: set[str] = set()
    domain_titles: set[str] = set()
    placed: dict[str, str] = {}
    for d in cmap.domains:
        where = f"capability map domain {d.key!r}"
        if not _DOMAIN_KEY.fullmatch(d.key):
            faults.append(f"{where}: the key is not a kebab-case slug")
        if d.key in domain_keys:
            faults.append(f"{where}: key used twice")
        domain_keys.add(d.key)
        if not d.title.strip():
            faults.append(f"{where}: the title is empty")
        elif d.title.lower() in domain_titles:
            faults.append(f"{where}: title {d.title!r} used twice")
        domain_titles.add(d.title.lower())
        if not d.capabilities:
            faults.append(f"{where}: no capability")
        cap_titles: set[str] = set()
        for c in d.capabilities:
            at = f"{where}, capability {c.title!r}"
            if not c.title.strip():
                faults.append(f"{where}: a capability title is empty")
            elif c.title.lower() in cap_titles:
                faults.append(f"{at}: title used twice in the domain")
            cap_titles.add(c.title.lower())
            if not c.problems:
                faults.append(f"{at}: places no problem")
            for ref in c.problems:
                key = resolve_ref(key_of_ref, ref)
                if key is None:
                    faults.append(f"{at}: no problem {ref!r} in the pass")
                elif key in placed:
                    faults.append(f"{at}: problem {ref!r} is already placed under {placed[key]!r}")
                else:
                    placed[key] = c.title
    seen: set[tuple[str, str]] = set()
    for r in cmap.relations:
        where = f"capability map relation {r.source!r} -> {r.target!r}"
        unknown = [k for k in (r.source, r.target) if k not in domain_keys]
        if unknown:
            faults.append(f"{where}: no domain {', '.join(map(repr, unknown))}")
        if r.source == r.target:
            faults.append(f"{where}: a domain cannot build on itself")
        if (r.source, r.target) in seen:
            faults.append(f"{where}: listed twice")
        elif (r.target, r.source) in seen and r.source != r.target:
            faults.append(f"{where}: the opposite relation is listed too (a domain builds on the other, not both)")
        seen.add((r.source, r.target))
    return faults
