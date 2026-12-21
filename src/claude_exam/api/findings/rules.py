"""The rules a finding follows (pure). Titles are Obsidian page names in the vault, so they
follow `scripts/qlib.py` `safe_filename`/`page_name` (`tests/test_findings.py` pins the two
together), and a question title may not be the name of a page the vault builds."""

import re
from typing import get_args

from claude_exam.api.objective_catalog import OBJECTIVES
from claude_exam.api.scenario_catalog import COMPANY, SCENARIOS
from claude_exam.api.schemas.findings import (
    ORDERED_RELATIONS,
    SYMMETRIC_RELATIONS,
    HubRelationType,
    ObjectiveRelationType,
)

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


def entity_catalog_faults(catalog) -> list[str]:
    """Why a pushed entity catalog (`EntityCatalog`) cannot be stored (empty when it can):
    keys are kebab-case and unique, every icon is in the icon catalog, a spelling (a name
    or an alias, after `text.normalize`) names one entity of its side (actions apart from
    the cast), and a `claude` entity has one icon."""
    from claude_exam.api.icon_catalog import ICON_KEYS
    from claude_exam.api.text import normalize

    faults: list[str] = []
    keys: set[str] = set()
    spellings: dict[tuple[bool, str], str] = {}
    for e in catalog.entities:
        where = f"entity {e.key!r}"
        if not _DOMAIN_KEY.fullmatch(e.key):
            faults.append(f"{where}: the key is not a kebab-case slug")
        if e.key in keys:
            faults.append(f"{where}: key used twice")
        keys.add(e.key)
        if not e.name.strip():
            faults.append(f"{where}: the name is empty")
        if not e.icons:
            faults.append(f"{where}: no icon")
        faults += [f"{where}: icon {i!r} is not in the icon catalog" for i in e.icons if i not in ICON_KEYS]
        if len(set(e.icons)) != len(e.icons):
            faults.append(f"{where}: an icon is listed twice")
        if e.kind == "claude" and len(e.icons) > 1:
            faults.append(f"{where}: a claude entity has one icon")
        for spelling in (e.name, *e.aliases):
            name = normalize(spelling)
            if not name:
                faults.append(f"{where}: an empty alias")
                continue
            side = (e.kind == "action", name)
            other = spellings.setdefault(side, e.key)
            if other != e.key:
                faults.append(f"{where}: {spelling!r} also names {other!r}")
    return faults


def entity_link_faults(links, catalog, known_ids: set[str]) -> list[str]:
    """Why pushed entity links (`PushedLinkedQuestion`s) cannot be stored, against the
    catalog they will be read with (`EntityCatalog`): the question exists and is listed
    once, every key is in the catalog, a ref is linked once, an event (`ev*`) only to an
    action and a cast member only to a cast entity, and no two `claude` entities linked
    in one card share an icon (the cast is what tells a card's answers apart)."""
    by_key = {e.key: e for e in catalog.entities}
    faults: list[str] = []
    seen: set[str] = set()
    for q in links:
        where = f"entity links of {q.question_id}"
        if q.question_id in seen:
            faults.append(f"{where}: listed twice")
        seen.add(q.question_id)
        if q.question_id not in known_ids:
            faults.append(f"{where}: the bank has no such question")
        refs: set[str] = set()
        icons: dict[str, str] = {}
        for link in q.entities:
            entity = by_key.get(link.key)
            if not link.ref.strip():
                faults.append(f"{where}: a link without a ref")
            if link.ref in refs:
                faults.append(f"{where}: {link.ref} is linked twice")
            refs.add(link.ref)
            if entity is None:
                faults.append(f"{where}: {link.ref} links to {link.key!r}, which the catalog has not")
                continue
            if (entity.kind == "action") != link.ref.startswith("ev"):
                faults.append(f"{where}: {link.ref} ({link.name!r}) cannot be a {entity.kind} entity")
            if entity.kind == "claude":
                other = icons.setdefault(entity.icons[0], entity.key)
                if other != entity.key:
                    faults.append(
                        f"{where}: {entity.key!r} and {other!r} share the icon {entity.icons[0]!r}"
                    )
    return faults


def _cycle(edges: list[tuple[str, str]]) -> list[str] | None:
    """One cycle of the directed graph `edges` (its nodes, first repeated last), or None."""
    succ: dict[str, list[str]] = {}
    for s, t in edges:
        succ.setdefault(s, []).append(t)
    state: dict[str, int] = {}  # 1 on the path, 2 done
    path: list[str] = []

    def visit(n: str) -> list[str] | None:
        state[n] = 1
        path.append(n)
        for m in succ.get(n, []):
            if state.get(m) == 1:
                return path[path.index(m):] + [m]
            if m not in state:
                found = visit(m)
                if found:
                    return found
        state[n] = 2
        path.pop()
        return None

    for n in sorted(succ):
        if n not in state:
            found = visit(n)
            if found:
                return found
    return None


def relation_faults(relations, hub_questions: dict[str, set[str]], objective_keys: set[str]) -> list[str]:
    """Why pushed relations (`KnowledgeRelations`) cannot be stored (empty when they can).
    `hub_questions`: each problem key of the pass with its question ids; `objective_keys`:
    the objective catalog's keys. An edge joins two different known keys of its side with
    a type of that side and a non-empty `why`; a pair carries a type once (a symmetric
    type in either direction); a hub edge's evidence is questions of its two hubs; the
    ordered types (`REQUIRES`, `ADVANCED_OF`) form no cycle, per side and type."""
    faults: list[str] = []
    sides = (
        ("hub", relations.hubs, set(hub_questions), set(get_args(HubRelationType))),
        ("objective", relations.objectives, objective_keys, set(get_args(ObjectiveRelationType))),
    )
    for side, edges, known, types in sides:
        seen: set[tuple[str, str, str]] = set()
        for e in edges:
            where = f"{side} relation {e.source!r} -{e.type}-> {e.target!r}"
            unknown = [k for k in (e.source, e.target) if k not in known]
            if unknown:
                faults.append(f"{where}: no {side} {', '.join(map(repr, unknown))}")
            if e.source == e.target:
                faults.append(f"{where}: a {side} cannot relate to itself")
            if e.type not in types:
                faults.append(f"{where}: the type must be one of {', '.join(sorted(types))}")
            if not e.why.strip():
                faults.append(f"{where}: no 'why'")
            pair = (e.source, e.target, e.type)
            mirror = (e.target, e.source, e.type)
            if pair in seen or (e.type in SYMMETRIC_RELATIONS and mirror in seen):
                faults.append(f"{where}: listed twice")
            seen.add(pair)
            if side == "hub" and not unknown:
                both = hub_questions[e.source] | hub_questions[e.target]
                stray = [i for i in e.evidence if i not in both]
                if stray:
                    faults.append(f"{where}: evidence {', '.join(stray)} is in neither hub")
            elif side == "objective" and e.evidence:
                faults.append(f"{where}: an objective relation carries no evidence")
        for kind in ORDERED_RELATIONS:
            cycle = _cycle([(e.source, e.target) for e in edges if e.type == kind and e.source != e.target])
            if cycle:
                faults.append(f"{side} relations {kind} form a cycle: {' -> '.join(cycle)}")
    return faults
