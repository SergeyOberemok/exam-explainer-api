"""How near or far apart the vault's groupings are: problem hubs, capability-map domains
and capabilities, category folders, objectives, chapters, and the entity catalog.

For `entity` the items are the cards' cast members (`section_kind` `action`: their
actions), one `entity` row each (from `raw/<id>.json`), grouped by the catalog entity
their card draws them as (raw `game.cast[].entity`): misfits are members drawn as the
wrong entity, placements where an undrawn member would go (`scripts/link_entities.py`
proposes links from them).

Read-only, from stored vectors (no embedding). A question note is the mean of its chunks
(`section_kind` / `wrong_only` choose which); a group's centroid is the mean of its items.
For `domain` and `capability` the items are the problem hubs (each the mean of its
questions), so a domain is compared by its hubs, each weighed once.

Every comparison of an item with its own group leaves the item out of that group's
centroid, so a member never looks close to its group only because it is part of it.
Suggestions carry the absolute score and `no_close_group` when even the best one is below
what members usually score against their own group (the 10th percentile), so a hub whose
right home is missing is not quietly placed in the nearest wrong one.

The groupings come from the vault's own files: `Wiki/problems.json` (questions by raw id,
which is the index's `note_id`) and `Wiki/capability_map.json` (problems by key, else by
title in any case, as `scripts/qlib.resolve_problem_ref` and `findings.rules.resolve_ref`
resolve them; `tests/test_rag_distances.py` pins the agreement)."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from claude_exam.rag.search import _items
from claude_exam.rag.store import VaultIndex, where_of

BY = ("problem", "capability", "domain", "category", "objective", "chapter", "entity")
PROBLEMS_REL = "Wiki/problems.json"
CAPABILITY_MAP_REL = "Wiki/capability_map.json"


# --- groupings -----------------------------------------------------------------------


@dataclass
class Problem:
    title: str
    key: str | None
    questions: list[str]


def load_problems(vault: Path) -> list[Problem]:
    path = vault / PROBLEMS_REL
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        Problem(
            title=str(p.get("title", "")).strip(),
            key=p.get("key") or None,
            questions=[q for q in p.get("questions", []) if isinstance(q, str)],
        )
        for p in data.get("problems", [])
        if str(p.get("title", "")).strip()
    ]


def ref_table(problems: list[Problem]) -> dict[str, Problem]:
    """Keys, and titles in lower case, to their problem (a key wins over a title)."""
    table: dict[str, Problem] = {}
    for p in problems:
        if p.key:
            table[p.key] = p
    for p in problems:
        table.setdefault(p.title.lower(), p)
    return table


def resolve_ref(table: dict[str, Problem], ref: str) -> Problem | None:
    """A capability map ref: a key, else a title in any case; None when nothing."""
    return table.get(ref) or table.get(ref.lower())


def map_placement(vault: Path, problems: list[Problem]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """`(by domain title, by "domain › capability")`, each to hub titles, from the
    capability map. A hub placed twice counts where it is first placed, as the push and
    the game place it."""
    path = vault / CAPABILITY_MAP_REL
    if not path.is_file():
        return {}, {}
    cmap = json.loads(path.read_text(encoding="utf-8"))
    table = ref_table(problems)
    seen: set[str] = set()
    domains: dict[str, list[str]] = {}
    capabilities: dict[str, list[str]] = {}
    for d in cmap.get("domains", []):
        dtitle = str(d.get("title") or d.get("key") or "")
        domains.setdefault(dtitle, [])
        for c in d.get("capabilities", []):
            cname = f"{dtitle} › {c.get('title', '')}"
            capabilities.setdefault(cname, [])
            for ref in c.get("problems", []):
                p = resolve_ref(table, str(ref))
                if p is None or p.title in seen:
                    continue
                seen.add(p.title)
                domains[dtitle].append(p.title)
                capabilities[cname].append(p.title)
    return domains, capabilities


# --- comparison ----------------------------------------------------------------------


@dataclass
class Near:
    group: str
    score: float


@dataclass
class GroupReport:
    group: str
    size: int
    cohesion: float | None  # mean similarity between its items; None for one item
    nearest: list[Near]  # other groups by centroid similarity


@dataclass
class Misfit:
    item: str  # a question's note id, or a hub title
    title: str
    path: str
    group: str
    own: float  # similarity to its own group, itself left out
    best: Near  # the nearest group it is not in
    margin: float  # best - own (> 0)


@dataclass
class Placement:
    item: str
    title: str
    path: str
    nearest: list[Near]
    no_close_group: bool  # even the best is below the members' usual own-group score


@dataclass
class Pair:
    a: str
    b: str
    score: float  # centroid similarity
    shared: list[str] = field(default_factory=list)  # items in both


@dataclass
class DistanceReport:
    by: str
    groups: list[GroupReport]
    misfits: list[Misfit]
    pairs: list[Pair]
    placements: list[Placement]
    stats: dict

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Item:
    key: str
    title: str
    path: str
    vector: np.ndarray


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _r(x: float) -> float:
    return round(float(x), 4)


def compare(
    items: dict[str, _Item],
    groups: dict[str, list[str]],
    *,
    by: str,
    group: str | None = None,
    nearest: int = 3,
    limit: int = 30,
) -> DistanceReport:
    """The report for items (vectors) and groups (item keys). Items in no group are
    placed; `group` keeps only what concerns that group."""
    groups = {g: [k for k in dict.fromkeys(ks) if k in items] for g, ks in groups.items()}
    groups = {g: ks for g, ks in groups.items() if ks}
    names = list(groups)
    if not names:
        return DistanceReport(by, [], [], [], [], {"groups": 0, "items": len(items)})
    sums = {g: np.sum([items[k].vector for k in ks], axis=0) for g, ks in groups.items()}
    cents = np.stack([_unit(sums[g]) for g in names])
    gi = {g: i for i, g in enumerate(names)}
    member_of: dict[str, set[str]] = {}
    for g, ks in groups.items():
        for k in ks:
            member_of.setdefault(k, set()).add(g)

    # Each grouped item against its own groups (left out) and the nearest other group.
    own_scores: list[float] = []
    misfits: list[Misfit] = []
    for k, gs in member_of.items():
        v = items[k].vector
        sims = cents @ v
        others = [(names[j], float(sims[j])) for j in np.argsort(-sims) if names[j] not in gs]
        for g in gs:
            if len(groups[g]) < 2:
                continue
            own = float(_unit(sums[g] - v) @ v)
            own_scores.append(own)
            if others and others[0][1] > own:
                misfits.append(
                    Misfit(
                        item=k,
                        title=items[k].title,
                        path=items[k].path,
                        group=g,
                        own=_r(own),
                        best=Near(others[0][0], _r(others[0][1])),
                        margin=_r(others[0][1] - own),
                    )
                )
    floor = float(np.percentile(own_scores, 10)) if own_scores else -1.0

    reports = []
    for g, ks in groups.items():
        vs = np.stack([items[k].vector for k in ks])
        n = len(ks)
        cohesion = _r(((vs @ vs.T).sum() - n) / (n * (n - 1))) if n > 1 else None
        sims = cents @ cents[gi[g]]
        near = [Near(names[j], _r(sims[j])) for j in np.argsort(-sims) if names[j] != g][:nearest]
        reports.append(GroupReport(g, n, cohesion, near))

    pair_sims = cents @ cents.T
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            shared = sorted(set(groups[names[i]]) & set(groups[names[j]]))
            pairs.append(Pair(names[i], names[j], _r(pair_sims[i, j]), shared))
    pairs.sort(key=lambda p: -p.score)

    placements = []
    for k, it in items.items():
        if k in member_of:
            continue
        sims = cents @ it.vector
        near = [Near(names[j], _r(sims[j])) for j in np.argsort(-sims)[:nearest]]
        placements.append(Placement(k, it.title, it.path, near, near[0].score < floor))
    placements.sort(key=lambda p: -p.nearest[0].score)

    if group is not None:
        if group not in groups:
            raise LookupError(f"no {by} group is called {group!r}; known: " + ", ".join(names))
        reports = [r for r in reports if r.group == group]
        misfits = [m for m in misfits if m.group == group or m.best.group == group]
        pairs = [p for p in pairs if group in (p.a, p.b)]
        placements = [p for p in placements if p.nearest[0].group == group]

    misfits.sort(key=lambda m: -m.margin)
    off_diag = pair_sims[np.triu_indices(len(names), k=1)]
    stats = {
        "groups": len(names),
        "items": len(items),
        "grouped": len(member_of),
        "ungrouped": len(items) - len(member_of),
        "misfits": len(misfits),
        "own_p10": _r(floor),
        "own_median": _r(np.median(own_scores)) if own_scores else None,
        "pair_mean": _r(off_diag.mean()) if off_diag.size else None,
        "pair_p95": _r(np.percentile(off_diag, 95)) if off_diag.size else None,
    }
    reports.sort(key=lambda r: (-(r.cohesion if r.cohesion is not None else 2), r.group))
    return DistanceReport(by, reports, misfits[:limit], pairs[:limit], placements, stats)


def _question_items(index: VaultIndex, section_kind: str | None, wrong_only: bool) -> tuple[dict[str, _Item], list[dict]]:
    rows = index.rows(
        where_of("question", section_kind=section_kind, wrong_only=wrong_only), vectors=True
    )
    items = {
        it.key: _Item(it.key, it.row["title"], it.row["path"], it.vector)
        for it in _items(rows, "note")
    }
    return items, rows


def drawn_entities(vault: Path) -> dict[str, str]:
    """`{entity row id: catalog key}` for every cast member and action a card draws as a
    catalog entity (raw `game.cast` / `game.actions`)."""
    out = {}
    for path in sorted((vault / "raw").glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        game = (data.get("game") or {}) if isinstance(data, dict) else {}
        for kind, key in (("entity", "cast"), ("action", "actions")):
            for m in game.get(key) or []:
                if isinstance(m, dict) and m.get("entity") and m.get("ref"):
                    out[f"{data.get('id') or path.stem}#{kind}#{m['ref']}"] = m["entity"]
    return out


def entity_items(index: VaultIndex, vault: Path, section_kind: str) -> tuple[dict[str, _Item], dict[str, list[str]]]:
    """The cast members (or actions) as items, by row id, and the catalog keys as groups."""
    rows = index.rows(where_of("entity", section_kind=section_kind), vectors=True)
    items = {
        it.key: _Item(it.key, it.row["section"], it.row["path"], it.vector)
        for it in _items(rows, "chunk")
    }
    groups: dict[str, list[str]] = {}
    for row_id, key in drawn_entities(vault).items():
        if row_id in items:
            groups.setdefault(key, []).append(row_id)
    return items, groups


def distances(
    index: VaultIndex,
    vault: Path,
    *,
    by: str = "problem",
    section_kind: str | None = None,
    wrong_only: bool = False,
    group: str | None = None,
    nearest: int = 3,
    limit: int = 30,
) -> DistanceReport:
    """Cohesion of each group, its nearest groups, members nearer another group than
    their own (`misfits`), the closest group pairs (merge candidates) and where the
    ungrouped items would go. `by` is one of `BY`; for `domain` / `capability` the items
    are problem hubs and the ungrouped ones are the hubs the map does not place."""
    if by not in BY:
        raise ValueError(f"by must be one of {', '.join(BY)}")
    if by == "entity":
        items, groups = entity_items(index, vault, section_kind or "entity")
        return compare(items, groups, by=by, group=group, nearest=nearest, limit=limit)
    notes, rows = _question_items(index, section_kind, wrong_only)
    if by in ("category", "objective", "chapter"):
        first: dict[str, dict] = {}
        for r in rows:
            first.setdefault(r["note_id"], r)
        groups: dict[str, list[str]] = {}
        for k, r in first.items():
            if by == "objective":
                values = list(r["objectives"] or [])[:1]  # the main objective
            else:
                values = [r[by]] if r[by] else []
            for value in values:
                groups.setdefault(value, []).append(k)
        return compare(notes, groups, by=by, group=group, nearest=nearest, limit=limit)

    problems = load_problems(vault)
    if by == "problem":
        groups = {p.title: p.questions for p in problems}
        report = compare(notes, groups, by=by, group=group, nearest=nearest, limit=limit)
        known = {q for p in problems for q in p.questions}
        report.stats["no_vector"] = len(known - set(notes))
        return report

    hubs: dict[str, _Item] = {}
    for p in problems:
        vs = [notes[q].vector for q in p.questions if q in notes]
        if vs:
            hubs[p.title] = _Item(
                p.title, p.title, f"Wiki/Problems/{p.title}.md", _unit(np.mean(vs, axis=0))
            )
    domains, capabilities = map_placement(vault, problems)
    groups = domains if by == "domain" else capabilities
    report = compare(hubs, groups, by=by, group=group, nearest=nearest, limit=limit)
    report.stats["no_vector"] = len(problems) - len(hubs)
    return report
