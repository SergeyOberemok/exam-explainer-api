"""Chapter routes: the memory palace's walk through a chapter (phase 4, pure).

A chapter is a district, its problem hubs are the stations. `chapter_routes` builds every
chapter's route from plain records (the caller loads them; nothing here writes):

- **stations**: the hubs with questions in the chapter. Each has the questions it holds
  there, a `tier` (the low median of those questions' learning tiers, from their main
  objective: `tiers.objective_tiers`) and a `stage` (the low median of their stages, in
  the stage order). They are walked in a topological order of the reviewed hub
  relations between them (`REQUIRES` and `ADVANCED_OF`: the target first; `LEADS_TO`:
  the source first, kept only while the order stays acyclic, since the push checks no
  cycle of it). Among the stations ready to walk, a `CONTRASTS_WITH` partner of the one
  just placed comes next when that skips no learning tier (pairs, never chains);
  otherwise ties are broken by tier, then stage, then vault order.
- **links**: the reviewed hub relations whose two ends are both stations, as stored
  (source, target, type, why).
- **passages**: for each station, the other chapters that hold the same hub, with how
  many questions it has there (chapters in the given order).

Only `reviewed` relations count, so a proposal never changes the game's route
(`reviewed_only=False`, for the vault's MCP server, previews one with the proposals). No
model call: the
transition lines of the report's §3.4 are not written (see `knowledge-graph.md`).
"""

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import networkx as nx

from claude_exam.knowledge.tiers import REVIEWED, objective_tiers, tier_of

# Types whose target is walked first ("source REQUIRES target", "source is a harder case
# of target") and whose source is walked first ("the fix of source leads to target").
TARGET_FIRST = ("REQUIRES", "ADVANCED_OF")
SOURCE_FIRST = ("LEADS_TO",)
# Symmetric: orders nothing, but a partner ready to walk follows its station.
CONTRAST = ("CONTRASTS_WITH",)


@dataclass(frozen=True)
class Station:
    key: str  # problem key
    count: int  # questions of the hub in the chapter
    tier: int
    stage: str  # "" when none of its questions has a known stage


@dataclass(frozen=True)
class Passage:
    problem: str
    chapter: str
    count: int


@dataclass
class Route:
    chapter: str
    stations: list[Station] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)  # source, target, type, why, status
    passages: list[Passage] = field(default_factory=list)
    # Questions of the chapter that no hub poses.
    unplaced: int = 0


def _edges(relations: dict | None, reviewed_only: bool = True) -> list[dict]:
    return [
        e
        for e in (relations or {}).get("hubs") or []
        if isinstance(e, dict)
        and (e.get("status") == REVIEWED or not reviewed_only)
        and isinstance(e.get("source"), str)
        and isinstance(e.get("target"), str)
    ]


def walk_order(keys: Sequence[str], edges: Iterable[dict], rank: dict[str, tuple]) -> list[str]:
    """`keys` in a topological order of the ordering `edges` between them, ties by `rank`.
    An ordering edge that would close a cycle is skipped (`LEADS_TO` is unchecked
    elsewhere; the others are acyclic after a push, so only a hand-edited store has one).
    Among the stations ready to walk, a `CONTRASTS_WITH` partner of the one just placed
    comes first (the lowest rank of them), so two problems told apart by the same signal
    are met one after the other; otherwise the lowest rank. A partner is pulled only
    when it does not jump a learning tier (the first item of its `rank`; the walk keeps
    tiers in order), and a station pulled in that way pulls no partner of its own, so
    pairs never chain through the walk."""
    edges = list(edges)
    dag = nx.DiGraph()
    dag.add_nodes_from(keys)
    ordering = sorted(
        (e for e in edges if e["source"] in dag and e["target"] in dag and e["source"] != e["target"]),
        key=lambda e: (e.get("type") not in TARGET_FIRST, e["source"], e["target"]),
    )
    partners: dict[str, set[str]] = {k: set() for k in keys}
    for e in ordering:
        kind = e.get("type")
        if kind in CONTRAST:
            partners[e["source"]].add(e["target"])
            partners[e["target"]].add(e["source"])
            continue
        if kind in TARGET_FIRST:
            u, v = e["target"], e["source"]
        elif kind in SOURCE_FIRST:
            u, v = e["source"], e["target"]
        else:
            continue
        if dag.has_edge(u, v) or nx.has_path(dag, v, u):
            continue
        dag.add_edge(u, v)
    waiting = {k: dag.in_degree(k) for k in dag}
    ready = {k for k, n in waiting.items() if n == 0}
    walk: list[str] = []
    pulled = False  # the last station was pulled in as a partner: pairs, never chains
    while ready:
        best = min(ready, key=lambda k: rank[k])
        paired = {
            k
            for k in (ready & partners[walk[-1]] if walk and not pulled else ())
            if rank[k][:1] <= rank[best][:1]  # never ahead of an earlier learning tier
        }
        key = min(paired, key=lambda k: rank[k]) if paired else best
        pulled = bool(paired)
        ready.remove(key)
        walk.append(key)
        for nxt in dag.successors(key):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                ready.add(nxt)
    return walk


def chapter_routes(
    places: dict[str, tuple[str, str]],
    objectives: dict[str, list[str]],
    problems: Sequence[tuple[str, Iterable[str]]],
    relations: dict | None,
    stages: Sequence[str],
    chapters: Sequence[str] = (),
    reviewed_only: bool = True,
) -> dict[str, Route]:
    """Chapter key -> its route, for every chapter in `chapters` and every chapter a
    question of `places` (question id -> (chapter, stage)) has. `objectives` is question
    id -> objective keys, main first; `problems` (key, question ids) in vault order. A
    question outside `places` counts nowhere (the caller keeps only the served ones)."""
    tiers = objective_tiers(relations, reviewed_only)
    stage_index = {s: i for i, s in enumerate(stages)}
    order = {key: i for i, (key, _) in enumerate(problems)}
    # chapter -> hub -> its question ids there
    held: dict[str, dict[str, list[str]]] = {}
    posed: set[str] = set()
    for key, ids in problems:
        for qid in dict.fromkeys(ids):
            chapter = places.get(qid, ("", ""))[0]
            if chapter:
                held.setdefault(chapter, {}).setdefault(key, []).append(qid)
                posed.add(qid)
    in_chapter: dict[str, int] = {}
    unplaced: dict[str, int] = {}
    for qid, (chapter, _) in places.items():
        if chapter:
            in_chapter[chapter] = in_chapter.get(chapter, 0) + 1
            if qid not in posed:
                unplaced[chapter] = unplaced.get(chapter, 0) + 1
    known = list(dict.fromkeys([*chapters, *sorted(in_chapter)]))
    edges = _edges(relations, reviewed_only)

    routes: dict[str, Route] = {}
    for chapter in known:
        hubs = held.get(chapter, {})
        stations = {}
        for key, ids in hubs.items():
            tier = statistics.median_low(tier_of(objectives.get(q), tiers) for q in ids)
            positions = [stage_index[s] for q in ids if (s := places[q][1]) in stage_index]
            stage = stages[statistics.median_low(positions)] if positions else ""
            stations[key] = Station(key=key, count=len(ids), tier=tier, stage=stage)
        rank = {k: (s.tier, stage_index.get(s.stage, len(stages)), order[k], k) for k, s in stations.items()}
        walk = walk_order(list(stations), edges, rank)
        passages = [
            Passage(problem=key, chapter=other, count=len(held[other][key]))
            for key in walk
            for other in known
            if other != chapter and key in held.get(other, {})
        ]
        routes[chapter] = Route(
            chapter=chapter,
            stations=[stations[k] for k in walk],
            links=[
                {
                    "source": e["source"],
                    "target": e["target"],
                    "type": e.get("type", ""),
                    "why": e.get("why", ""),
                    "status": e.get("status") or "proposed",
                }
                for e in edges
                if e["source"] in stations and e["target"] in stations
            ],
            passages=passages,
            unplaced=unplaced.get(chapter, 0),
        )
    return routes
