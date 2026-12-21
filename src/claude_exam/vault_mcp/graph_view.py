"""What the `graph` tool of the vault's MCP server reads: the knowledge graph built from
the vault (`knowledge.vault.graph_inputs`, so curation shows before it is pushed) seen
from one hub or objective, or summed up."""

import json
import statistics
from collections import Counter
from pathlib import Path

import networkx as nx

from claude_exam.knowledge import checks
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import relations as kr
from claude_exam.knowledge import vault as kv
from claude_exam.knowledge.tiers import objective_tiers
from claude_exam.vault_mcp.models import (
    GraphNeighbourOut,
    GraphNodeOut,
    GraphFindingOut,
    GraphRelationOut,
    GraphSummaryOut,
)


class GraphRefError(ValueError):
    pass


def _tiers(relations: dict | None, reviewed_only: bool) -> dict[str, int]:
    """Objective key -> tier, by the code the game orders its rounds with
    (`tiers.objective_tiers`); with proposed edges too unless `reviewed_only`."""
    return objective_tiers(relations, reviewed_only=reviewed_only)


def _resolve(g: nx.MultiDiGraph, ref: str) -> str:
    low = ref.strip().lower()
    for kind in ("hub", "obj"):
        for n in kg.nodes_of(g, kind):
            if low in (g.nodes[n]["key"].lower(), str(g.nodes[n].get("title", "")).lower()):
                return n
    raise GraphRefError(f"no hub or objective {ref!r} (give a key or a title)")


def node_view(vault: Path, ref: str, reviewed_only: bool = False, neighbours: int = 6) -> GraphNodeOut:
    inputs = kv.graph_inputs(vault, reviewed_only)
    g = kg.build_graph(inputs)
    n = _resolve(g, ref)
    kind = g.nodes[n]["kind"]
    relations = []
    for u, v, d in kg.curated_edges(g, kind):
        if n not in (u, v):
            continue
        other = v if u == n else u
        relations.append(GraphRelationOut(
            type=d["type"], direction="out" if u == n else "in", other=g.nodes[other]["key"],
            other_title=g.nodes[other].get("title", ""), why=d.get("why", ""), status=d.get("status", ""),
        ))
    # Evidence is not on the graph's edges; read it back from the vault's relations.
    side = "hubs" if kind == "hub" else "objectives"
    evidence = {(e.get("source"), e.get("target"), e.get("type")): e.get("evidence") or []
                for e in (kv.relations(vault) or {}).get(side) or []}
    key = g.nodes[n]["key"]
    for r in relations:
        pair = (key, r.other) if r.direction == "out" else (r.other, key)
        r.evidence = evidence.get((*pair, r.type), [])
    questions = (
        [q for q, _, d in g.in_edges(n, data=True) if d.get("type") == "POSES"]
        if kind == "hub"
        else [q for q, _, d in g.in_edges(n, data=True) if d.get("type") == "TEACHES" and d.get("main")]
    )
    chapters = Counter(g.nodes[c]["key"] for q in questions if (c := kg.question_chapter(g, q)))
    tiers = _tiers(inputs.relations, reviewed_only)
    tier = tiers.get(key, 0)
    if kind == "hub":
        own = [tiers.get(g.nodes[o]["key"], 0) for q in questions for o in kg.targets(g, q, "TEACHES", main=True)]
        tier = int(statistics.median(own)) if own and any(d["type"] == "REQUIRES" for *_, d in kg.curated_edges(g, "obj")) else None
    near = []
    if kind == "hub":
        related = {r.other for r in relations}
        for c in kr.hub_candidates(g, per_hub=len(kg.nodes_of(g, "hub"))):
            if key not in (c.a, c.b):
                continue
            other = c.b if c.a == key else c.a
            near.append(GraphNeighbourOut(
                key=other, title=g.nodes[kg.node("hub", other)].get("title", ""), score=c.score,
                confusions=c.confusions, shared_objectives=c.shared_objectives, related=other in related,
            ))
            if len(near) >= neighbours:
                break
    return GraphNodeOut(
        kind="hub" if kind == "hub" else "objective", key=key, title=g.nodes[n].get("title", ""),
        questions=len(questions), tier=tier, relations=relations, neighbours=near, chapters=dict(chapters),
    )


def summary_view(vault: Path, reviewed_only: bool = False) -> GraphSummaryOut:
    inputs = kv.graph_inputs(vault, reviewed_only)
    g = kg.build_graph(inputs)
    edges = kg.curated_edges(g)
    counts = Counter(f"{g.nodes[u]['kind']} {d['type']} {d['status']}" for u, _, d in edges)
    findings = checks.consistency(g, inputs.relations, reviewed_only)
    cycles = [f.message for f in findings if f.code == "CYCLE"]
    tiers = [] if cycles else kg.dag_check(kg.requires_dag(g, "obj"))["tiers"]
    touched = {x for u, v, _ in kg.curated_edges(g, "hub") for x in (u, v)}
    try:
        raw = json.loads(Path(vault, "Wiki", "relations.json").read_text(encoding="utf-8-sig"))
        unrelated = len(raw.get("unrelated") or [])
    except (OSError, ValueError, AttributeError):
        unrelated = 0
    return GraphSummaryOut(
        relations=dict(sorted(counts.items())),
        objective_tiers=[[g.nodes[n]["key"] for n in tier] for tier in tiers]
        if any(d["type"] == "REQUIRES" for *_, d in kg.curated_edges(g, "obj")) else [],
        cycles=cycles,
        hubs_without_relation=sorted(g.nodes[h]["key"] for h in kg.nodes_of(g, "hub") if h not in touched),
        unrelated_pairs=unrelated,
        findings=[GraphFindingOut(level=f.level, code=f.code, message=f.message) for f in findings],
    )
