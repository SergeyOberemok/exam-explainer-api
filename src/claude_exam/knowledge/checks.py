"""Consistency checks of the curated relations against the graph (pure).

`consistency(g, relations)` reads the graph `build_graph` made and the relations document
it was built from (`knowledge_relations` or `Wiki/relations.json`: the graph drops what it
cannot place, so the document is what shows it). Each `Finding` is a `fault` (the game or
the push would be hurt: `graph_report.py --check` fails) or a `warn` (for the review: the
`relation-linker` skill). The push refuses most faults already (`rules.relation_faults`);
these catch a vault that changed after its relations were reviewed, and a hand-edited store.

Faults:
- `UNKNOWN_KEY`: an edge names a hub or objective the graph lacks (the graph leaves it out);
- `CYCLE`: the `REQUIRES` or `ADVANCED_OF` edges of a side form a cycle;
- `EVIDENCE_OUTSIDE`: a hub edge's evidence is no longer a question of either hub;
- `TIERS_DISAGREE`: the game's tiers (`tiers.objective_tiers`, from the document) differ
  from the graph's (`dag_check(requires_dag)`): an edge the graph dropped still orders
  the game, or the graph was built with other edges than the check reads.

Warnings:
- `MULTI_TYPE_PAIR`: one pair carries two or more types (the review keeps one per pair);
- `ADVANCED_REQUIRES_CLASH`: `REQUIRES` and `ADVANCED_OF` (both put the target first)
  together form a cycle, though each alone does not;
- `TIER_INVERTED`: a hub `REQUIRES` whose prerequisite's questions sit in a later tier
  (median of their main objectives) than the dependant's;
- `NO_SIGNAL`: a hub edge with neither a confusion between its hubs nor a shared main
  objective (what `relations.hub_candidates` asks about);
- `REDUNDANT_REQUIRES`: a `REQUIRES` edge a longer path implies (reviewed ones too);
- `HUB_WITHOUT_RELATION`: a hub no relation touches;
- `PROPOSED_LEFT`: edges still `proposed` (only when the graph has them).
"""

import statistics
from collections import defaultdict
from dataclasses import dataclass

import networkx as nx

from claude_exam.knowledge import graph as kg
from claude_exam.knowledge.tiers import objective_tiers

ORDERED = ("REQUIRES", "ADVANCED_OF")
SIDES = (("hubs", "hub"), ("objectives", "obj"))


@dataclass(frozen=True)
class Finding:
    level: str  # "fault" | "warn"
    code: str
    message: str


def _edges(relations: dict | None, side: str, reviewed_only: bool) -> list[dict]:
    return [
        e
        for e in (relations or {}).get(side) or []
        if isinstance(e, dict) and (not reviewed_only or e.get("status") == "reviewed")
    ]


def _cycle(edges: list[tuple[str, str]]) -> list[str]:
    try:
        return [u for u, *_ in nx.find_cycle(nx.DiGraph(edges), orientation="original")]
    except nx.NetworkXNoCycle:
        return []


def _hub_tier(g: nx.MultiDiGraph, hub: str, tiers: dict[str, int]) -> float | None:
    own = [
        tiers.get(g.nodes[o]["key"], 0)
        for q, _, d in g.in_edges(hub, data=True)
        if d.get("type") == "POSES"
        for o in kg.targets(g, q, "TEACHES", main=True)
    ]
    return statistics.median(own) if own else None


def consistency(g: nx.MultiDiGraph, relations: dict | None, reviewed_only: bool = False) -> list[Finding]:
    """What is wrong with (faults) or worth a look in (warnings) the relations; see the
    module docstring. `reviewed_only` as the graph was built."""
    out: list[Finding] = []
    fault = lambda code, msg: out.append(Finding("fault", code, msg))  # noqa: E731
    warn = lambda code, msg: out.append(Finding("warn", code, msg))  # noqa: E731
    sides = {side: _edges(relations, side, reviewed_only) for side, _ in SIDES}

    for side, kind in SIDES:
        for e in sides[side]:
            missing = [k for k in (e.get("source"), e.get("target")) if kg.node(kind, str(k)) not in g]
            if missing:
                fault(
                    "UNKNOWN_KEY",
                    f"{side} {e.get('source')} -{e.get('type')}-> {e.get('target')}: "
                    f"no {kind} {', '.join(map(repr, missing))}",
                )
        alone_ok = True
        for t in ORDERED:
            cycle = _cycle([(e["source"], e["target"]) for e in sides[side] if e.get("type") == t])
            if cycle:
                alone_ok = False
                fault("CYCLE", f"{side} {t}: {' -> '.join(cycle + cycle[:1])}")
        if alone_ok:
            both = _cycle([(e["source"], e["target"]) for e in sides[side] if e.get("type") in ORDERED])
            if both:
                warn(
                    "ADVANCED_REQUIRES_CLASH",
                    f"{side}: REQUIRES and ADVANCED_OF together loop {' -> '.join(both + both[:1])}",
                )
        dag = nx.DiGraph((e["source"], e["target"]) for e in sides[side] if e.get("type") == "REQUIRES")
        if nx.is_directed_acyclic_graph(dag):
            kept = set(nx.transitive_reduction(dag).edges)
            for u, v in sorted(set(dag.edges) - kept):
                warn("REDUNDANT_REQUIRES", f"{side} {u} REQUIRES {v} is implied by a longer path")

    # Hub evidence, pairs and signals.
    hub_questions = {
        h: {g.nodes[q]["key"] for q, _, d in g.in_edges(h, data=True) if d.get("type") == "POSES"}
        for h in kg.nodes_of(g, "hub")
    }
    confusions = kg.hub_confusions(g)
    mains = {
        h: {o for q in hub_questions[h] for o in kg.targets(g, kg.node("q", q), "TEACHES", main=True)}
        for h in hub_questions
    }
    pairs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in sides["hubs"]:
        s, t = kg.node("hub", str(e.get("source"))), kg.node("hub", str(e.get("target")))
        if s not in g or t not in g or s == t:
            continue
        label = f"{e['source']} -{e.get('type')}-> {e['target']}"
        pairs[tuple(sorted((e["source"], e["target"])))].append(e.get("type", ""))
        stray = [i for i in e.get("evidence") or [] if i not in hub_questions[s] | hub_questions[t]]
        if stray:
            fault("EVIDENCE_OUTSIDE", f"{label}: evidence {', '.join(stray)} is in neither hub")
        if not confusions.get(tuple(sorted((s, t)))) and not mains[s] & mains[t]:
            warn("NO_SIGNAL", f"{label}: no confusion between the hubs and no shared main objective")
    for (a, b), types in sorted(pairs.items()):
        if len(types) > 1:
            warn("MULTI_TYPE_PAIR", f"{a} / {b}: {', '.join(types)}")

    # Tiers: the game's against the graph's, then hub REQUIRES against them.
    tiers = objective_tiers(relations, reviewed_only=reviewed_only)
    check = kg.dag_check(kg.requires_dag(g, "obj"))
    if not check["cycle"]:
        graph_tiers = {g.nodes[n]["key"]: i for i, tier in enumerate(check["tiers"]) for n in tier}
        dag = kg.requires_dag(g, "obj")
        named = set(tiers) | {g.nodes[n]["key"] for n in dag if dag.degree(n)}
        differ = sorted(k for k in named if tiers.get(k, 0) != graph_tiers.get(k, 0))
        if differ:
            fault("TIERS_DISAGREE", "the game's and the graph's tiers differ for " + ", ".join(differ))
    for e in sides["hubs"]:
        if e.get("type") != "REQUIRES":
            continue
        s, t = kg.node("hub", str(e.get("source"))), kg.node("hub", str(e.get("target")))
        if s in g and t in g:
            ts, tt = _hub_tier(g, s, tiers), _hub_tier(g, t, tiers)
            if ts is not None and tt is not None and tt > ts:
                warn(
                    "TIER_INVERTED",
                    f"{e['source']} (tier {ts:g}) REQUIRES {e['target']} (tier {tt:g}): "
                    "the prerequisite's questions sit later",
                )

    touched = {k for e in sides["hubs"] for k in (e.get("source"), e.get("target"))}
    for h in kg.nodes_of(g, "hub"):
        if g.nodes[h]["key"] not in touched:
            warn("HUB_WITHOUT_RELATION", g.nodes[h]["key"])
    proposed = sum(e.get("status") != "reviewed" for side, _ in SIDES for e in sides[side])
    if proposed:
        warn("PROPOSED_LEFT", f"{proposed} edges still proposed")
    return out


def faults(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.level == "fault"]
