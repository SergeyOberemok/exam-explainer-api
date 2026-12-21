"""Learning tiers of the objectives, from the curated `REQUIRES` relations (phase 3).

An objective's tier is the earliest topological generation it can sit in: 0 for one
that needs nothing (or that no relation names), n + 1 for one whose deepest prerequisite
is in tier n (`networkx.topological_generations`). Only `reviewed` edges count, so a
proposal never reorders the game. Pure: the caller loads the relations document.
"""

import networkx as nx

REVIEWED = "reviewed"


def objective_tiers(relations: dict | None, reviewed_only: bool = True) -> dict[str, int]:
    """Objective key -> tier for every objective a counted `REQUIRES` edge names; an
    objective it doesn't name is tier 0 (`tier_of`). {} when there are none, or when the
    edges hold a cycle (the push refuses one, so only a hand-edited store has it)."""
    dag = nx.DiGraph()
    for edge in (relations or {}).get("objectives") or []:
        if not isinstance(edge, dict) or edge.get("type", "REQUIRES") != "REQUIRES":
            continue
        if reviewed_only and edge.get("status") != REVIEWED:
            continue
        source, target = edge.get("source"), edge.get("target")
        if isinstance(source, str) and isinstance(target, str) and source and target:
            # `source` requires `target`: the prerequisite comes first.
            dag.add_edge(target, source)
    if not nx.is_directed_acyclic_graph(dag):
        return {}
    return {key: tier for tier, keys in enumerate(nx.topological_generations(dag)) for key in keys}


def tier_of(objectives: list[str] | None, tiers: dict[str, int]) -> int:
    """A question's tier: its main (first) objective's; 0 without one or outside `tiers`."""
    return tiers.get(objectives[0], 0) if objectives else 0
