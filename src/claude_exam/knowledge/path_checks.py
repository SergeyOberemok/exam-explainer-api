"""Consistency checks of the paths a player walks (pure): the chapter routes
(`routes.py`) and the stored campaigns (`campaign.py`), against the reviewed hub relations.

`checks.py` looks at the relations themselves; this looks at the orders made from them.
Both give `checks.Finding`s: a `fault` fails `graph_report.py --check`, a `warn` is for
the review. Only `reviewed` relations are read, as the game does.

Relations (`relation_findings`):
- warn `ORDER_LOOP`: hubs that loop once `LEADS_TO` counts as an order too. The walk then
  skips a `LEADS_TO` without a word. A loop without `LEADS_TO` is `checks.py`'s.

A chapter's route (`route_findings`):
- fault `WALK_BREAKS_REQUIRES`: a station comes before one it needs (`REQUIRES`,
  `ADVANCED_OF`);
- warn `LEADS_TO_SKIPPED`: the walk runs against a `LEADS_TO`;
- warn `NEEDS_THROUGH_ABSENT`: a station comes before one it needs only by way of a hub
  the chapter does not have, which the walk cannot see.

A campaign (`campaign_findings`):
- faults `QUESTION_TWICE`; `QUESTION_OUTDATED` (gone or edited: the game leaves it out);
  `DOOR_OUTSIDE` (a door or join from or to a question off the path, or to itself);
  `STEP_WITHOUT_DOOR` (a step inside an act that no door takes every player);
  `REPAIRS_WITHOUT_ANSWER`; `LINKS_CONTRADICT` (two questions lead to each other);
- warn `ACTS_AGAINST_REQUIRES`: an act's hub is played before one it needs. A warning, since
  the user approves the order of the acts;
- warn `DOORS_BACKWARDS`: how many `LEADS_TO` / `DEEPENS` doors lead back along the path
  (`campaign.main_path` trades them against other links, so a few are expected).
"""

from collections import Counter
from collections.abc import Mapping, Sequence

import networkx as nx

from claude_exam.knowledge.campaign import BACKWARDS, hubs_of
from claude_exam.knowledge.checks import Finding
from claude_exam.knowledge.question_links import contradictions
from claude_exam.knowledge.routes import SOURCE_FIRST, TARGET_FIRST, Route
from claude_exam.knowledge.tiers import REVIEWED


def walking_order(relations: dict | None, leads: bool = False) -> nx.DiGraph:
    """The reviewed hub relations that order a walk, an edge from the hub walked first to
    the later one; `leads` adds the `LEADS_TO` ones."""
    dag = nx.DiGraph()
    for e in (relations or {}).get("hubs") or []:
        if not isinstance(e, dict) or e.get("status") != REVIEWED:
            continue
        source, target = e.get("source"), e.get("target")
        if not isinstance(source, str) or not isinstance(target, str) or source == target:
            continue
        if e.get("type") in TARGET_FIRST:
            dag.add_edge(target, source)
        elif leads and e.get("type") in SOURCE_FIRST:
            dag.add_edge(source, target)
    return dag


def _against(order: nx.DiGraph, at: Mapping[str, int]) -> list[tuple[str, str]]:
    """The edges of `order` whose later end is placed first."""
    return sorted((u, v) for u, v in order.edges if u in at and v in at and at[u] > at[v])


def _needs_against(order: nx.DiGraph, at: Mapping[str, int]) -> list[tuple[str, str]]:
    """As `_against`, for what a hub needs through others too."""
    return sorted(
        (u, v) for u in at if u in order for v in nx.descendants(order, u) if v in at and at[u] > at[v]
    )


def act_needs(relations: dict | None, groups: Mapping[str, Sequence[str]]) -> set[tuple[str, str]]:
    """The pairs of acts (`groups`: act key -> its hubs) where the second needs the first,
    itself or through other hubs: what `campaign.act_orders` keeps in order."""
    order = walking_order(relations)
    act = {h: key for key, hubs in groups.items() for h in hubs}
    return {
        (act[u], act[v])
        for u in act
        if u in order
        for v in nx.descendants(order, u)
        if v in act and act[u] != act[v]
    }


def relation_findings(relations: dict | None) -> list[Finding]:
    needs = walking_order(relations)
    out = []
    for group in nx.strongly_connected_components(walking_order(relations, leads=True)):
        if len(group) > 1 and nx.is_directed_acyclic_graph(needs.subgraph(group)):
            out.append(Finding("warn", "ORDER_LOOP", f"LEADS_TO closes a loop of {', '.join(sorted(group))}"))
    return sorted(out, key=lambda f: f.message)


def route_findings(route: Route, relations: dict | None) -> list[Finding]:
    at = {s.key: n for n, s in enumerate(route.stations)}
    needs = walking_order(relations)
    out = [
        Finding("fault", "WALK_BREAKS_REQUIRES", f"{route.chapter}: {v} comes before {u}, which it needs")
        for u, v in _against(needs, at)
    ]
    for e in (relations or {}).get("hubs") or []:
        if not isinstance(e, dict) or e.get("status") != REVIEWED or e.get("type") not in SOURCE_FIRST:
            continue
        source, target = e.get("source"), e.get("target")
        if source in at and target in at and at[source] > at[target]:
            out.append(
                Finding(
                    "warn",
                    "LEADS_TO_SKIPPED",
                    f"{route.chapter}: {source} leads to {target}, which comes before it",
                )
            )
    here = needs.subgraph(at)
    out += [
        Finding(
            "warn",
            "NEEDS_THROUGH_ABSENT",
            f"{route.chapter}: {v} comes before {u}, which it needs through a hub not in the chapter",
        )
        for u, v in _needs_against(needs, at)
        if v not in (nx.descendants(here, u) if u in here else ())
    ]
    return out


def campaign_findings(campaign: dict, texts: Mapping[str, str], relations: dict | None) -> list[Finding]:
    """`campaign`: a stored one (`campaigns`); `texts`: each existing question's text hash."""
    name = f"{campaign.get('domain')} ({campaign.get('kind')})"
    acts, doors = campaign.get("acts") or [], campaign.get("doors") or {}
    ids = [i for a in acts for i in a["question_ids"]]
    at = {i: ids.index(i) for i in ids}  # one listed twice counts at its first place
    out: list[Finding] = []

    def add(level: str, code: str, message: str) -> None:
        out.append(Finding(level, code, f"{name}: {message}"))

    for i, n in Counter(ids).items():
        if n > 1:
            add("fault", "QUESTION_TWICE", f"{i} is on the path {n} times")
    hashes = campaign.get("hashes") or {}
    for i in at:
        if i not in texts:
            add("fault", "QUESTION_OUTDATED", f"{i} is gone from the bank")
        elif hashes.get(i) and hashes[i] != texts[i]:
            add("fault", "QUESTION_OUTDATED", f"{i} was edited since the campaign was written")

    for steps in (doors, campaign.get("joins") or {}):
        for a, items in steps.items():
            for d in items:
                if a not in at or d["target"] not in at or d["target"] == a:
                    add("fault", "DOOR_OUTSIDE", f"{a} -> {d['target']}")
    for act in acts:
        for a, b in zip(act["question_ids"], act["question_ids"][1:]):
            if not any(d["target"] == b and d.get("answer") is None for d in doors.get(a) or []):
                add("fault", "STEP_WITHOUT_DOOR", f"{a} -> {b} in act {act['hub']}")

    edges = [{**d, "source": a} for a, items in doors.items() for d in items]
    for e in edges:
        if e["type"] == "REPAIRS" and e.get("answer") is None:
            add("fault", "REPAIRS_WITHOUT_ANSWER", f"{e['source']} -> {e['target']}")
    for a, b, kind in contradictions(edges):
        add("fault", "LINKS_CONTRADICT", f"{a} and {b} are joined by {kind} both ways")

    placed: dict[str, int] = {}
    for n, act in enumerate(acts):
        for hub in hubs_of(act):
            placed.setdefault(hub, n)
    for u, v in _needs_against(walking_order(relations), placed):
        add("warn", "ACTS_AGAINST_REQUIRES", f"{v} is played before {u}, which it needs")
    back = Counter(
        e["type"]
        for e in edges
        if e["type"] in BACKWARDS
        and e["source"] in at
        and e["target"] in at
        and at[e["source"]] > at[e["target"]]
    )
    if back:
        add("warn", "DOORS_BACKWARDS", ", ".join(f"{n} {kind}" for kind, n in sorted(back.items())))
    return out
