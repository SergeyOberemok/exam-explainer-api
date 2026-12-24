"""What the `graph` and `route` tools of the vault's MCP server read: the knowledge graph
built from the vault (`knowledge.vault.graph_inputs`, so curation shows before it is
pushed) seen from one hub or objective, or summed up; and the chapter routes
(`knowledge.routes.chapter_routes`, the code `GET /v2/game/routes/{chapter}` serves),
with the chapters and stages in play order from `raw/_catalog.json`."""

import json
import statistics
from collections import Counter
from pathlib import Path

import networkx as nx

from claude_exam.knowledge import checks
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import link_records
from claude_exam.knowledge import relations as kr
from claude_exam.knowledge import vault as kv
from claude_exam.knowledge.routes import Route, chapter_routes
from claude_exam.knowledge.tiers import objective_tiers
from claude_exam.vault_mcp import notes_io
from claude_exam.vault_mcp.models import (
    CampaignPlaceOut,
    GraphNeighbourOut,
    GraphNodeOut,
    GraphQuestionOut,
    GraphRoutePlaceOut,
    GraphFindingOut,
    GraphRelationOut,
    GraphSummaryOut,
    QuestionLinkOut,
    RouteBriefOut,
    RouteLinkOut,
    RouteOut,
    RouteStationOut,
    RoutesSummaryOut,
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
    raise GraphRefError(f"no hub, objective or question {ref!r} (give a key, an id or a title)")


def question_view(vault: Path, ref: str) -> GraphQuestionOut | None:
    """A question seen from its links: its case and explainer, every link in and out (the dropped ones
    apart) and its place on each campaign. None when `ref` names no question."""
    try:
        qid, _, data = notes_io.read_raw(vault, ref)
    except notes_io.NoteError:
        return None

    def title(record: dict) -> str:
        return record.get("title") or " ".join(str(record.get("stem") or "").split())[:100]

    records = kv.records(vault)
    places = []
    for c in kv.campaigns(vault):
        path = link_records.places(c)
        ids = [i for _, i in path]
        if qid in ids:
            n = ids.index(qid)
            places.append(
                CampaignPlaceOut(
                    campaign=c["title"],
                    domain=c["domain"],
                    act=path[n][0]["title"],
                    position=n + 1,
                    of=len(ids),
                    previous=ids[n - 1] if n else "",
                    next=ids[n + 1] if n + 1 < len(ids) else "",
                )
            )
    following = {p.next for p in places}

    def views(edges: list[dict]) -> list[QuestionLinkOut]:
        out = []
        for e in edges:
            if qid in (e["source"], e["target"]):
                other = e["target"] if e["source"] == qid else e["source"]
                out.append(
                    QuestionLinkOut(
                        direction="out" if e["source"] == qid else "in",
                        other=other,
                        other_title=title(records.get(other) or {}),
                        **{
                            k: e[k]
                            for k in ("type", "answer", "line", "why", "audit", "audit_reason", "served")
                        },
                    )
                )
        return sorted(out, key=lambda x: (x.direction == "in", x.other not in following, x.type, x.other))

    stored = kv.question_links(vault)
    return GraphQuestionOut(
        id=qid,
        title=title(data),
        problems=[p["key"] for p in data.get("problems") or []],
        case=data.get("case") or {},
        explainer=data.get("explainer") or {},
        links=views(stored["links"]),
        dropped=views(stored["dropped"]),
        campaigns=places,
    )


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
        relations.append(
            GraphRelationOut(
                type=d["type"],
                direction="out" if u == n else "in",
                other=g.nodes[other]["key"],
                other_title=g.nodes[other].get("title", ""),
                why=d.get("why", ""),
                status=d.get("status", ""),
            )
        )
    # Evidence is not on the graph's edges; read it back from the vault's relations.
    side = "hubs" if kind == "hub" else "objectives"
    evidence = {
        (e.get("source"), e.get("target"), e.get("type")): e.get("evidence") or []
        for e in (kv.relations(vault) or {}).get(side) or []
    }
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
        own = [
            tiers.get(g.nodes[o]["key"], 0) for q in questions for o in kg.targets(g, q, "TEACHES", main=True)
        ]
        tier = (
            int(statistics.median(own))
            if own and any(d["type"] == "REQUIRES" for *_, d in kg.curated_edges(g, "obj"))
            else None
        )
    near = []
    if kind == "hub":
        related = {r.other for r in relations}
        for c in kr.hub_candidates(g, per_hub=len(kg.nodes_of(g, "hub"))):
            if key not in (c.a, c.b):
                continue
            other = c.b if c.a == key else c.a
            near.append(
                GraphNeighbourOut(
                    key=other,
                    title=g.nodes[kg.node("hub", other)].get("title", ""),
                    score=c.score,
                    confusions=c.confusions,
                    shared_objectives=c.shared_objectives,
                    related=other in related,
                )
            )
            if len(near) >= neighbours:
                break
    return GraphNodeOut(
        kind="hub" if kind == "hub" else "objective",
        key=key,
        title=g.nodes[n].get("title", ""),
        questions=len(questions),
        tier=tier,
        relations=relations,
        neighbours=near,
        chapters=dict(chapters),
        routes=_places(key, _routes(vault, inputs)) if kind == "hub" else [],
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
    stored = kv.question_links(vault)
    by_type = dict(sorted(Counter(e["type"] for e in stored["links"]).items()))
    return GraphSummaryOut(
        question_links={**by_type, "dropped": len(stored["dropped"])} if by_type else {},
        campaigns={c["title"]: len(link_records.places(c)) for c in kv.campaigns(vault)},
        relations=dict(sorted(counts.items())),
        objective_tiers=[[g.nodes[n]["key"] for n in tier] for tier in tiers]
        if any(d["type"] == "REQUIRES" for *_, d in kg.curated_edges(g, "obj"))
        else [],
        cycles=cycles,
        hubs_without_relation=sorted(g.nodes[h]["key"] for h in kg.nodes_of(g, "hub") if h not in touched),
        unrelated_pairs=unrelated,
        findings=[GraphFindingOut(level=f.level, code=f.code, message=f.message) for f in findings],
    )


# ---------- chapter routes ----------


def _story(vault: Path) -> dict:
    try:
        data = json.loads(Path(vault, "raw", "_catalog.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _routes(vault: Path, inputs: kg.GraphInputs) -> dict[str, Route]:
    story = _story(vault)
    return chapter_routes(
        {q: (p.get("chapter") or "", p.get("stage") or "") for q, p in inputs.questions.items()},
        {q: kg.objective_keys(r) for q, r in inputs.objectives.items()},
        [(p["key"], p.get("question_ids") or []) for p in inputs.problems],
        inputs.relations,
        [s.get("key", "") for s in story.get("stages") or [] if isinstance(s, dict)],
        [c.get("key", "") for c in story.get("scenarios") or [] if isinstance(c, dict) and c.get("key")],
        reviewed_only=inputs.reviewed_only,
    )


def _places(hub: str, routes: dict[str, Route]) -> list[GraphRoutePlaceOut]:
    out = []
    for chapter, route in routes.items():
        keys = [s.key for s in route.stations]
        if hub in keys:
            i = keys.index(hub)
            out.append(
                GraphRoutePlaceOut(
                    chapter=chapter,
                    position=i + 1,
                    of=len(keys),
                    previous=keys[i - 1] if i else "",
                    next=keys[i + 1] if i + 1 < len(keys) else "",
                )
            )
    return out


def _chapter_key(story: dict, routes: dict[str, Route], ref: str) -> str:
    low = ref.strip().lower()
    for c in story.get("scenarios") or []:
        if isinstance(c, dict) and low in (str(c.get("key", "")).lower(), str(c.get("title", "")).lower()):
            return c.get("key", "")
    if ref.strip() in routes:
        return ref.strip()
    raise GraphRefError(f"no chapter {ref!r} (give a key or a title, as `catalog` lists)")


def route_view(vault: Path, chapter: str, reviewed_only: bool = True) -> RouteOut:
    """One chapter's route: its hubs in walking order, the relations between them and
    where each hub recurs in other chapters."""
    inputs = kv.graph_inputs(vault, reviewed_only)
    routes = _routes(vault, inputs)
    story = _story(vault)
    key = _chapter_key(story, routes, chapter)
    route = routes.get(key) or Route(chapter=key)
    scenario = next(
        (c for c in story.get("scenarios") or [] if isinstance(c, dict) and c.get("key") == key), {}
    )
    titles = {p["key"]: p.get("title", p["key"]) for p in inputs.problems}
    also: dict[str, dict[str, int]] = {}
    for p in route.passages:
        also.setdefault(p.problem, {})[p.chapter] = p.count
    return RouteOut(
        chapter=key,
        title=scenario.get("title", ""),
        district=scenario.get("district", ""),
        reviewed_only=reviewed_only,
        stations=[
            RouteStationOut(
                key=s.key,
                title=titles.get(s.key, s.key),
                count=s.count,
                tier=s.tier,
                stage=s.stage,
                also_in=also.get(s.key, {}),
            )
            for s in route.stations
        ],
        links=[RouteLinkOut(**x) for x in route.links],
        unplaced=route.unplaced,
    )


def routes_summary(vault: Path, reviewed_only: bool = True, first: int = 4) -> RoutesSummaryOut:
    """Every chapter's route in brief, plus what the report's §3.6 asks of them (chapters
    with one station or none, hubs on no route): listed, never a fault."""
    inputs = kv.graph_inputs(vault, reviewed_only)
    routes = _routes(vault, inputs)
    titles = {
        c.get("key"): c.get("title", "") for c in _story(vault).get("scenarios") or [] if isinstance(c, dict)
    }
    on_route = Counter(s.key for r in routes.values() for s in r.stations)
    return RoutesSummaryOut(
        reviewed_only=reviewed_only,
        chapters=[
            RouteBriefOut(
                chapter=ch,
                title=titles.get(ch, ""),
                stations=len(r.stations),
                links=len(r.links),
                unplaced=r.unplaced,
                first=[s.key for s in r.stations[:first]],
            )
            for ch, r in routes.items()
        ],
        thin=[ch for ch, r in routes.items() if len(r.stations) < 2],
        hubs_on_no_route=[p["key"] for p in inputs.problems if p["key"] not in on_route],
        shared_hubs=sum(1 for n in on_route.values() if n > 1),
    )
