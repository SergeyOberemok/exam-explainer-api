"""The knowledge graph of the question bank, derived from what is stored (pure).

`build_graph(inputs)` returns a `networkx.MultiDiGraph` whose nodes are named
`<kind>:<key>` and carry `kind` and `title`:

- kinds: `q` question, `hub` problem hub, `obj` learning objective, `ent` catalog entity,
  `pat` `pattern/*` tag, `ch` chapter, `st` chapter stage, `cap` capability, `dom`
  capability-map domain;
- edges carry `type`:
  - `POSES` q → hub;
  - `TEACHES` q → obj (`main` True for the main objective);
  - `CONFUSED_WITH` q → obj (`answer`: the wrong answer whose misconception would be
    right for that objective);
  - `FEATURES` q → ent;
  - `HAS_SHAPE` q → pat;
  - `SET_IN` q → st;
  - `PART_OF` st → ch, hub → cap, cap → dom (a hub sits under the first capability that
    lists it, as `rag.distances.map_placement` and the game place it);
  - `BUILDS_ON` dom → dom (the map's relations: the target builds on the source, so the
    edge runs from the target to the source);
  - the curated relations (`knowledge_relations`, Wiki/relations.json), `curated` True,
    with `why` and `status`: hub → hub `REQUIRES`, `CONTRASTS_WITH`, `SAME_PRINCIPLE`,
    `LEADS_TO`, `ADVANCED_OF`, and obj → obj `REQUIRES`. A symmetric type is one edge as
    curated (read it both ways). An edge to a hub or objective the graph lacks is left out;
  - the question links (`question_links`, `knowledge/link_records.py`), `link` True, q → q
    `LEADS_TO`, `REPAIRS` (`answer`), `CONTRASTS_WITH`, `DEEPENS`, `SAME_CASE`, `NEXT`, with
    `why`, `line`, `audit` and `served`. They never count as curated relations.

Nothing here reads the database: the caller loads the records (`scripts/graph_report.py`).
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import networkx as nx

PATTERN_PREFIX = "pattern/"

# Weight of one shared feature between two questions in `question_graph`, before the
# feature's rarity (idf) scales it. A hub is the strongest signal; a cast entity the
# weakest, since cards share generic ones.
FEATURE_WEIGHTS = {"hub": 1.0, "obj": 0.6, "pat": 0.3, "ent": 0.2}


@dataclass
class GraphInputs:
    """What the graph is built from, as plain records keyed by question id (str)."""

    # question id -> {"chapter": key or "", "stage": key or ""}
    questions: dict[str, dict]
    # question id -> `question_objectives` record
    objectives: dict[str, dict] = field(default_factory=dict)
    # `problems` documents in vault order (`key`, `title`, `question_ids`)
    problems: list[dict] = field(default_factory=list)
    # the `capability_map` document, or None before a push
    capability_map: dict | None = None
    # question id -> tags (`question_findings.tags`)
    tags: dict[str, list[str]] = field(default_factory=dict)
    # question id -> catalog entity keys its card draws
    entities: dict[str, list[str]] = field(default_factory=dict)
    # objective key -> title (the catalog); a key not in it keeps the key as title
    objective_titles: dict[str, str] = field(default_factory=dict)
    # the `knowledge_relations` document (`hubs`, `objectives` edge lists), or None
    relations: dict | None = None
    # the kept links between questions (`link_records.links_of(...)["links"]`)
    question_links: list[dict] = field(default_factory=list)
    # Only `reviewed` relations (what the game may use); else proposed ones too.
    reviewed_only: bool = False


def node(kind: str, key: str) -> str:
    return f"{kind}:{key}"


def _add(g: nx.MultiDiGraph, kind: str, key: str, title: str | None = None) -> str:
    name = node(kind, key)
    if name not in g:
        g.add_node(name, kind=kind, key=key, title=title or key)
    return name


def objective_keys(record: dict | None) -> list[str]:
    raw = (record or {}).get("objectives")
    return [k for k in raw if isinstance(k, str) and k] if isinstance(raw, list) else []


def build_graph(inputs: GraphInputs) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    known = set(inputs.questions)
    for qid, place in inputs.questions.items():
        q = _add(g, "q", qid)
        chapter, stage = place.get("chapter") or "", place.get("stage") or ""
        if chapter and stage:
            ch = _add(g, "ch", chapter)
            st = _add(g, "st", f"{chapter}/{stage}", f"{chapter} · {stage}")
            if not g.has_edge(st, ch):
                g.add_edge(st, ch, type="PART_OF")
            g.add_edge(q, st, type="SET_IN")
        record = inputs.objectives.get(qid)
        for i, key in enumerate(objective_keys(record)):
            o = _add(g, "obj", key, inputs.objective_titles.get(key))
            g.add_edge(q, o, type="TEACHES", main=(i == 0))
        for answer, distractor in enumerate((record or {}).get("distractors") or []):
            other = (distractor or {}).get("confused_with")
            if isinstance(other, str) and other:
                o = _add(g, "obj", other, inputs.objective_titles.get(other))
                g.add_edge(q, o, type="CONFUSED_WITH", answer=answer)
        for tag in inputs.tags.get(qid, []):
            if tag.startswith(PATTERN_PREFIX):
                g.add_edge(q, _add(g, "pat", tag), type="HAS_SHAPE")
        for key in dict.fromkeys(inputs.entities.get(qid, [])):
            g.add_edge(q, _add(g, "ent", key), type="FEATURES")

    for problem in inputs.problems:
        hub = _add(g, "hub", problem["key"], problem.get("title"))
        g.nodes[hub]["order"] = problem.get("order", 0)
        for qid in problem.get("question_ids") or []:
            if qid in known:
                g.add_edge(node("q", qid), hub, type="POSES")

    _add_map(g, inputs.capability_map)
    _add_relations(g, inputs)
    for e in inputs.question_links:
        if e["source"] in known and e["target"] in known:
            data = {k: e.get(k) for k in ("type", "answer", "why", "line", "audit", "served")}
            g.add_edge(node("q", e["source"]), node("q", e["target"]), link=True, **data)
    return g


def _add_relations(g: nx.MultiDiGraph, inputs: GraphInputs) -> None:
    for side, kind in (("hubs", "hub"), ("objectives", "obj")):
        for e in (inputs.relations or {}).get(side) or []:
            if inputs.reviewed_only and e.get("status") != "reviewed":
                continue
            source, target = node(kind, e.get("source", "")), node(kind, e.get("target", ""))
            if source in g and target in g and source != target:
                g.add_edge(
                    source,
                    target,
                    type=e.get("type", ""),
                    curated=True,
                    why=e.get("why", ""),
                    status=e.get("status", "proposed"),
                )


def curated_edges(g: nx.MultiDiGraph, kind: str | None = None) -> list[tuple[str, str, dict]]:
    """The curated relations (between nodes of `kind`, when given), as (u, v, data)."""
    return [
        (u, v, d)
        for u, v, d in g.edges(data=True)
        if d.get("curated") and (kind is None or g.nodes[u]["kind"] == kind)
    ]


def requires_dag(g: nx.MultiDiGraph, kind: str) -> nx.DiGraph:
    """The curated `REQUIRES` relations between nodes of `kind` as a learning order: an
    edge prerequisite → node (the other way round from `REQUIRES`), every node of the kind
    in it, so `dag_check` tiers put a node after everything it requires."""
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes_of(g, kind))
    for u, v, d in curated_edges(g, kind):
        if d["type"] == "REQUIRES":
            dag.add_edge(v, u)
    return dag


def _add_map(g: nx.MultiDiGraph, cmap: dict | None) -> None:
    if not cmap:
        return
    placed: set[str] = set()
    for domain in cmap.get("domains") or []:
        dom = _add(g, "dom", domain["key"], domain.get("title"))
        for i, capability in enumerate(domain.get("capabilities") or []):
            cap = _add(g, "cap", f"{domain['key']}/{i}", capability.get("title"))
            g.add_edge(cap, dom, type="PART_OF")
            for key in capability.get("problem_keys") or []:
                hub = node("hub", key)
                if hub in g and key not in placed:
                    placed.add(key)
                    g.add_edge(hub, cap, type="PART_OF")
    for relation in cmap.get("relations") or []:
        source, target = node("dom", relation["source"]), node("dom", relation["target"])
        if source in g and target in g:
            g.add_edge(target, source, type="BUILDS_ON", label=relation.get("label", ""))


# ---------- reading the graph ----------


def nodes_of(g: nx.MultiDiGraph, kind: str) -> list[str]:
    return [n for n, k in g.nodes(data="kind") if k == kind]


def targets(g: nx.MultiDiGraph, source: str, edge_type: str, **match) -> list[str]:
    """The targets of `source`'s edges of one type (and attribute values), in order."""
    out = []
    for _, target, data in g.out_edges(source, data=True):
        if data.get("type") == edge_type and all(data.get(k) == v for k, v in match.items()):
            out.append(target)
    return list(dict.fromkeys(out))


def question_hub(g: nx.MultiDiGraph, q: str) -> str | None:
    """The first hub (vault order) that poses the question, None when none does."""
    hubs = targets(g, q, "POSES")
    return min(hubs, key=lambda h: g.nodes[h].get("order", 0)) if hubs else None


def question_chapter(g: nx.MultiDiGraph, q: str) -> str | None:
    for st in targets(g, q, "SET_IN"):
        for ch in targets(g, st, "PART_OF"):
            return ch
    return None


def domain_dag(g: nx.MultiDiGraph) -> nx.DiGraph:
    """The domains as a prerequisite graph: an edge source → target means the target
    builds on the source (the map's relations, the other way round from `BUILDS_ON`)."""
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes_of(g, "dom"))
    for u, v, data in g.edges(data=True):
        if data.get("type") == "BUILDS_ON":
            dag.add_edge(v, u)
    return dag


def dag_check(dag: nx.DiGraph) -> dict:
    """A cycle (edge list) or the tiers (`topological_generations`) and the edges a
    transitive reduction drops."""
    try:
        cycle = nx.find_cycle(dag, orientation="original")
        return {"cycle": [(u, v) for u, v, *_ in cycle], "tiers": [], "redundant": []}
    except nx.NetworkXNoCycle:
        pass
    tiers = [sorted(gen) for gen in nx.topological_generations(dag)]
    reduced = nx.transitive_reduction(dag)
    redundant = sorted(set(dag.edges) - set(reduced.edges))
    return {"cycle": [], "tiers": tiers, "redundant": redundant}


def question_graph(
    g: nx.MultiDiGraph,
    kinds: Iterable[str] = ("obj", "pat", "ent"),
    weights: dict[str, float] | None = None,
) -> nx.Graph:
    """Questions joined by the features they share, weighted by the feature's kind and
    rarity (`w * log(n / members)`, so a feature every question has adds nothing). Only
    the main objective counts. `hub` is left out by default, so communities found on this
    graph can be compared with the hubs without the hubs having made them."""
    weights = weights or FEATURE_WEIGHTS
    questions = nodes_of(g, "q")
    n = len(questions)
    members: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        for _, target, data in g.out_edges(q, data=True):
            kind = g.nodes[target]["kind"]
            if kind not in kinds:
                continue
            if data["type"] not in ("POSES", "TEACHES", "HAS_SHAPE", "FEATURES"):
                continue
            if data["type"] == "TEACHES" and not data.get("main"):
                continue
            members[target].append(q)
    out = nx.Graph()
    out.add_nodes_from(questions)
    for feature, qs in members.items():
        qs = list(dict.fromkeys(qs))
        if len(qs) < 2:
            continue
        w = weights.get(g.nodes[feature]["kind"], 0.0) * math.log(n / len(qs))
        if w <= 0:
            continue
        for i, a in enumerate(qs):
            for b in qs[i + 1 :]:
                if out.has_edge(a, b):
                    out[a][b]["weight"] += w
                else:
                    out.add_edge(a, b, weight=w)
    return out


def communities(graph: nx.Graph, resolution: float = 1.0, seed: int = 7) -> list[set[str]]:
    """Leiden communities (modularity), largest first, the same in every process.

    Leiden iterates sets of nodes, and a set of strings is ordered by the string hashes,
    which change per process (`PYTHONHASHSEED`): with string nodes the seed alone does not
    make a run repeatable. So it runs on integer labels in sorted node order, and the
    communities are mapped back; ties in size are broken by their smallest member."""
    ints = nx.convert_node_labels_to_integers(graph, ordering="sorted", label_attribute="name")
    found = nx.community.leiden_communities(
        ints, weight="weight", resolution=resolution, seed=seed, metric="modularity"
    )
    parts = [{ints.nodes[i]["name"] for i in part} for part in found]
    return sorted(parts, key=lambda p: (-len(p), min(p)))


def nmi(labels_a: dict[str, str], labels_b: dict[str, str]) -> float:
    """Normalized mutual information (arithmetic mean) of two labelings over the keys
    they share: 1 when they partition the same way, near 0 when unrelated."""
    keys = [k for k in labels_a if k in labels_b]
    n = len(keys)
    if n == 0:
        return 0.0
    a = Counter(labels_a[k] for k in keys)
    b = Counter(labels_b[k] for k in keys)
    joint = Counter((labels_a[k], labels_b[k]) for k in keys)

    def entropy(counts: Counter) -> float:
        return -sum(c / n * math.log(c / n) for c in counts.values())

    mi = sum(c / n * math.log(c * n / (a[x] * b[y])) for (x, y), c in joint.items())
    ha, hb = entropy(a), entropy(b)
    return 0.0 if ha + hb == 0 else 2 * mi / (ha + hb)


def labels_of(parts: list[set[str]]) -> dict[str, str]:
    return {member: str(i) for i, part in enumerate(parts) for member in part}


def chapter_stations(g: nx.MultiDiGraph) -> dict[str, Counter]:
    """chapter node -> Counter of hub node -> questions of that hub in the chapter: the
    stations a chapter's route would have."""
    out: dict[str, Counter] = defaultdict(Counter)
    for q in nodes_of(g, "q"):
        ch = question_chapter(g, q)
        if ch is None:
            continue
        for hub in targets(g, q, "POSES"):
            out[ch][hub] += 1
    return dict(out)


def confusion_pairs(g: nx.MultiDiGraph) -> Counter:
    """(main objective, confused_with objective) -> number of wrong answers: what a
    learner mistakes one objective's answer for."""
    pairs: Counter = Counter()
    for q in nodes_of(g, "q"):
        main = targets(g, q, "TEACHES", main=True)
        if not main:
            continue
        for _, target, data in g.out_edges(q, data=True):
            if data.get("type") == "CONFUSED_WITH" and target != main[0]:
                pairs[(main[0], target)] += 1
    return pairs


def hub_confusions(g: nx.MultiDiGraph) -> Counter:
    """(hub, hub) -> how often a wrong answer in the first hub's questions is right for an
    objective that is the main objective of a question in the second hub: candidate
    `CONTRASTS_WITH` pairs for the relation proposals."""
    teaches: dict[str, set[str]] = defaultdict(set)
    for q in nodes_of(g, "q"):
        for o in targets(g, q, "TEACHES", main=True):
            for hub in targets(g, q, "POSES"):
                teaches[o].add(hub)
    pairs: Counter = Counter()
    for q in nodes_of(g, "q"):
        hubs = targets(g, q, "POSES")
        for _, o, data in g.out_edges(q, data=True):
            if data.get("type") != "CONFUSED_WITH":
                continue
            for hub in hubs:
                for other in teaches.get(o, ()):
                    if other != hub:
                        pairs[tuple(sorted((hub, other)))] += 1
    return pairs
