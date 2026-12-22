"""Read-only report on the knowledge graph derived from the stored records.

Builds the graph (`claude_exam.knowledge.graph`) from the playable questions, their
objectives, story places, tags and drawn entities, the problem hubs and the capability
map, then prints:

- the graph's size by node kind and edge type;
- coverage: questions without a hub, a main objective or a chapter;
- the capability map's domain relations as a prerequisite graph: a cycle, or the tiers
  and the relations a transitive reduction would drop;
- Leiden communities on the questions joined by what they share **without** the hubs
  (main objective, pattern tags, entities), at a few resolutions, against the hubs,
  domains and chapters (NMI: 1 = the same partition, near 0 = unrelated);
- per chapter, its route as the game serves it (`knowledge/routes.py`: stations in
  walking order, links, passages), the chapters with one station or none, the hubs on no
  route and the hubs found in several chapters;
- the curated relations and their consistency (`knowledge/checks.py`: faults and
  warnings for the review);
- the most frequent objective confusions and hub pairs linked by them (candidates for
  the `CONTRASTS_WITH` relation proposals).

Usage: uv run python scripts/graph_report.py [DATABASE_URL] [--resolutions 1,2,4]
                                             [--seed 7] [--top 15] [--check]
  --check   exit 1 when something needs work: a question without a main objective,
            a cycle in the domain relations, or a fault of the curated relations
            (`checks.consistency`; questions in no hub and warnings are only listed).
Without DATABASE_URL the one from the environment or `.env` is used. Writes nothing.
"""

import argparse
import sys
from collections import Counter

from pymongo import MongoClient

from claude_exam.api.config import database_url
from claude_exam.api.game.domain import chapter_of, correct_indices, is_playable, objectives_of, usable_story
from claude_exam.api.objective_catalog import BY_KEY, known
from claude_exam.api.scenario_catalog import SCENARIOS, STAGES, text_hash
from claude_exam.knowledge import checks
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import link_records
from claude_exam.knowledge.routes import chapter_routes


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--resolutions", default="1,2,4")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--check", action="store_true")
    p.add_argument("--reviewed", action="store_true", help="only reviewed relations (what the game may use)")
    return p.parse_args(argv)


def load(db, reviewed_only: bool = False) -> kg.GraphInputs:
    return inputs_from(
        examination=db["examination"].find(),
        stories=db["question_story"].find({}, {"ica": 0, "beat_ica": 0}),
        game_questions=db["game_question"].find({}, {"question_id": 1, "public.cast.entity": 1, "public.actions.entity": 1}),
        objectives=db["question_objectives"].find({}, {"ica": 0}),
        problems=db["problems"].find({}, {"synthesis": 0}).sort("order", 1),
        capability_map=db["capability_map"].find_one({"key": "claude"}),
        findings=db["question_findings"].find({}, {"tags": 1, "question_id": 1}),
        relations=db["knowledge_relations"].find_one({"key": "claude"}),
        cases=db["question_case"].find({}, {"question_id": 1, "text_hash": 1}),
        links=db["question_links"].find(),
        campaigns=db["campaigns"].find(),
        reviewed_only=reviewed_only,
    )


def inputs_from(
    examination, stories, game_questions, objectives, problems, capability_map, findings, relations,
    cases=(), links=(), campaigns=(),
    reviewed_only: bool = False,
) -> kg.GraphInputs:
    """The graph's inputs from the stored documents (iterables of them; `problems` in
    vault order), so tests can feed the same records to this and to `knowledge/vault.py`.
    An objective key that left the catalog is dropped, and so is a `confused_with` on a
    correct answer, as the game (`objectives_of`) and the export do."""
    stories = {r["question_id"]: r for r in stories}
    questions, correct, hashes = {}, {}, {}
    for doc in examination:
        if not is_playable(doc):
            continue
        qid = str(doc["_id"])
        record = stories.get(qid)
        usable = usable_story(doc, record) or {}
        questions[qid] = {"chapter": chapter_of(doc, record), "stage": usable.get("stage", "")}
        correct[qid] = set(correct_indices(doc))
        hashes[qid] = text_hash(doc)
    entities = {}
    for d in game_questions:
        public = d.get("public") or {}
        keys = [m.get("entity") for m in (public.get("cast") or []) + (public.get("actions") or [])]
        entities[d["question_id"]] = [k for k in keys if k]
    return kg.GraphInputs(
        questions=questions,
        objectives={r["question_id"]: _known_objectives(r, correct.get(r["question_id"], set())) for r in objectives},
        problems=list(problems),
        capability_map=capability_map,
        tags={r["question_id"]: r.get("tags") or [] for r in findings},
        entities=entities,
        objective_titles={k: o.title for k, o in BY_KEY.items()},
        relations=relations,
        question_links=link_records.links_of(
            links, list(campaigns), {r["question_id"] for r in cases if r.get("text_hash") == hashes.get(r["question_id"])}
        )["links"],
        reviewed_only=reviewed_only,
    )


def _known_objectives(record: dict, correct: set[int]) -> dict:
    """The record with catalog keys only, and no `confused_with` on a correct answer."""
    distractors = []
    for i, item in enumerate(record.get("distractors") or []):
        other = (item or {}).get("confused_with") if isinstance(item, dict) else None
        keep = i not in correct and isinstance(other, str) and known(other)
        distractors.append({"confused_with": other} if keep else None)
    return {"objectives": objectives_of(record), "distractors": distractors}


def title(g, name: str) -> str:
    return g.nodes[name].get("title", name)


def relations_section(g, relations: dict | None, reviewed_only: bool) -> int:
    """The curated relations: counts, objective tiers, then their consistency
    (`checks.consistency`). Returns the number of faults."""
    edges = kg.curated_edges(g)
    print(f"\ncurated relations (Wiki/relations.json): {len(edges)}")
    if not edges:
        print("  none pushed yet (propose_relations.py, propose_prerequisites.py)")
        return 0
    by = Counter((g.nodes[u]["kind"], d["type"], d["status"]) for u, _, d in edges)
    for (kind, kind_type, status), n in sorted(by.items()):
        print(f"  {kind:>3} {kind_type:<15} {status:<9} {n}")
    check = kg.dag_check(kg.requires_dag(g, "obj"))
    if not check["cycle"] and any(d["type"] == "REQUIRES" for *_, d in kg.curated_edges(g, "obj")):
        print("  objective tiers (REQUIRES; each tier needs only earlier ones)")
        for i, tier in enumerate(check["tiers"]):
            print(f"    tier {i}: {len(tier)}  " + ", ".join(title(g, o) for o in tier[:8]) + (" …" if len(tier) > 8 else ""))
        for u, v in check["redundant"]:
            print(f"    redundant (implied by a longer path): {title(g, u)} -> {title(g, v)}")
        # A question's tier is its main objective's: the order of a story round's stage.
        tier = {o: i for i, objs in enumerate(check["tiers"]) for o in objs}
        mains = Counter(tier.get(v, 0) for _, v, d in g.edges(data=True) if d["type"] == "TEACHES" and d.get("main"))
        print("    questions by tier (main objective): " + ", ".join(f"{i}: {mains[i]}" for i in sorted(mains)))
    findings = checks.consistency(g, relations, reviewed_only)
    counts = Counter((f.level, f.code) for f in findings)
    print("\nconsistency of the curated relations (faults fail --check; warnings are for the review)")
    if not findings:
        print("  nothing to report")
    for (level, code), n in sorted(counts.items()):
        print(f"  {level.upper():<5} {code} ({n})")
        for f in [f for f in findings if f.code == code][:20]:
            print(f"        {f.message}")
    return len(checks.faults(findings))


def routes_section(g, inputs: kg.GraphInputs) -> None:
    """The chapter routes the game serves (`knowledge/routes.py`, reviewed relations only),
    and what §3.6 of the report asks of them: hubs on no route, chapters with one station
    or none (listed, never a fault)."""
    routes = chapter_routes(
        {q: (p.get("chapter") or "", p.get("stage") or "") for q, p in inputs.questions.items()},
        {q: kg.objective_keys(r) for q, r in inputs.objectives.items()},
        [(p["key"], p.get("question_ids") or []) for p in inputs.problems],
        inputs.relations,
        [s.key for s in STAGES],
        [s.key for s in SCENARIOS],
    )
    print("\nchapter routes (stations in walking order; reviewed relations only)")
    in_chapters: Counter = Counter()
    for ch, route in routes.items():
        in_chapters.update(s.key for s in route.stations)
        walk = " > ".join(title(g, kg.node("hub", s.key)) for s in route.stations[:4])
        more = " …" if len(route.stations) > 4 else ""
        print(
            f"  {title(g, kg.node('ch', ch))}: {len(route.stations)} stations, {len(route.links)} links, "
            f"{len(route.passages)} passages, in no hub: {route.unplaced}; {walk}{more}"
        )
    thin = [ch for ch, r in routes.items() if len(r.stations) < 2]
    if thin:
        print(f"  chapters with one station or none: {', '.join(thin)}")
    hubs = [h for h in kg.nodes_of(g, "hub") if g.nodes[h]["key"] not in in_chapters]
    print(f"  hubs on no route: {len(hubs)}  " + ", ".join(title(g, h) for h in hubs[:8]))
    shared = sum(1 for n in in_chapters.values() if n > 1)
    print(f"  hubs in 2+ chapters (passages): {shared} of {len(kg.nodes_of(g, 'hub'))}; in all {len(routes)}: {sum(1 for n in in_chapters.values() if n == len(routes))}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    db = MongoClient(database_url(args.database_url)).get_default_database()
    inputs = load(db, args.reviewed)
    g = kg.build_graph(inputs)
    faults = 0

    kinds = Counter(k for _, k in g.nodes(data="kind"))
    types = Counter(t for _, _, t in g.edges(data="type"))
    print(f"graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
    print("  nodes: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    print("  edges: " + ", ".join(f"{t} {n}" for t, n in types.most_common()))

    questions = kg.nodes_of(g, "q")
    no_hub = [q for q in questions if not kg.targets(g, q, "POSES")]
    no_obj = [q for q in questions if not kg.targets(g, q, "TEACHES", main=True)]
    no_chapter = [q for q in questions if kg.question_chapter(g, q) is None]
    multi_hub = [q for q in questions if len(kg.targets(g, q, "POSES")) > 1]
    print("\ncoverage")
    print(f"  questions: {len(questions)}; in 2+ hubs: {len(multi_hub)}; without a chapter: {len(no_chapter)}")
    print(f"  without a hub: {len(no_hub)}  {' '.join(q[2:] for q in no_hub[:10])}")
    print(f"  without a main objective: {len(no_obj)}  {' '.join(q[2:] for q in no_obj[:10])}")
    # A question in no hub is only listed (some stay ungrouped by choice), as the push does.
    faults += bool(no_obj)
    unplaced = [h for h in kg.nodes_of(g, "hub") if not kg.targets(g, h, "PART_OF")]
    print(f"  hubs the capability map does not place: {len(unplaced)}")

    print("\ndomain relations as prerequisites (source before the domain that builds on it)")
    check = kg.dag_check(kg.domain_dag(g))
    if check["cycle"]:
        faults += 1
        print("  CYCLE: " + " -> ".join(title(g, u) for u, _ in check["cycle"]))
    else:
        for i, tier in enumerate(check["tiers"]):
            print(f"  tier {i}: " + ", ".join(title(g, d) for d in tier))
        for u, v in check["redundant"]:
            print(f"  redundant (implied by a longer path): {title(g, u)} -> {title(g, v)}")

    hub_labels = {q: h for q in questions if (h := kg.question_hub(g, q))}
    domain_labels = {}
    for q, h in hub_labels.items():
        for cap in kg.targets(g, h, "PART_OF"):
            for dom in kg.targets(g, cap, "PART_OF"):
                domain_labels[q] = dom
    chapter_labels = {q: c for q in questions if (c := kg.question_chapter(g, q))}
    qg = kg.question_graph(g)
    print(f"\nLeiden on questions joined without hubs ({qg.number_of_edges()} weighted pairs: main objective, pattern, entity)")
    print("  resolution  communities  largest  NMI hubs  NMI domains  NMI chapters")
    for r in [float(x) for x in args.resolutions.split(",") if x]:
        parts = kg.communities(qg, resolution=r, seed=args.seed)
        labels = kg.labels_of(parts)
        print(
            f"  {r:>10}  {len(parts):>11}  {len(parts[0]):>7}  {kg.nmi(labels, hub_labels):>8.3f}"
            f"  {kg.nmi(labels, domain_labels):>11.3f}  {kg.nmi(labels, chapter_labels):>12.3f}"
        )
    print(f"  for scale, NMI hubs vs domains: {kg.nmi(hub_labels, domain_labels):.3f}, hubs vs chapters: {kg.nmi(hub_labels, chapter_labels):.3f}")

    routes_section(g, inputs)

    faults += relations_section(g, inputs.relations, args.reviewed)

    print(f"\nmost frequent objective confusions (main objective <- a wrong answer right for)")
    for (main, other), n in kg.confusion_pairs(g).most_common(args.top):
        print(f"  {n:>3}  {title(g, main)} <- {title(g, other)}")
    print(f"\nhub pairs linked by confusions (CONTRASTS_WITH candidates)")
    for (a, b), n in kg.hub_confusions(g).most_common(args.top):
        print(f"  {n:>3}  {title(g, a)}  <->  {title(g, b)}")

    if args.check and faults:
        print("\nNEEDS WORK")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
