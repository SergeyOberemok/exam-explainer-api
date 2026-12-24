"""Properties the knowledge graph's paths keep for any relations, not only the examples of
the other tests: Hypothesis draws the graphs (loops, self-loops and unknown keys too) and
shrinks a failure to a minimal one.

    uv run --with pytest --with hypothesis pytest tests/test_graph_properties.py

Skipped without Hypothesis, so the plain suite command still works."""

import networkx as nx
import pytest

pytest.importorskip("hypothesis")

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from test_question_links import edge as link  # noqa: E402
from test_question_links import question  # noqa: E402

from claude_exam.knowledge import campaign as cp  # noqa: E402
from claude_exam.knowledge import graph as kg  # noqa: E402
from claude_exam.knowledge import path_checks as pc  # noqa: E402
from claude_exam.knowledge.routes import SOURCE_FIRST, TARGET_FIRST, chapter_routes, walk_order  # noqa: E402
from claude_exam.knowledge.tiers import objective_tiers  # noqa: E402

# Repeatable, no example database in the repository, no failure for a slow first example.
repeatable = settings(derandomize=True, deadline=None, database=None, max_examples=200)

HUBS = list("abcdef")
STAGES = ["design", "build", "incident"]
TYPES = ["REQUIRES", "ADVANCED_OF", "LEADS_TO", "CONTRASTS_WITH", "SAME_PRINCIPLE"]


def relations_of(keys, types=TYPES, statuses=("reviewed",), max_size=10):
    """Edges between `keys` and one key nothing has."""
    ends = st.sampled_from([*keys, "gone"])
    return st.lists(
        st.fixed_dictionaries(
            {
                "source": ends,
                "target": ends,
                "type": st.sampled_from(types),
                "status": st.sampled_from(statuses),
                "why": st.just("w"),
            }
        ),
        max_size=max_size,
    )


def ordering(keys, edges, types):
    """What `edges` of `types` ask for, as a graph from the earlier hub to the later one."""
    g = nx.DiGraph()
    g.add_nodes_from(keys)
    for e in edges:
        if e["type"] in types and e["source"] in keys and e["target"] in keys and e["source"] != e["target"]:
            first, then = (
                (e["target"], e["source"]) if e["type"] in TARGET_FIRST else (e["source"], e["target"])
            )
            g.add_edge(first, then)
    return g


def keeps(walk, order):
    at = {k: n for n, k in enumerate(walk)}
    return all(at[u] < at[v] for u, v in order.edges)


@st.composite
def walks(draw):
    keys = draw(st.lists(st.sampled_from(HUBS), unique=True, min_size=1))
    rank = {k: (draw(st.integers(0, 2)), n) for n, k in enumerate(draw(st.permutations(keys)))}
    return keys, draw(relations_of(HUBS)), rank


@repeatable
@given(data=walks(), pick=st.randoms(use_true_random=False))
def test_a_walk_has_every_station_once_whatever_the_order_of_the_edges(data, pick):
    keys, edges, rank = data
    walk = walk_order(keys, edges, rank)
    assert sorted(walk) == sorted(keys)
    shuffled = list(edges)
    pick.shuffle(shuffled)
    assert walk_order(keys, shuffled, rank) == walk


@repeatable
@given(data=walks())
def test_a_walk_keeps_every_order_that_can_be_kept(data):
    keys, edges, rank = data
    walk = walk_order(keys, edges, rank)
    for types in (TARGET_FIRST, TARGET_FIRST + SOURCE_FIRST):  # a LEADS_TO never costs a REQUIRES
        order = ordering(keys, edges, types)
        if nx.is_directed_acyclic_graph(order):
            assert keeps(walk, order)


@repeatable
@given(edges=relations_of(HUBS, types=["REQUIRES"], statuses=("reviewed", "proposed")))
def test_a_prerequisite_is_in_an_earlier_tier(edges):
    # The relations as the push lets them in: no self-loop, no unknown key.
    edges = [e for e in edges if e["source"] != e["target"] and "gone" not in (e["source"], e["target"])]
    relations = {"objectives": edges}
    tiers = objective_tiers(relations)
    order = ordering(HUBS, [e for e in edges if e["status"] == "reviewed"], ("REQUIRES",))
    if not nx.is_directed_acyclic_graph(order):
        assert tiers == {}
        return
    assert all(tiers[u] < tiers[v] for u, v in order.edges)
    g = kg.build_graph(
        kg.GraphInputs(
            questions={k: {} for k in HUBS},
            objectives={k: {"objectives": [k]} for k in HUBS},
            relations=relations,
            reviewed_only=True,
        )
    )
    in_graph = {
        g.nodes[n]["key"]: i
        for i, tier in enumerate(kg.dag_check(kg.requires_dag(g, "obj"))["tiers"])
        for n in tier
    }
    assert in_graph == {k: tiers.get(k, 0) for k in HUBS}


@st.composite
def banks(draw):
    ids = [f"q{n}" for n in range(draw(st.integers(1, 8)))]
    places = {
        i: (draw(st.sampled_from(["", "one", "two"])), draw(st.sampled_from(["", *STAGES]))) for i in ids
    }
    objectives = {i: [draw(st.sampled_from("xyz"))] for i in ids}
    problems = [(h, draw(st.lists(st.sampled_from([*ids, "gone"]), max_size=5))) for h in HUBS[:4]]
    relations = {
        "hubs": draw(relations_of(HUBS[:4], statuses=("reviewed", "proposed"))),
        "objectives": draw(
            relations_of("xyz", types=["REQUIRES"], statuses=("reviewed", "proposed"), max_size=4)
        ),
    }
    return places, objectives, problems, relations


@repeatable
@given(bank=banks())
def test_the_routes_hold_every_question_and_no_proposal(bank):
    places, objectives, problems, relations = bank
    routes = chapter_routes(places, objectives, problems, relations, STAGES)
    members = {h: set(ids) for h, ids in problems}
    for chapter, route in routes.items():
        here = {i for i, (c, _) in places.items() if c == chapter}
        assert {s.key: s.count for s in route.stations} == {
            h: len(m & here) for h, m in members.items() if m & here
        }
        assert route.unplaced == len(here - set().union(*members.values()))
        for p in route.passages:
            assert any((b.problem, b.chapter) == (p.problem, chapter) for b in routes[p.chapter].passages)
    reviewed = {side: [e for e in edges if e["status"] == "reviewed"] for side, edges in relations.items()}
    assert chapter_routes(places, objectives, problems, reviewed, STAGES) == routes


@repeatable
@given(bank=banks())
def test_the_path_checks_agree_with_the_walk(bank):
    places, objectives, problems, relations = bank
    reviewed = [e for e in relations["hubs"] if e["status"] == "reviewed"]
    for route in chapter_routes(places, objectives, problems, relations, STAGES).values():
        keys = [s.key for s in route.stations]
        found = {f.code for f in pc.route_findings(route, relations)}
        needs = ordering(keys, reviewed, TARGET_FIRST)
        assert ("WALK_BREAKS_REQUIRES" in found) == (not nx.is_directed_acyclic_graph(needs))
        if nx.is_directed_acyclic_graph(ordering(keys, reviewed, TARGET_FIRST + SOURCE_FIRST)):
            assert "LEADS_TO_SKIPPED" not in found


LINKS = ["LEADS_TO", "DEEPENS", "CONTRASTS_WITH", "REPAIRS"]


@st.composite
def sections(draw):
    """A section's questions with their hubs (the first is where they are played), its links
    and its acts, each of one or two hubs."""
    acts = draw(
        st.sampled_from([[["a"], ["b"]], [["a", "b"], ["c"]], [["a"], ["b", "c"], ["d"]], [["a", "b", "c"]]])
    )
    hubs = [h for act in acts for h in act]
    ids = [f"q{n}" for n in range(draw(st.integers(1, 7)))]
    held = {i: tuple(draw(st.lists(st.sampled_from(hubs), unique=True, min_size=1, max_size=2))) for i in ids}
    ends = st.tuples(st.sampled_from(ids), st.sampled_from(ids)).filter(lambda p: p[0] != p[1])
    pairs = draw(st.lists(ends, unique=True, max_size=8))
    links = []
    for a, b in pairs:
        kind = draw(st.sampled_from(LINKS))
        links.append(link(a, b, kind, answer=0 if kind == "REPAIRS" else None))
    difficulty = {i: draw(st.integers(1, 3)) for i in ids}
    return acts, held, links, difficulty


def path_of(section):
    acts, held, links, difficulty = section
    act_of = {h: act[0] for act in acts for h in act}
    questions = [
        question(i, hubs=tuple(act_of[h] for h in hubs), difficulty=difficulty[i]) for i, hubs in held.items()
    ]
    return cp.main_path(questions, links, [act[0] for act in acts])


@repeatable
@given(section=sections())
def test_the_main_path_has_every_question_once_act_by_act(section):
    acts, held, _, _ = section
    path = path_of(section)
    assert sorted(path.ids) == sorted(held)
    assert [key for key, _ in path.acts] == [act[0] for act in acts]
    for (_, ids), act in zip(path.acts, acts):
        assert all(set(held[i]) & set(act) for i in ids)


@repeatable
@given(section=sections(), data=st.data())
def test_any_pick_of_a_campaign_is_a_whole_path_of_its_own(section, data):
    acts, held, _, _ = section
    path = path_of(section)
    members = {h: [i for i, hubs in held.items() if h in hubs] for act in acts for h in act}
    lines = {
        (a, b): "l"
        for _, ids in path.acts
        for a, b in zip(ids, ids[1:])
        if not (e := path.edges.get((a, b))) or e["type"] not in cp.STEP_VALUE
    }
    text = {"title": "T", "intro": "I", "outro": "O"}
    told = [
        {"hub": act[0], "hubs": act, "question_ids": ids, **text} for act, (_, ids) in zip(acts, path.acts)
    ]
    doors = cp.doors(path, lines)
    joins: dict = {}
    for a, b in cp.missing_joins(told, doors, members):
        joins.setdefault(a, []).append({"target": b, "line": "l"})
    campaign = {
        "domain": "d",
        "kind": "k",
        "acts": told,
        "bridges": ["B"] * (len(acts) - 1),
        "doors": doors,
        "joins": joins,
        "short": {"opening": "S", "endings": {}, "parts": {h: text for h in members}, "acts": {}},
    }
    texts = {i: "" for i in held}
    codes = lambda c: {f.code for f in pc.campaign_findings(c, texts, None) if f.level == "fault"}  # noqa: E731
    structural = {"QUESTION_TWICE", "DOOR_OUTSIDE", "STEP_WITHOUT_DOOR"}
    assert not codes(campaign) & structural
    picked = data.draw(st.lists(st.sampled_from(list(members)), unique=True, min_size=1))
    short = cp.short_campaign(campaign, picked, members)
    if len(picked) < len(members):
        short = {**short, "joins": {}}  # the campaign's own, used up by the cut
    assert not codes(short) & structural
    assert {i for a in short["acts"] for i in a["question_ids"]} == {i for h in picked for i in members[h]}
