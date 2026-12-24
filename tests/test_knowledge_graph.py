"""The knowledge graph built from stored records (`claude_exam.knowledge.graph`)."""

from claude_exam.knowledge import graph as kg


def _inputs(**over) -> kg.GraphInputs:
    base = {
        "questions": {
            "q1": {"chapter": "support", "stage": "build"},
            "q2": {"chapter": "support", "stage": "incident"},
            "q3": {"chapter": "pipeline", "stage": "build"},
            "q4": {"chapter": "", "stage": ""},
        },
        "objectives": {
            "q1": {
                "objectives": ["tools-errors", "agents-hooks"],
                "distractors": [None, {"confused_with": "agents-hooks"}],
            },
            "q2": {
                "objectives": ["tools-errors"],
                "distractors": [{"confused_with": "prompts-criteria"}, None],
            },
            "q3": {
                "objectives": ["prompts-criteria"],
                "distractors": [None, {"confused_with": "tools-errors"}],
            },
            "q4": {"objectives": ["prompts-criteria"], "distractors": []},
        },
        "problems": [
            {"key": "h-errors", "title": "Errors", "order": 0, "question_ids": ["q1", "q2", "gone"]},
            {"key": "h-criteria", "title": "Criteria", "order": 1, "question_ids": ["q3", "q4", "q1"]},
        ],
        "capability_map": {
            "key": "claude",
            "domains": [
                {
                    "key": "tools",
                    "title": "Tool use",
                    "capabilities": [{"title": "Errors", "problem_keys": ["h-errors"]}],
                },
                {
                    "key": "prompts",
                    "title": "Prompts",
                    "capabilities": [{"title": "Criteria", "problem_keys": ["h-criteria", "h-errors"]}],
                },
            ],
            "relations": [{"source": "prompts", "target": "tools", "label": "builds on"}],
        },
        "tags": {"q1": ["pattern/near-twin", "domain-1"], "q2": ["pattern/near-twin"]},
        "entities": {"q1": ["main-agent", "main-agent"], "q3": ["main-agent"]},
    }
    base.update(over)
    return kg.GraphInputs(**base)


def test_nodes_and_edges():
    g = kg.build_graph(_inputs())
    assert kg.targets(g, "q:q1", "TEACHES", main=True) == ["obj:tools-errors"]
    assert kg.targets(g, "q:q1", "TEACHES", main=False) == ["obj:agents-hooks"]
    assert kg.targets(g, "q:q1", "CONFUSED_WITH") == ["obj:agents-hooks"]
    assert kg.targets(g, "q:q1", "HAS_SHAPE") == ["pat:pattern/near-twin"]  # other tags are not shapes
    assert kg.targets(g, "q:q1", "FEATURES") == ["ent:main-agent"]  # repeats collapse
    assert "q:gone" not in g  # a hub member that is not a playable question is skipped
    assert kg.question_chapter(g, "q:q1") == "ch:support"
    assert kg.question_chapter(g, "q:q4") is None
    assert kg.question_hub(g, "q:q1") == "hub:h-errors"  # first in vault order


def test_a_hub_goes_under_the_first_capability_listing_it():
    g = kg.build_graph(_inputs())
    assert kg.targets(g, "hub:h-errors", "PART_OF") == ["cap:tools/0"]
    assert kg.targets(g, "cap:prompts/0", "PART_OF") == ["dom:prompts"]


def test_domain_relations_give_tiers_and_find_cycles():
    g = kg.build_graph(_inputs())
    check = kg.dag_check(kg.domain_dag(g))
    assert check["cycle"] == []
    assert check["tiers"] == [["dom:prompts"], ["dom:tools"]]
    cyclic = _inputs()
    cyclic.capability_map["relations"].append({"source": "tools", "target": "prompts"})
    assert kg.dag_check(kg.domain_dag(kg.build_graph(cyclic)))["cycle"]


def test_transitive_reduction_names_redundant_relations():
    cmap = {
        "domains": [{"key": k, "capabilities": []} for k in "abc"],
        "relations": [
            {"source": "a", "target": "b"},
            {"source": "b", "target": "c"},
            {"source": "a", "target": "c"},
        ],
    }
    g = kg.build_graph(_inputs(capability_map=cmap))
    assert kg.dag_check(kg.domain_dag(g))["redundant"] == [("dom:a", "dom:c")]


def test_question_graph_leaves_hubs_out_and_weights_rare_features():
    g = kg.build_graph(_inputs())
    qg = kg.question_graph(g)
    # q1 and q2 share the main objective and the pattern; q3 and q4 the main objective.
    assert qg.has_edge("q:q1", "q:q2") and qg.has_edge("q:q3", "q:q4")
    # q1 and q3 share only a cast entity.
    assert qg["q:q1"]["q:q3"]["weight"] < qg["q:q1"]["q:q2"]["weight"]
    with_hubs = kg.question_graph(g, kinds=("hub",))
    assert with_hubs.has_edge("q:q1", "q:q4")  # both in h-criteria


def test_nmi():
    a = {"1": "x", "2": "x", "3": "y", "4": "y"}
    assert kg.nmi(a, {"1": "p", "2": "p", "3": "q", "4": "q"}) == 1.0
    assert kg.nmi(a, {"1": "p", "2": "q", "3": "p", "4": "q"}) == 0.0
    assert kg.nmi(a, {}) == 0.0


def test_communities_cover_every_question():
    g = kg.build_graph(_inputs())
    parts = kg.communities(kg.question_graph(g), resolution=1.0, seed=1)
    assert set().union(*parts) == set(kg.nodes_of(g, "q"))


def test_stations_confusions_and_hub_pairs():
    g = kg.build_graph(_inputs())
    stations = kg.chapter_stations(g)
    assert stations["ch:support"] == {"hub:h-errors": 2, "hub:h-criteria": 1}
    pairs = kg.confusion_pairs(g)
    assert pairs[("obj:tools-errors", "obj:prompts-criteria")] == 1
    assert pairs[("obj:prompts-criteria", "obj:tools-errors")] == 1
    # q3 (h-criteria) has a wrong answer right for tools-errors, taught in h-errors.
    assert kg.hub_confusions(g)[("hub:h-criteria", "hub:h-errors")] >= 1


def test_communities_do_not_depend_on_the_hash_seed():
    """Leiden iterates sets of nodes; string hashes change per process, so the seed alone
    did not make a run repeatable. Two processes with other hash seeds must agree."""
    import os
    import subprocess
    import sys

    script = (
        "import networkx as nx\n"
        "from claude_exam.knowledge import graph as kg\n"
        "g = nx.relabel_nodes(nx.les_miserables_graph(), lambda n: 'q:' + n)\n"
        "print(sorted(sorted(p) for p in kg.communities(g, resolution=1.0, seed=7)))\n"
    )
    out = set()
    for hash_seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        run = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        out.add(run.stdout)
    assert len(out) == 1


def test_the_game_tiers_are_the_graph_tiers():
    """`tiers.objective_tiers` (what orders a story round) and `dag_check(requires_dag)`
    (what the report and the MCP tool print) give every objective the same tier."""
    import random

    from claude_exam.knowledge.tiers import objective_tiers

    rng = random.Random(3)
    keys = [f"o{i}" for i in range(14)]
    for _ in range(20):
        # A random DAG: an edge only from a later key to an earlier one.
        edges = [
            {"source": keys[i], "target": keys[j], "type": "REQUIRES", "why": "w", "status": "reviewed"}
            for i in range(len(keys))
            for j in range(i)
            if rng.random() < 0.15
        ]
        relations = {"hubs": [], "objectives": edges}
        g = kg.build_graph(
            kg.GraphInputs(
                questions={k: {} for k in keys},
                objectives={k: {"objectives": [k]} for k in keys},
                relations=relations,
            )
        )
        check = kg.dag_check(kg.requires_dag(g, "obj"))
        graph = {g.nodes[n]["key"]: i for i, tier in enumerate(check["tiers"]) for n in tier}
        game = objective_tiers(relations)
        assert {k: game.get(k, 0) for k in keys} == graph
