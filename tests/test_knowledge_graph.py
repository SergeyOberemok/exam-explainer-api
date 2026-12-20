"""The knowledge graph built from stored records (`claude_exam.knowledge.graph`)."""

from claude_exam.knowledge import graph as kg


def _inputs(**over) -> kg.GraphInputs:
    base = dict(
        questions={
            "q1": {"chapter": "support", "stage": "build"},
            "q2": {"chapter": "support", "stage": "incident"},
            "q3": {"chapter": "pipeline", "stage": "build"},
            "q4": {"chapter": "", "stage": ""},
        },
        objectives={
            "q1": {"objectives": ["tools-errors", "agents-hooks"], "distractors": [None, {"confused_with": "agents-hooks"}]},
            "q2": {"objectives": ["tools-errors"], "distractors": [{"confused_with": "prompts-criteria"}, None]},
            "q3": {"objectives": ["prompts-criteria"], "distractors": [None, {"confused_with": "tools-errors"}]},
            "q4": {"objectives": ["prompts-criteria"], "distractors": []},
        },
        problems=[
            {"key": "h-errors", "title": "Errors", "order": 0, "question_ids": ["q1", "q2", "gone"]},
            {"key": "h-criteria", "title": "Criteria", "order": 1, "question_ids": ["q3", "q4", "q1"]},
        ],
        capability_map={
            "key": "claude",
            "domains": [
                {"key": "tools", "title": "Tool use", "capabilities": [{"title": "Errors", "problem_keys": ["h-errors"]}]},
                {"key": "prompts", "title": "Prompts", "capabilities": [{"title": "Criteria", "problem_keys": ["h-criteria", "h-errors"]}]},
            ],
            "relations": [{"source": "prompts", "target": "tools", "label": "builds on"}],
        },
        tags={"q1": ["pattern/near-twin", "domain-1"], "q2": ["pattern/near-twin"]},
        entities={"q1": ["main-agent", "main-agent"], "q3": ["main-agent"]},
    )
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
        "relations": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}, {"source": "a", "target": "c"}],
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
