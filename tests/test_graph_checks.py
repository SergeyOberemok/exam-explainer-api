"""Consistency checks of the curated relations against the graph (`knowledge/checks.py`)."""

from collections import Counter

from claude_exam.knowledge import checks
from claude_exam.knowledge import graph as kg

# One question per hub; q1's wrong answer is right for q2's main objective, so h1 and h2
# are joined by a confusion; h3 and h4 share nothing.
QUESTIONS = {
    "q1": ("h1", "o1", "o2"),
    "q2": ("h2", "o2", None),
    "q3": ("h3", "o3", None),
    "q4": ("h4", "o0", None),
}


def edge(source, target, type, status="reviewed", evidence=()):
    return {
        "source": source,
        "target": target,
        "type": type,
        "why": "Because.",
        "evidence": list(evidence),
        "status": status,
    }


def run(hubs=(), objectives=(), built_reviewed_only=False, reviewed_only=False):
    relations = {"hubs": list(hubs), "objectives": list(objectives)}
    g = kg.build_graph(
        kg.GraphInputs(
            questions={q: {} for q in QUESTIONS},
            objectives={
                q: {"objectives": [main], "distractors": [{"confused_with": c}] if c else []}
                for q, (_, main, c) in QUESTIONS.items()
            },
            problems=[
                {"key": h, "question_ids": [q], "order": i}
                for i, (q, (h, _, _)) in enumerate(QUESTIONS.items())
            ],
            relations=relations,
            reviewed_only=built_reviewed_only,
        )
    )
    return checks.consistency(g, relations, reviewed_only)


def codes(findings, level=None):
    return Counter(f.code for f in findings if level is None or f.level == level)


def without_alone(findings):
    return [f for f in findings if f.code != "HUB_WITHOUT_RELATION"]


def test_clean_relations_only_list_the_hubs_without_one():
    found = run(
        hubs=[edge("h1", "h2", "CONTRASTS_WITH", evidence=["q1", "q2"]), edge("h3", "h1", "SAME_PRINCIPLE")],
        objectives=[edge("o1", "o0", "REQUIRES")],
    )
    assert without_alone(found) == [f for f in found if f.code == "NO_SIGNAL"]  # h3-h1 shares nothing
    assert [f.message for f in found if f.code == "HUB_WITHOUT_RELATION"] == ["h4"]
    assert checks.faults(found) == []


def test_an_unknown_key_is_a_fault():
    found = run(hubs=[edge("h1", "gone", "LEADS_TO")], objectives=[edge("o1", "nope", "REQUIRES")])
    # The objective edge the graph drops still orders the game: its tiers differ too.
    assert codes(found, "fault") == {"UNKNOWN_KEY": 2, "TIERS_DISAGREE": 1}


def test_a_cycle_of_one_ordered_type_is_a_fault():
    found = run(objectives=[edge("o1", "o2", "REQUIRES"), edge("o2", "o1", "REQUIRES")])
    assert codes(found, "fault") == {"CYCLE": 1}
    # REQUIRES and ADVANCED_OF each acyclic, but looping together: a warning.
    found = run(hubs=[edge("h1", "h2", "ADVANCED_OF"), edge("h2", "h1", "REQUIRES")])
    assert codes(found, "fault") == {} and codes(found)["ADVANCED_REQUIRES_CLASH"] == 1


def test_evidence_outside_both_hubs_is_a_fault():
    found = run(hubs=[edge("h1", "h2", "CONTRASTS_WITH", evidence=["q1", "q3"])])
    assert codes(found, "fault") == {"EVIDENCE_OUTSIDE": 1}
    assert "q3" in checks.faults(found)[0].message


def test_two_types_on_one_pair_are_a_warning():
    found = run(hubs=[edge("h1", "h2", "CONTRASTS_WITH"), edge("h2", "h1", "LEADS_TO")])
    assert codes(found)["MULTI_TYPE_PAIR"] == 1 and checks.faults(found) == []


def test_a_hub_prerequisite_whose_questions_sit_later_is_a_warning():
    # o2 needs o1: q2 (h2) is tier 1, q1 (h1) tier 0.
    objectives = [edge("o2", "o1", "REQUIRES")]
    assert codes(run(hubs=[edge("h2", "h1", "REQUIRES")], objectives=objectives))["TIER_INVERTED"] == 0
    inverted = run(hubs=[edge("h1", "h2", "REQUIRES")], objectives=objectives)
    assert codes(inverted)["TIER_INVERTED"] == 1


def test_an_edge_without_any_signal_is_a_warning():
    assert codes(run(hubs=[edge("h1", "h2", "CONTRASTS_WITH")]))["NO_SIGNAL"] == 0
    assert codes(run(hubs=[edge("h3", "h4", "CONTRASTS_WITH")]))["NO_SIGNAL"] == 1


def test_redundant_requires_reviewed_ones_too():
    found = run(
        objectives=[edge("o3", "o2", "REQUIRES"), edge("o2", "o1", "REQUIRES"), edge("o3", "o1", "REQUIRES")]
    )
    assert [f.message for f in found if f.code == "REDUNDANT_REQUIRES"] == [
        "objectives o3 REQUIRES o1 is implied by a longer path"
    ]


def test_proposed_edges_are_listed_unless_only_reviewed_ones_count():
    hubs = [edge("h1", "h2", "CONTRASTS_WITH", status="proposed")]
    assert codes(run(hubs=hubs))["PROPOSED_LEFT"] == 1
    only = run(hubs=hubs, built_reviewed_only=True, reviewed_only=True)
    assert codes(only)["PROPOSED_LEFT"] == 0 and codes(only)["HUB_WITHOUT_RELATION"] == 4


def test_the_game_tiers_and_the_graph_tiers_must_agree():
    objectives = [edge("o2", "o1", "REQUIRES", status="proposed")]
    assert codes(run(objectives=objectives), "fault") == {}
    # A graph built with the proposed edge, checked as the game reads (reviewed only).
    found = run(objectives=objectives, reviewed_only=True)
    assert codes(found, "fault") == {"TIERS_DISAGREE": 1}
