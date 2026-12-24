"""Consistency checks of the chapter routes and campaigns (`knowledge/path_checks.py`)."""

from collections import Counter

import pytest

from claude_exam.knowledge import path_checks as pc
from claude_exam.knowledge.routes import Route, Station


def edge(source, target, type="REQUIRES", status="reviewed"):
    return {"source": source, "target": target, "type": type, "why": "w", "status": status}


def route(*keys):
    return Route("ch", stations=[Station(k, 1, 0, "") for k in keys])


def door(target, type="LEADS_TO", answer=None):
    return {"target": target, "type": type, "answer": answer, "line": "l"}


def campaign(**changes):
    return {
        "domain": "cost",
        "kind": "developer",
        "acts": [
            {"hub": "x", "question_ids": ["1", "2"]},
            {"hub": "y", "hubs": ["y", "z"], "question_ids": ["3"]},
        ],
        "doors": {"1": [door("2")], "2": [door("3", "REPAIRS", 0)], "3": []},
        "hashes": {"1": "h1", "2": "h2", "3": "h3"},
        **changes,
    }


TEXTS = {"1": "h1", "2": "h2", "3": "h3"}


def codes(findings):
    return Counter((f.level, f.code) for f in findings)


def test_a_leads_to_that_closes_a_loop_is_a_warning():
    """The loop found in the live relations on 2026-12-22."""
    hubs = [
        edge("verbose", "subagent", "LEADS_TO"),
        edge("coordinator", "subagent"),
        edge("verbose", "coordinator"),
    ]
    found = pc.relation_findings({"hubs": hubs})
    assert codes(found) == {("warn", "ORDER_LOOP"): 1}
    assert "coordinator, subagent, verbose" in found[0].message
    assert pc.relation_findings({"hubs": hubs[1:]}) == []
    # A proposed edge orders nothing, and a loop of REQUIRES alone is `checks.py`'s CYCLE.
    assert pc.relation_findings({"hubs": [{**hubs[0], "status": "proposed"}, *hubs[1:]]}) == []
    assert pc.relation_findings({"hubs": [edge("a", "b"), edge("b", "a")]}) == []
    assert pc.relation_findings(None) == []


@pytest.mark.parametrize("kind", ["REQUIRES", "ADVANCED_OF"])
def test_a_station_before_one_it_needs_is_a_fault(kind):
    relations = {"hubs": [edge("late", "early", kind)]}
    assert pc.route_findings(route("early", "late"), relations) == []
    assert codes(pc.route_findings(route("late", "early"), relations)) == {
        ("fault", "WALK_BREAKS_REQUIRES"): 1
    }
    assert pc.route_findings(route("late"), relations) == []


def test_a_walk_against_a_leads_to_is_a_warning():
    relations = {"hubs": [edge("a", "b", "LEADS_TO")]}
    assert pc.route_findings(route("a", "b"), relations) == []
    assert codes(pc.route_findings(route("b", "a"), relations)) == {("warn", "LEADS_TO_SKIPPED"): 1}


def test_a_need_through_a_hub_the_chapter_lacks_is_a_warning():
    relations = {"hubs": [edge("c", "b"), edge("b", "a")]}
    assert codes(pc.route_findings(route("c", "a"), relations)) == {("warn", "NEEDS_THROUGH_ABSENT"): 1}
    assert pc.route_findings(route("a", "c"), relations) == []
    # With b there, the broken steps themselves are the faults.
    assert codes(pc.route_findings(route("c", "b", "a"), relations)) == {("fault", "WALK_BREAKS_REQUIRES"): 2}


def test_a_sound_campaign_has_no_finding():
    assert pc.campaign_findings(campaign(), TEXTS, {"hubs": [edge("y", "x")]}) == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {
                "acts": [{"hub": "x", "question_ids": ["1", "2"]}, {"hub": "y", "question_ids": ["3", "1"]}],
                "doors": {"1": [door("2")], "3": [door("1", "NEXT")]},
            },
            {("fault", "QUESTION_TWICE"): 1},
        ),
        ({"hashes": {"1": "old", "2": "h2"}}, {("fault", "QUESTION_OUTDATED"): 1}),
        ({"doors": {"1": [door("2"), door("9"), door("1")]}}, {("fault", "DOOR_OUTSIDE"): 2}),
        ({"joins": {"1": [{"target": "9", "line": "l"}]}}, {("fault", "DOOR_OUTSIDE"): 1}),
        # A repair takes only those who made the mistake.
        ({"doors": {"1": [door("2", "REPAIRS", 1)]}}, {("fault", "STEP_WITHOUT_DOOR"): 1}),
        ({"doors": {"1": [door("2"), door("3", "REPAIRS")]}}, {("fault", "REPAIRS_WITHOUT_ANSWER"): 1}),
        (
            {"doors": {"1": [door("2")], "2": [door("1")]}},
            {("fault", "LINKS_CONTRADICT"): 1, ("warn", "DOORS_BACKWARDS"): 1},
        ),
        (
            {"doors": {"1": [door("2")], "3": [door("1", "DEEPENS"), door("2", "CONTRASTS_WITH")]}},
            {("warn", "DOORS_BACKWARDS"): 1},
        ),
    ],
)
def test_what_is_wrong_with_a_campaign(changes, expected):
    assert codes(pc.campaign_findings(campaign(**changes), TEXTS, None)) == expected


def test_a_question_gone_from_the_bank_is_a_fault():
    found = pc.campaign_findings(campaign(), {"1": "h1", "2": "h2"}, None)
    assert codes(found) == {("fault", "QUESTION_OUTDATED"): 1} and "3 is gone" in found[0].message


def test_the_needs_between_acts_are_read_through_other_hubs_and_never_inside_an_act():
    relations = {"hubs": [edge("x", "other"), edge("other", "z"), edge("y", "z"), edge("z", "x", "LEADS_TO")]}
    assert pc.act_needs(relations, {"x": ["x"], "y": ["y", "z"]}) == {("y", "x")}
    assert pc.act_needs(None, {"x": ["x"]}) == set()


def test_an_act_before_one_it_needs_is_a_warning_also_through_other_hubs():
    # x needs z (which shares the second act) by way of a hub the campaign does not have.
    found = pc.campaign_findings(campaign(), TEXTS, {"hubs": [edge("x", "other"), edge("other", "z")]})
    assert codes(found) == {("warn", "ACTS_AGAINST_REQUIRES"): 1}
    assert "x is played before z" in found[0].message
    # Inside one act the path decides.
    assert pc.campaign_findings(campaign(), TEXTS, {"hubs": [edge("y", "z"), edge("z", "y")]}) == []
