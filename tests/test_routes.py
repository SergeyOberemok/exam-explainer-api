"""Chapter routes (`knowledge/routes.py`, knowledge-graph phase 4) and
`GET /v2/game/routes/{chapter}`: a chapter's problems as stations in walking order, the
reviewed relations between them and the passages to other chapters."""

from bson import ObjectId
from fakes import FakeCollection, FakeRounds
from fastapi.testclient import TestClient
from test_contract import MULTI
from test_game_multi import multi_card

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_game_question_collection,
    get_async_knowledge_relations_collection,
    get_async_problems_collection,
    get_async_rounds_collection,
)
from claude_exam.api.main import app
from claude_exam.knowledge.routes import chapter_routes, walk_order

STAGES = ["design", "build", "team", "incident", "scale"]


def edge(source, target, kind="REQUIRES", status="reviewed", why="w"):
    return {"source": source, "target": target, "type": kind, "why": why, "status": status}


def test_walk_order_puts_what_a_station_needs_first_and_ties_by_rank():
    rank = {"a": (0,), "b": (1,), "c": (2,)}
    # a requires c: c first, though a ranks before it.
    assert walk_order(["a", "b", "c"], [edge("a", "c")], rank) == ["b", "c", "a"]
    # a harder case comes after the case it builds on; a fix leads on to the next.
    assert walk_order(["a", "b"], [edge("a", "b", "ADVANCED_OF")], rank) == ["b", "a"]
    assert walk_order(["a", "b"], [edge("b", "a", "LEADS_TO")], rank) == ["b", "a"]
    # symmetric types do not order; a LEADS_TO that would close a cycle is skipped.
    assert walk_order(["a", "b"], [edge("b", "a", "CONTRASTS_WITH")], rank) == ["a", "b"]
    looped = [edge("a", "b"), edge("a", "b", "LEADS_TO")]
    assert walk_order(["a", "b"], looped, rank) == ["b", "a"]


def test_stations_links_and_passages_of_a_chapter():
    places = {
        "q1": ("ch", "build"), "q2": ("ch", "build"), "q3": ("ch", "design"),
        "q4": ("other", "scale"), "q5": ("ch", "scale"), "q6": ("", ""),
    }
    objectives = {"q1": ["late"], "q2": ["late"], "q3": ["early"], "q4": ["late"], "q5": ["x"]}
    problems = [("hub-late", ["q1", "q2", "q4", "q6"]), ("hub-early", ["q3"]), ("empty", ["gone"])]
    relations = {
        "objectives": [edge("late", "early")],
        "hubs": [
            edge("hub-late", "hub-early", "CONTRASTS_WITH", why="different fixes"),
            edge("hub-late", "empty", "LEADS_TO"),
            edge("hub-early", "hub-late", "SAME_PRINCIPLE", status="proposed"),
        ],
    }
    routes = chapter_routes(places, objectives, problems, relations, STAGES, ["ch", "other", "quiet"])
    ch = routes["ch"]
    # hub-early is tier 0 (its objective is a prerequisite), hub-late tier 1: the vault
    # order puts hub-late first, the tiers put it second.
    assert [(s.key, s.count, s.tier, s.stage) for s in ch.stations] == [
        ("hub-early", 1, 0, "design"),
        ("hub-late", 2, 1, "build"),
    ]
    # Only the reviewed relation whose two ends are stations.
    assert ch.links == [
        {"source": "hub-late", "target": "hub-early", "type": "CONTRASTS_WITH", "why": "different fixes",
         "status": "reviewed"}
    ]
    # With the proposals (the vault's preview), the proposed relation is a link too.
    preview = chapter_routes(places, objectives, problems, relations, STAGES, reviewed_only=False)["ch"]
    assert [x["status"] for x in preview.links] == ["reviewed", "proposed"]
    assert [(p.problem, p.chapter, p.count) for p in ch.passages] == [("hub-late", "other", 1)]
    assert ch.unplaced == 1  # q5: in the chapter, in no hub
    assert [(p.problem, p.chapter) for p in routes["other"].passages] == [("hub-late", "ch")]
    # A chapter with no question still has a (empty) route.
    assert routes["quiet"].stations == [] and routes["quiet"].unplaced == 0


def test_a_hub_prerequisite_overrides_the_tiers():
    places = {"q1": ("ch", "design"), "q2": ("ch", "design")}
    objectives = {"q1": ["early"], "q2": ["late"]}
    relations = {
        "objectives": [edge("late", "early")],
        "hubs": [edge("hub-early", "hub-late")],  # hub-early needs hub-late first
    }
    routes = chapter_routes(
        places, objectives, [("hub-early", ["q1"]), ("hub-late", ["q2"])], relations, STAGES
    )
    assert [s.key for s in routes["ch"].stations] == ["hub-late", "hub-early"]


def _client(cards, problems, relations):
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(problems)
    app.dependency_overrides[get_async_knowledge_relations_collection] = lambda: FakeCollection(
        [relations]
    )
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    rounds = FakeRounds()
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    return TestClient(app)


def test_the_route_of_a_chapter_over_the_served_questions():
    base = multi_card()
    chapter = base["scenario"]
    cards = []
    for n, (stage, main) in enumerate([("build", "agents-loop-control"), ("design", "agents-orchestration")]):
        cards.append({
            **base,
            "_id": ObjectId(),
            "question_id": f"q{n}",
            "public": {**base["public"], "id": f"q{n}"},
            "stage": stage,
            "objectives": [main],
        })
    problems = [
        {"key": "loops", "title": "Loops stop early", "order": 0, "question_ids": ["q0"],
         "summary": "names the fix", "synthesis": "names the fix", "see": ["a principle"]},
        {"key": "teams", "title": "Agents talk past each other", "order": 1, "question_ids": ["q1"]},
    ]
    relations = {
        "key": "claude",
        "objectives": [edge("agents-loop-control", "agents-orchestration")],
        "hubs": [edge("loops", "teams", "LEADS_TO", why="once loops stop, split the team")],
    }
    client = _client(cards, problems, relations)
    body = client.get(f"/v2/game/routes/{chapter}", params={"assessment_type": "any"}).json()
    assert [s["key"] for s in body["stations"]] == ["loops", "teams"]
    assert body["stations"][0] == {
        "key": "loops", "title": "Loops stop early", "order": 0, "colour": -1, "count": 1,
        "tier": 1, "stage": "build",
    }
    assert body["links"] == [
        {"source": "loops", "target": "teams", "type": "LEADS_TO", "why": "once loops stop, split the team"}
    ]
    assert body["chapter"] == chapter and body["title"] and body["unplaced"] == 0
    assert "names the fix" not in str(body) and "a principle" not in str(body)
    # Multi-select questions are opt-in, as in every count.
    assert client.get(f"/v2/game/routes/{chapter}").json()["stations"] == []


def test_an_unknown_chapter_is_404():
    client = _client([], [], {"key": "claude"})
    response = client.get("/v2/game/routes/no-such-chapter")
    assert response.status_code == 404
    assert response.json()["code"] == "chapter_not_found"
