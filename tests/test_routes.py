"""Chapter routes (`knowledge/routes.py`, knowledge-graph phase 4) and
`GET /v2/game/routes/{chapter}`: a chapter's problems as stations in walking order, the
reviewed relations between them and the passages to other chapters."""

from bson import ObjectId
from fastapi.testclient import TestClient

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_game_question_collection,
    get_async_knowledge_relations_collection,
    get_async_problems_collection,
    get_async_rounds_collection,
)
from claude_exam.api.main import app
from claude_exam.knowledge.routes import chapter_routes, walk_order
from fakes import FakeCollection, FakeRounds
from test_contract import MULTI
from test_game_multi import multi_card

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


def test_walk_order_puts_a_contrast_partner_right_after_its_station():
    rank = {"a": (0, 0), "b": (0, 1), "c": (0, 2), "d": (0, 3)}  # (tier, then the rest)
    # a and d are told apart by the same signal: d follows a, ahead of better-ranked b, c.
    assert walk_order(list(rank), [edge("d", "a", "CONTRASTS_WITH")], rank) == ["a", "d", "b", "c"]
    # a partner still waiting for what it needs is not pulled forward.
    needs = [edge("d", "a", "CONTRASTS_WITH"), edge("d", "c")]
    assert walk_order(list(rank), needs, rank) == ["a", "b", "c", "d"]
    # several ready partners: the lowest rank of them first.
    two = [edge("a", "d", "CONTRASTS_WITH"), edge("a", "c", "CONTRASTS_WITH")]
    assert walk_order(list(rank), two, rank) == ["a", "c", "b", "d"]
    # pairs never chain: d, pulled in by a, does not pull its own partner c.
    chain = [edge("a", "d", "CONTRASTS_WITH"), edge("d", "c", "CONTRASTS_WITH")]
    assert walk_order(list(rank), chain, rank) == ["a", "d", "b", "c"]
    # a partner of a later learning tier waits for its tier.
    tiered = {"a": (0, 0), "b": (0, 1), "d": (1, 0)}
    assert walk_order(list(tiered), [edge("d", "a", "CONTRASTS_WITH")], tiered) == ["a", "b", "d"]


def test_stations_links_and_passages_of_a_chapter():
    places = {
        "q1": ("ch", "build"),
        "q2": ("ch", "build"),
        "q3": ("ch", "design"),
        "q4": ("other", "scale"),
        "q5": ("ch", "scale"),
        "q6": ("", ""),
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
        {
            "source": "hub-late",
            "target": "hub-early",
            "type": "CONTRASTS_WITH",
            "why": "different fixes",
            "status": "reviewed",
        }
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
    app.dependency_overrides[get_async_knowledge_relations_collection] = lambda: FakeCollection([relations])
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    rounds = FakeRounds()
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    return TestClient(app)


def test_the_route_of_a_chapter_over_the_served_questions():
    base = multi_card()
    chapter = base["scenario"]
    cards = []
    for n, (stage, main) in enumerate([("build", "agents-loop-control"), ("design", "agents-orchestration")]):
        cards.append(
            {
                **base,
                "_id": ObjectId(),
                "question_id": f"q{n}",
                "public": {**base["public"], "id": f"q{n}"},
                "stage": stage,
                "objectives": [main],
            }
        )
    problems = [
        {
            "key": "loops",
            "title": "Loops stop early",
            "order": 0,
            "question_ids": ["q0"],
            "summary": "names the fix",
            "synthesis": "names the fix",
            "see": ["a principle"],
        },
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
        "key": "loops",
        "title": "Loops stop early",
        "order": 0,
        "colour": -1,
        "count": 1,
        "tier": 1,
        "stage": "build",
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


def test_the_walk_does_not_depend_on_the_answer_limit():
    """Five-answer questions drop out of a 4-answer client's counts, not out of the order."""
    base = multi_card()
    chapter = base["scenario"]
    cards = []
    for n, (stage, count) in enumerate([("incident", 4), ("design", 5), ("design", 5), ("build", 4)]):
        cards.append(
            {
                **base,
                "_id": ObjectId(),
                "question_id": f"q{n}",
                "public": {**base["public"], "id": f"q{n}"},
                "stage": stage,
                "count": count,
                "objectives": ["agents-loop-control"],
            }
        )
    problems = [
        {"key": "first", "title": "First", "order": 0, "question_ids": ["q0", "q1", "q2"]},
        {"key": "second", "title": "Second", "order": 1, "question_ids": ["q3"]},
    ]
    client = _client(cards, problems, {"key": "claude", "objectives": [], "hubs": []})
    wide = client.get(
        f"/v2/game/routes/{chapter}", params={"assessment_type": "any", "max_answers": 6}
    ).json()
    narrow = client.get(
        f"/v2/game/routes/{chapter}", params={"assessment_type": "any", "max_answers": 4}
    ).json()
    assert [s["key"] for s in wide["stations"]] == ["first", "second"]
    assert [s["key"] for s in narrow["stations"]] == ["first", "second"]
    assert [s["count"] for s in narrow["stations"]] == [1, 1]
    assert narrow["stations"][0]["stage"] == "design"


def test_a_route_round_walks_the_chapter_problem_by_problem():
    """`walk: "route"`: stations in route order, each problem's questions in its list
    (teaching) order, questions in no problem last; batches go on in the same order."""
    base = multi_card()
    chapter = base["scenario"]
    cards = []
    for qid, stage in [("q0", "incident"), ("q1", "design"), ("q2", "build"), ("q3", "design")]:
        cards.append(
            {
                **base,
                "_id": ObjectId(),
                "question_id": qid,
                "public": {**base["public"], "id": qid},
                "stage": stage,
                "objectives": ["agents-loop-control"],
            }
        )
    problems = [
        {"key": "fix", "title": "Fix", "order": 0, "question_ids": ["q0"]},
        {"key": "plan", "title": "Plan", "order": 1, "question_ids": ["q3", "q1"]},
    ]
    relations = {"key": "claude", "objectives": [], "hubs": [edge("fix", "plan", why="plan before fixing")]}
    client = _client(cards, problems, relations)
    body = {"count": 2, "assessment_type": "any", "scenario": chapter, "ordered": True}

    story = client.post("/v2/game/rounds", json=body)
    assert [i["id"] for i in story.json()["items"]] == ["q1", "q3"]  # stage by stage

    first = client.post("/v2/game/rounds", json={**body, "walk": "route"})
    assert first.status_code == 201, first.text
    assert [i["id"] for i in first.json()["items"]] == ["q3", "q1"]
    round_id = first.json()["round_id"]
    second = client.post(f"/v2/game/rounds/{round_id}/batches", json={"batch_index": 1, "count": 2})
    assert [i["id"] for i in second.json()["items"]] == ["q0", "q2"]


def test_a_route_round_of_problems_walks_the_chapters_in_play_order():
    """An ordered round of problems (the capability map's pick) without a chapter: the
    chapters in play order, inside each the route over the picked problems only, and each
    card's chapter and station in `walk` (round, batches and read-back)."""
    from claude_exam.api.scenario_catalog import SCENARIOS

    first_chapter, second_chapter = SCENARIOS[0].key, SCENARIOS[1].key
    base = multi_card()
    cards = []
    for qid, chapter in [
        ("q0", second_chapter),
        ("q1", first_chapter),
        ("q2", first_chapter),
        ("q3", second_chapter),
        ("q4", first_chapter),
    ]:
        cards.append(
            {
                **base,
                "_id": ObjectId(),
                "question_id": qid,
                "public": {**base["public"], "id": qid},
                "scenario": chapter,
                "stage": "design",
                "objectives": ["agents-loop-control"],
            }
        )
    problems = [
        {"key": "fix", "title": "Fix", "order": 0, "question_ids": ["q0", "q2"]},
        {"key": "plan", "title": "Plan", "order": 1, "question_ids": ["q3", "q1"]},
        {"key": "other", "title": "Other", "order": 2, "question_ids": ["q4"]},
    ]
    relations = {"key": "claude", "objectives": [], "hubs": [edge("fix", "plan", why="plan before fixing")]}
    client = _client(cards, problems, relations)
    body = {
        "count": 3,
        "assessment_type": "any",
        "problems": ["fix", "plan"],
        "ordered": True,
        "walk": "route",
    }
    started = client.post("/v2/game/rounds", json=body)
    assert started.status_code == 201, started.text
    # First chapter: plan (needed by fix) then fix; then the second chapter's plan.
    assert [i["id"] for i in started.json()["items"]] == ["q1", "q2", "q3"]
    assert [
        (w["question_id"], w["chapter"], w["station"], w["station_title"]) for w in started.json()["walk"]
    ] == [
        ("q1", first_chapter, "plan", "Plan"),
        ("q2", first_chapter, "fix", "Fix"),
        ("q3", second_chapter, "plan", "Plan"),
    ]
    round_id = started.json()["round_id"]
    batch = client.post(f"/v2/game/rounds/{round_id}/batches", json={"batch_index": 1, "count": 3}).json()
    assert [i["id"] for i in batch["items"]] == ["q0"]
    assert [(w["chapter"], w["station"]) for w in batch["walk"]] == [(second_chapter, "fix")]
    state = client.get(f"/v2/game/rounds/{round_id}").json()
    assert [w["station"] for w in state["walk"]] == ["plan", "fix", "plan", "fix"]
    # Not ordered: a random pick with no walk.
    loose = client.post("/v2/game/rounds", json={**body, "ordered": False}).json()
    assert loose["walk"] == []


def test_a_route_walks_secrets_come_along_the_whole_board_not_its_first_batch():
    """A 24-crate story board served 6 at a time: its two secrets are one in each half
    of the walk, so one is in a batch not served yet (read back once it is)."""
    from claude_exam.api.scenario_catalog import SCENARIOS

    base = multi_card()
    cards = [
        {
            **base,
            "_id": ObjectId(),
            "question_id": f"q{i:02}",
            "public": {**base["public"], "id": f"q{i:02}"},
            "scenario": SCENARIOS[0].key,
            "stage": "design",
            "difficulty": 2,
            "objectives": ["agents-loop-control"],
        }
        for i in range(24)
    ]
    problems = [{"key": "fix", "title": "Fix", "order": 0, "question_ids": [c["question_id"] for c in cards]}]
    client = _client(cards, problems, {"key": "claude", "objectives": [], "hubs": []})
    body = {
        "count": 6,
        "assessment_type": "any",
        "problems": ["fix"],
        "ordered": True,
        "walk": "route",
        "board_size": 24,
    }
    started = client.post("/v2/game/rounds", json=body).json()
    walk = [i["id"] for i in started["items"]]
    round_id = started["round_id"]
    for n in range(1, 4):
        batch = client.post(f"/v2/game/rounds/{round_id}/batches", json={"batch_index": n, "count": 6}).json()
        walk += [i["id"] for i in batch["items"]]
    assert len(walk) == 24
    secrets = started["secret_ids"]
    assert len(secrets) == 2
    assert walk.index(secrets[0]) < 12 <= walk.index(secrets[1])
    state = client.get(f"/v2/game/rounds/{round_id}").json()
    assert state["secret_ids"] == secrets
