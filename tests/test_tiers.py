"""Learning tiers (`knowledge/tiers.py`, knowledge-graph phase 3): the reviewed objective
`REQUIRES` relations order a story round's questions inside a stage, prerequisites first;
a proposal or a cycle never reorders anything, and hand-placed (seed) questions keep
their place."""

from bson import ObjectId
from fastapi.testclient import TestClient

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_game_question_collection,
    get_async_knowledge_relations_collection,
    get_async_rounds_collection,
)
from claude_exam.api.game.card_repository import story_order
from claude_exam.api.main import app
from claude_exam.api.pipeline.story_record import ICA_ORDER
from claude_exam.knowledge.tiers import objective_tiers, tier_of
from fakes import FakeCollection, FakeRounds
from test_contract import MULTI
from test_game_multi import multi_card


def edge(source: str, target: str, status: str = "reviewed") -> dict:
    return {"source": source, "target": target, "type": "REQUIRES", "why": "w", "status": status}


def test_tiers_put_a_prerequisite_before_what_requires_it():
    relations = {"objectives": [edge("b", "a"), edge("c", "b"), edge("c", "a")]}
    assert objective_tiers(relations) == {"a": 0, "b": 1, "c": 2}
    assert tier_of(["c", "a"], objective_tiers(relations)) == 2  # the main objective counts
    assert tier_of(["z"], objective_tiers(relations)) == 0
    assert tier_of([], {}) == 0


def test_only_reviewed_edges_count_and_a_cycle_gives_no_tiers():
    assert objective_tiers({"objectives": [edge("b", "a", "proposed")]}) == {}
    assert objective_tiers({"objectives": [edge("b", "a", "proposed")]}, reviewed_only=False) == {
        "a": 0,
        "b": 1,
    }
    assert objective_tiers({"objectives": [edge("b", "a"), edge("a", "b")]}) == {}
    assert objective_tiers(None) == {}


def test_story_order_sorts_by_tier_inside_a_stage_after_the_seed():
    tiers = {"base": 0, "next": 1}
    doc = lambda qid, order, obj, stage="design": {  # noqa: E731
        "question_id": qid,
        "scenario": "",
        "stage": stage,
        "order": order,
        "objectives": [obj],
    }
    docs = [
        doc("hard-base", ICA_ORDER + 3, "base"),
        doc("easy-next", ICA_ORDER + 1, "next"),
        doc("seed", 5, "next"),
        doc("later-stage", ICA_ORDER, "base", stage="build"),
    ]
    ordered = [d["question_id"] for d in sorted(docs, key=lambda d: story_order(d, tiers))]
    assert ordered == ["seed", "hard-base", "easy-next", "later-stage"]
    # Without tiers: difficulty (`order`) alone, as before.
    assert [d["question_id"] for d in sorted(docs, key=story_order)][:3] == ["seed", "easy-next", "hard-base"]


def test_an_ordered_story_round_serves_prerequisites_first():
    base = multi_card()
    objectives = ["agents-loop-control", "agents-orchestration"]
    cards = []
    for n, (main, difficulty) in enumerate([(objectives[1], 1), (objectives[0], 3)]):
        cards.append(
            {
                **base,
                "_id": ObjectId(),
                "question_id": f"q{n}",
                "public": {**base["public"], "id": f"q{n}"},
                "order": ICA_ORDER + difficulty,
                "objectives": [main],
            }
        )
    relations = {"key": "claude", "hubs": [], "objectives": [edge(objectives[1], objectives[0])]}
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_knowledge_relations_collection] = lambda: FakeCollection([relations])
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    rounds = FakeRounds()
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    client = TestClient(app)
    body = {
        "count": 1,
        "assessment_type": "multi-select",
        "scenario": base["scenario"],
        "ordered": True,
    }
    first = client.post("/v2/game/rounds", json=body)
    assert first.status_code == 201, first.text
    # q1 is harder, but its objective is what q0's requires.
    assert [i["id"] for i in first.json()["items"]] == ["q1"]
    round_id = first.json()["round_id"]
    second = client.post(f"/v2/game/rounds/{round_id}/batches", json={"batch_index": 1, "count": 1})
    assert second.status_code == 200, second.text
    assert [i["id"] for i in second.json()["items"]] == ["q0"]
