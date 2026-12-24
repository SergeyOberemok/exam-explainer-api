"""The wire contract with the Unity game, pinned in files.

- `tests/contract/v2_*.json` (and `fifty_fifty.json`, `error_*.json`): one real response
  per type the game parses, built from fixed data. The Unity EditMode tests parse a copy
  of the same files (`../exam-cards-game/Assets/Tests/EditMode/Contract/`), so a change
  here that the game can't read fails there too.
- `tests/contract/icon_catalog.json`: every icon key the API can send; the game's tests
  check that it ships a picture for each.
- `tests/contract/openapi_game_v2.json`: the OpenAPI schemas and paths of `/v2/game`
  (composed questions, `compose.py`).

After an intended change, regenerate the files here:

    UPDATE_CONTRACT=1 uv run --with pytest pytest tests/test_contract.py

The game's copy is checked or written only with `UNITY_CONTRACT=1` (the API can change
ahead of the client: the client syncs its copy when it follows, then commit both repos):

    UPDATE_CONTRACT=1 UNITY_CONTRACT=1 uv run --with pytest pytest tests/test_contract.py
"""

import json
import os
from pathlib import Path

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from claude_exam.api.dependencies import (
    get_async_campaigns_collection,
    get_async_capability_map_collection,
    get_async_collection,
    get_async_game_question_collection,
    get_async_knowledge_relations_collection,
    get_async_learned_collection,
    get_async_problem_colours_collection,
    get_async_problems_collection,
    get_async_question_findings_collection,
    get_async_rounds_collection,
)
from claude_exam.api.icon_catalog import ICONS
from claude_exam.api.main import app
from claude_exam.api.pipeline import compose
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.api.schemas.decomposition import DecisionFlow
from fakes import FakeCollection, FakeRounds, FakeStore
from test_jobs import (
    _edge,
    _node,
    decomposition_reply,
    flow_reply,
    option_flows_reply,
)

CONTRACT_DIR = Path(__file__).parent / "contract"
UNITY_CONTRACT_DIR = (
    Path(__file__).resolve().parents[2] / "exam-cards-game" / "Assets" / "Tests" / "EditMode" / "Contract"
)
UPDATE = os.environ.get("UPDATE_CONTRACT") == "1"
UNITY = os.environ.get("UNITY_CONTRACT") == "1"
ROUND_ID = "65f000000000000000000001"

Q1 = ObjectId("65f0000000000000000000a1")
Q2 = ObjectId("65f0000000000000000000a2")
Q3 = ObjectId("65f0000000000000000000a3")


def question(oid, text, answers, correct, **kw):
    return {
        "_id": oid,
        "section": "Tools and MCPs",
        "assessment_type": "multiple-choice",
        "correct_response": [correct],
        "prompt": {
            "question": text,
            "answers": answers,
            "feedbacks": [f"Feedback for {a}." for a in answers],
            "explanation": f"Why: {text}",
        },
        **kw,
    }


EXAM = [
    question(
        Q1,
        "SCENARIO: You are building a customer support resolution agent.\n\n"
        "QUESTION: Which header carries the API key?",
        ["Authorization", "x-api-key", "X-Key"],
        "b",
    ),
    question(Q2, "What caches prompts?", ["cache_control", "retries", "batches", "tools"], "a"),
    question(Q3, "Which <tag> is literal?", ["<example>", "<b>", "none"], "a"),
]
# Q1 is decomposed: the stored parts and entities (with icons) of its record; the V2_*
# pieces below complete it.
DECOMPOSITION = [
    {
        "_id": ObjectId("65f0000000000000000000e1"),
        "question_id": str(Q1),
        "text_hash": text_hash(EXAM[0]),
        "parts": [
            {"role": "context", "text": "A support agent calls the API.", "entity_ids": ["e1"]},
            {
                "role": "background",
                "text": "The API authenticates each request before it processes it.",
                "entity_ids": ["e1"],
            },
            {
                "role": "analogy",
                "text": "A guard stops a visitor who holds the pass the wrong way.",
                "entity_ids": ["e1"],
            },
            {"role": "ask", "text": "Which header carries the API key?", "entity_ids": ["e1"]},
        ],
        "entities": {
            "question_icon": "credential",
            "question": [
                {"name": "API Key", "kind": "object", "aliases": ["key"], "ref": "e1", "icon": "credential"},
                {"name": "Send Request", "kind": "action", "aliases": [], "icon": "send"},
            ],
            "answers": [
                {
                    "icon": "permission",
                    "entities": [
                        {
                            "name": "Authorization",
                            "kind": "object",
                            "aliases": ["auth header"],
                            "icon": "retired-key",
                        }
                    ],
                },
                {"entities": [{"name": "x-api-key", "kind": "object", "aliases": []}]},
                {"icon": "tags", "entities": []},
            ],
        },
    }
]


# Q1 is tagged with learning objectives; the others are not ([] and 0, and no
# misconception). "retired-objective" is no longer in the catalog and is not served.
TAGS = [
    {
        "_id": ObjectId("65f0000000000000000000c1"),
        "question_id": str(Q1),
        "objectives": ["tools-mcp-config", "retired-objective", "tools-errors"],
        "difficulty": 2,
        "distractors": [
            {"confused_with": None, "misconception": "Any HTTP auth header carries the key."},
            None,
            {"confused_with": "tools-descriptions", "misconception": "Header names are free to choose."},
        ],
    }
]


# Q1 belongs to the "support" chapter (its scenario paragraph) and has a story record;
# the others have no chapter and no story.
STORY = [
    {
        "_id": ObjectId("65f0000000000000000000d1"),
        "question_id": str(Q1),
        "text_hash": text_hash(EXAM[0]),
        "scenario": "support",
        "stage": "build",
        "order": 1,
        "beat": "The first API call of the support agent is refused.",
        "win": "The agent reaches the API.",
        "fail": "Every call still comes back unauthorized.",
        "origin": "seed",
    }
]


def check(name: str, body: dict) -> None:
    text = json.dumps(body, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    targets = [CONTRACT_DIR / name]
    if UNITY and UNITY_CONTRACT_DIR.parent.is_dir():
        targets.append(UNITY_CONTRACT_DIR / name)
    for path in targets:
        if UPDATE:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        else:
            assert path.is_file(), f"{path} is missing; run with UPDATE_CONTRACT=1"
            assert path.read_text(encoding="utf-8") == text, (
                f"{path} differs from the API's {name}; if intended, run with UPDATE_CONTRACT=1"
            )


def test_icon_catalog():
    check("icon_catalog.json", {"keys": [icon.key for icon in ICONS]})


# --- /v2/game: composed questions -------------------------------------------------------

# Q1 composed from fixed records: its decomposition (the stored parts and entities
# above, a decomposition whose answer options name what each answer proposes, a flow),
# its objectives and its story.
V2_SEMANTIC = decomposition_reply(3)
V2_SEMANTIC["entities"][0].update({"name": "API Key", "type": "artifact", "aliases": ["key"]})
V2_SEMANTIC["entities"].append(
    {
        "id": "e3",
        "name": "x-api-key",
        "type": "concept",
        "aliases": [],
        "description": "A header",
        "source_status": "inferred",
        "evidence": "",
    }
)
V2_SEMANTIC["answer_options"] = [
    {"index": 0, "mechanism": "Send the key as a bearer token", "entity_ids": ["e1"]},
    {"index": 1, "mechanism": "Send the key in its own header", "entity_ids": ["e1", "e3"]},
    {"index": 2, "mechanism": "Send the key in a custom header", "entity_ids": ["e1"]},
]
V2_SEMANTIC["events"] = [
    {
        "id": "v1",
        "name": "sends a request with the key",
        "actor_id": None,
        "target_id": "e1",
        "input_ids": [],
        "output_ids": [],
        "sequence": 1,
        "source_status": "inferred",
        "evidence": "",
    }
]
V2_ICONS = {
    "question": "api",
    "answers": ["credential", "parameter", "tags"],
    "entities": {"e1": "credential", "e2": "idea", "e3": "parameter"},
    "actions": {"v1": "send"},
}
V2_DECOMPOSITION = {
    **DECOMPOSITION[0],
    "semantic": V2_SEMANTIC,
    "icons": V2_ICONS,
    "icons_ica": {"model_id": "claude-sonnet-5-5", "finish_reason": "stop", "total_tokens": 1, "attempts": 1},
    "flow": flow_reply(),
    # The analogy's setup is the briefing's `analogy` part above; the payoff is key.
    "analogy": {
        "setup": "A guard stops a visitor who holds the pass the wrong way.",
        "mapping": [{"element": "the pass", "entity_id": "e1"}],
    },
    "analogy_payoff": {"text": "The guard reads the pass only in its own slot."},
    # Q1's tools carry their steps; the multi-select and developer cards have none, as
    # a question composed before the step ran.
    "option_flows": option_flows_reply(3),
}


# The vault's entity catalog (`entity_catalog.py`): the API key is a canonical Claude
# entity and sending a request an action class, so the card carries their keys.
V2_ENTITY_CATALOG = {
    "entities": [
        {"key": "api-key", "name": "API key", "kind": "claude", "type": "object", "icons": ["credential"]},
        {
            "key": "send",
            "name": "Send",
            "kind": "action",
            "icons": ["send"],
            "aliases": ["sends a request with the key"],
        },
    ]
}


def with_answer_texts(composed: dict, story: dict, tags: dict, highlights=(), partial=()) -> dict:
    """A composed document with the answer texts of the contract that no step writes any
    more (consequences, beats, rule, resolution flow, keywords, ...), as rounds stored
    before 2026-12-20 hold them: the contract still serves every field."""
    key = composed["key"]
    correct = key["correct_indices"]
    needs = ["No edit before review"]
    flow = DecisionFlow(
        visualization=flow_reply()["visualization"],
        trigger="Work starts",
        nodes=[
            _node("n1", "start", "Work starts"),
            _node("n2", "process", "Edits happen"),
            _node("n4", "process", "Plan before editing", added=True),
            _node("n5", "end", "Reviewed changes", added=True),
        ],
        edges=[_edge("n1", "n2"), _edge("n2", "n4", added=True), _edge("n4", "n5", added=True)],
    )
    outcomes = []
    for o in key["outcomes"]:
        i, right = o["index"], o["index"] in correct
        outcomes.append(
            {
                **o,
                "impact": "partial" if i in partial else o["impact"],
                "consequence": "The review goes well." if right else "The edits land unreviewed.",
                "misconception": "" if right else tags["distractors"][i]["misconception"],
                "reason": "Because.",
                "gaps": [] if right else ["Edits before review"],
                "supported_requirements": needs if right else [],
                "beats": [
                    {"kind": "action", "text": "The team tries it."},
                    {"kind": "signal", "text": "The review log shows the result."},
                ],
                "finding": "Reviews need to come before edits.",
                "next_move": "Look at when the review happens.",
            }
        )
    key = {
        **key,
        "outcomes": outcomes,
        "rule": "Plan first when edits need review.",
        "answer_requirements": needs,
        "win": story["win"],
        "fail": story["fail"],
        "resolution_flow": compose.game_flow(flow.model_dump()).model_dump(),
        **({"highlights": list(highlights)} if highlights else {}),
    }
    return {**composed, "key": key, "public": {**composed["public"], "requirements": needs}}


def v2_cards() -> list[dict]:
    composed, lacks = compose.compose(EXAM[0], TAGS[0], STORY[0], V2_DECOMPOSITION, V2_ENTITY_CATALOG)
    assert lacks == []
    # The keywords (`/rounds/{id}/highlights/{question_id}`): all of them after answering,
    # the ones that only add context before.
    composed = with_answer_texts(composed, STORY[0], TAGS[0], ["API key", "request header"], partial=[2])
    return [{**composed, "_id": ObjectId("65f0000000000000000000f1"), "question_id": str(Q1), "held": False}]


@pytest.fixture
def client_v2():
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(v2_cards())
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection(EXAM)
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    # The vault's pushed findings; the game sees only a problem's key, title, order and
    # colour and a question's tags.
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(
        [
            {
                "key": "api-keys-leak",
                "title": "API keys leak into requests",
                "order": 0,
                "summary": "s",
                "question_ids": [str(Q1)],
                "see": ["Isolation comes from scoping"],
                "synthesis": "s",
            },
            {
                "key": "empty-problem",
                "title": "A problem with no served question",
                "order": 1,
                "summary": "",
                "question_ids": [str(Q2)],
                "see": [],
                "synthesis": "",
            },
        ]
    )
    # Each problem's crate colour: a slot of its own, not its order.
    app.dependency_overrides[get_async_problem_colours_collection] = lambda: FakeCollection(
        [
            {"key": "api-keys-leak", "colour": 3},
            {"key": "empty-problem", "colour": 30},
        ]
    )
    # The capability map: problems by key under capabilities and domains.
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(
        [
            {
                "key": "claude",
                "root": "Claude",
                "domains": [
                    {
                        "key": "security",
                        "title": "Security and data",
                        "summary": "Control outside the model.",
                        "order": 0,
                        "capabilities": [
                            {
                                "title": "API keys, workspaces and federation",
                                "problem_keys": ["api-keys-leak"],
                            }
                        ],
                    },
                    {
                        "key": "api",
                        "title": "Messages API",
                        "summary": "One endpoint.",
                        "order": 1,
                        "capabilities": [{"title": "Request contract", "problem_keys": ["empty-problem"]}],
                    },
                ],
                "relations": [{"source": "api", "target": "security", "label": "keys authenticate requests"}],
            }
        ]
    )
    # The curated relations: the reviewed one joins a problem with no question in Q1's
    # chapter, so the chapter's route has no link.
    app.dependency_overrides[get_async_knowledge_relations_collection] = lambda: FakeCollection(
        [
            {
                "key": "claude",
                "objectives": [],
                "hubs": [
                    {
                        "source": "api-keys-leak",
                        "target": "empty-problem",
                        "type": "CONTRASTS_WITH",
                        "why": "w",
                        "evidence": [],
                        "status": "reviewed",
                    }
                ],
            }
        ]
    )
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection(
        [
            {
                "question_id": str(Q1),
                "title": "Send the key in a header",
                "tags": ["tools-and-mcps", "domain-2", "pattern/partial", "pattern/near-twin"],
            },
        ]
    )
    return TestClient(app)


def test_game_v2_flow_responses(client_v2):
    client = client_v2
    game_round = client.post("/v2/game/rounds", json={"count": 2}).json()
    rid = game_round["round_id"]
    check("v2_round.json", {**game_round, "round_id": ROUND_ID})
    base = f"/v2/game/rounds/{rid}"
    check("fifty_fifty.json", client.post(f"{base}/fifty-fifty", json={"question_id": str(Q1)}).json())
    # Before answering, only the keywords that add context: "request header" is shown
    # nowhere before answering.
    check("v2_highlights_context.json", client.get(f"{base}/highlights/{Q1}").json())
    check(
        "v2_answer.json",
        client.post(f"{base}/answers", json={"question_id": str(Q1), "answer_index": 1}).json(),
    )
    check("v2_highlights.json", client.get(f"{base}/highlights/{Q1}").json())
    conflict = client.post(f"{base}/answers", json={"question_id": str(Q1), "answer_index": 2})
    assert conflict.status_code == 409
    check("error_already_answered.json", conflict.json())
    other = client.post("/v2/game/rounds", json={"count": 1}).json()["round_id"]
    check(
        "v2_answer_wrong.json",
        client.post(
            f"/v2/game/rounds/{other}/answers", json={"question_id": str(Q1), "answer_index": 2}
        ).json(),
    )
    # A Reveal, with a charge as if a secret crate had earned it.
    revealing = client.post("/v2/game/rounds", json={"count": 1}).json()["round_id"]
    rounds = app.dependency_overrides[get_async_rounds_collection]()
    rounds.docs[ObjectId(revealing)]["reveal_remaining"] = 1
    check(
        "v2_reveal.json",
        client.post(f"/v2/game/rounds/{revealing}/reveal", json={"question_id": str(Q1)}).json(),
    )
    check("v2_round_state.json", {**client.get(base).json(), "round_id": ROUND_ID})
    gone = client.get(f"/v2/game/rounds/{'0' * 24}")
    assert gone.status_code == 404
    check("error_round_not_found.json", gone.json())
    check("v2_batch_empty.json", client.post(f"{base}/batches", json={"batch_index": 1}).json())
    check("v2_add_question.json", client.post(f"{base}/questions", json={"question_id": str(Q1)}).json())
    check("v2_search.json", client.post("/v2/search/game-questions", json={"q": "key"}).json())
    check("v2_story.json", client.get("/v2/game/story").json())
    check("v2_problems.json", client.get("/v2/game/problems").json())
    check("v2_capability_map.json", client.get("/v2/game/capability-map").json())
    # Q1's chapter as a route: one station, no relation between stations (the one stored
    # names a problem with no served question in the chapter).
    check("v2_route.json", client.get("/v2/game/routes/support").json())
    check("v2_tags.json", client.get("/v2/game/tags").json())
    check("v2_objectives.json", client.get("/v2/game/objectives").json())
    check(
        "v2_round_problem.json",
        {
            **client.post("/v2/game/rounds", json={"count": 50, "problem": "api-keys-leak"}).json(),
            "round_id": ROUND_ID,
        },
    )
    # A selection of several problems on the capability map, and a whole map domain, as the
    # game sends them (every field, the unused ones empty).
    picked = {"count": 50, "problem": "", "domain": "", "tag": ""}
    check(
        "v2_round_problems.json",
        {
            **client.post(
                "/v2/game/rounds",
                json={**picked, "problems": ["api-keys-leak", "empty-problem", "unknown-problem"]},
            ).json(),
            "round_id": ROUND_ID,
        },
    )
    check(
        "v2_round_domain.json",
        {
            **client.post("/v2/game/rounds", json={**picked, "problems": [], "domain": "security"}).json(),
            "round_id": ROUND_ID,
        },
    )
    assert client.post("/v2/game/rounds", json={**picked, "problems": [], "domain": "api"}).status_code == 404
    # The same selection as a story walk: in story order, each card with its chapter and
    # station; its read-back carries the walk too.
    walked = client.post(
        "/v2/game/rounds",
        json={**picked, "problems": ["api-keys-leak", "empty-problem"], "ordered": True, "walk": "route"},
    ).json()
    check("v2_round_walk.json", {**walked, "round_id": ROUND_ID})
    check(
        "v2_round_state_walk.json",
        {**client.get(f"/v2/game/rounds/{walked['round_id']}").json(), "round_id": ROUND_ID},
    )


def test_game_v2_campaign_responses(client_v2):
    """A map domain's campaign: the round, a scored answer with its doors, the campaign
    once its only act is finished, and the round read back."""
    client = client_v2
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection(
        [
            {
                "domain": "security",
                "kind": "architect",
                "title": "The Locked Door",
                "goal": "Get the support agent through the door.",
                "opening": "Nothing answers this morning.",
                "meter": {"name": "Trust", "levels": ["Full", "Good", "Shaky", "Low", "Gone"]},
                "acts": [
                    {
                        "hub": "api-keys-leak",
                        "title": "Knocking",
                        "intro": "The first call fails.",
                        "outro": "The door opens for the right header.",
                        "question_ids": [str(Q1)],
                    }
                ],
                "bridges": [],
                "endings": {
                    "good": "Every call is let in.",
                    "mixed": "Most calls are let in.",
                    "bad": "The door stays shut.",
                },
                "doors": {
                    str(Q1): [
                        {
                            "target": str(Q2),
                            "type": "LEADS_TO",
                            "answer": None,
                            "line": "With the door open, the next queue forms.",
                        },
                        {
                            "target": "65f0000000000000000000a3",
                            "type": "REPAIRS",
                            "answer": 0,
                            "line": "The refused calls pile up somewhere else.",
                        },
                        {
                            "target": str(Q2),
                            "type": "REPAIRS",
                            "answer": 2,
                            "line": "Never sent for answer 0.",
                        },
                    ]
                },
            }
        ]
    )
    body = {
        "count": 50,
        "problem": "",
        "problems": [],
        "domain": "security",
        "tag": "",
        "kind": "architect",
        "ordered": True,
        "walk": "route",
        "campaign": True,
    }
    started = client.post("/v2/game/rounds", json=body).json()
    base = f"/v2/game/rounds/{started['round_id']}"
    check("v2_round_campaign.json", {**started, "round_id": ROUND_ID})
    assert "The door opens" not in json.dumps(started) and "queue" not in json.dumps(started)
    check(
        "v2_answer_campaign.json",
        client.post(f"{base}/answers", json={"question_id": str(Q1), "answer_index": 0}).json(),
    )
    check("v2_campaign.json", client.get(f"{base}/campaign").json())
    check("v2_round_state_campaign.json", {**client.get(base).json(), "round_id": ROUND_ID})


# Q4: a multi-select question ("Select TWO", A and C correct), played one pick per call.
Q4 = ObjectId("65f0000000000000000000a4")
MULTI = {
    **question(
        Q4,
        "Which TWO settings keep the key out of logs? (Select TWO.)",
        ["Redact headers", "Log everything", "Use a secret store", "Print the key"],
        "a",
    ),
    "assessment_type": "multi-select",
    "correct_response": ["a", "c"],
}
MULTI_STORY = {
    **STORY[0],
    "_id": ObjectId("65f0000000000000000000d4"),
    "question_id": str(Q4),
    "text_hash": text_hash(MULTI),
}
MULTI_TAGS = {
    "_id": ObjectId("65f0000000000000000000c4"),
    "question_id": str(Q4),
    "objectives": ["tools-mcp-config"],
    "difficulty": 2,
    "distractors": [
        None,
        {"confused_with": None, "misconception": "Logs are private."},
        None,
        {"confused_with": None, "misconception": "Printing is harmless."},
    ],
}
MULTI_DECOMPOSITION = {
    "_id": ObjectId("65f0000000000000000000e4"),
    "question_id": str(Q4),
    "text_hash": text_hash(MULTI),
    "parts": [{"role": "ask", "text": "Which TWO settings keep the key out of logs?", "entity_ids": []}],
    "entities": {"question_icon": "credential", "question": [], "answers": []},
    "semantic": decomposition_reply(4),
    "icons": {
        "question": "credential",
        "answers": ["permission", "file", "credential", "terminal"],
        "entities": {"e1": "credential", "e2": "idea"},
        "actions": {},
    },
    "flow": flow_reply(),
}


@pytest.fixture
def client_multi():
    composed, lacks = compose.compose(MULTI, MULTI_TAGS, MULTI_STORY, MULTI_DECOMPOSITION)
    assert lacks == []
    composed = with_answer_texts(composed, MULTI_STORY, MULTI_TAGS)
    cards = [{**composed, "_id": ObjectId("65f0000000000000000000f4"), "question_id": str(Q4), "held": False}]
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection([])
    return TestClient(app)


def test_game_v2_multi_select_responses(client_multi):
    client = client_multi
    game_round = client.post("/v2/game/rounds", json={"count": 1, "assessment_type": "multi-select"}).json()
    assert game_round["items"][0]["pick_count"] == 2
    base = f"/v2/game/rounds/{game_round['round_id']}"
    pick = {"question_id": str(Q4)}
    check(
        "v2_answer_multi_first_pick.json",
        client.post(f"{base}/answers", json={**pick, "answer_index": 2}).json(),
    )
    check("v2_round_state_multi_picking.json", {**client.get(base).json(), "round_id": ROUND_ID})
    check(
        "v2_answer_multi_scored.json", client.post(f"{base}/answers", json={**pick, "answer_index": 1}).json()
    )
    check(
        "v2_answer_multi_solved.json", client.post(f"{base}/answers", json={**pick, "answer_index": 0}).json()
    )


# Q5: a developer question (no chapter, a stage only) with five answers, "Select TWO"
# (A and B correct). Served only to a client that lays out more than four cards.
Q5 = ObjectId("65f0000000000000000000a5")
DEVELOPER = {
    **question(
        Q5,
        "A team states only that extraction should be accurate and fast. "
        "Which TWO additions make the requirement testable?",
        [
            "A labeled set with a scoring method and a minimum threshold",
            "A latency bound at a stated percentile and load",
            "The strongest model, trusted as the threshold",
            "Informal approval in review sessions",
            "One layout only, the rest left out",
        ],
        "a",
    ),
    "section": "Applications and Integration",
    "kind": "developer",
    "assessment_type": "multi-select",
    "correct_response": ["a", "b"],
}
DEVELOPER_STORY = {
    **STORY[0],
    "_id": ObjectId("65f0000000000000000000d5"),
    "question_id": str(Q5),
    "text_hash": text_hash(DEVELOPER),
    "scenario": "",
    "stage": "design",
}
DEVELOPER_TAGS = {
    "_id": ObjectId("65f0000000000000000000c5"),
    "question_id": str(Q5),
    "objectives": ["dev-apps-requirements"],
    "difficulty": 2,
    "distractors": [
        None,
        None,
        {"confused_with": None, "misconception": "A strong model is a requirement."},
        {"confused_with": None, "misconception": "Reviewers agree by themselves."},
        {"confused_with": None, "misconception": "A narrow set still measures the workload."},
    ],
}
DEVELOPER_DECOMPOSITION = {
    "_id": ObjectId("65f0000000000000000000e5"),
    "question_id": str(Q5),
    "text_hash": text_hash(DEVELOPER),
    "parts": [
        {"role": "ask", "text": "Which TWO additions make the requirement testable?", "entity_ids": []}
    ],
    "entities": {"question_icon": "test", "question": [], "answers": []},
    "semantic": decomposition_reply(5),
    "icons": {
        "question": "test",
        "answers": ["test", "clock", "model", "user", "file"],
        "entities": {"e1": "test", "e2": "idea"},
        "actions": {},
    },
    "flow": flow_reply(),
}


DEVELOPER_CASE = {
    "question_id": str(Q5),
    "text_hash": text_hash(DEVELOPER),
    "cause": "Accurate and fast name no number, so nobody can say whether a build meets them.",
    "if_wrong": [
        {"index": 2, "then": "The model changes and the requirement still cannot fail."},
        {"index": 3, "then": "Each reviewer approves by their own idea of good."},
        {"index": 4, "then": "The other layouts break in production, unmeasured."},
    ],
}
DEVELOPER_EXPLAINER = {
    "question_id": str(Q5),
    "text_hash": text_hash(DEVELOPER),
    "fact": "A testable requirement states a measure, a limit and the conditions it is measured under.",
    "tests": ["Does it set a number the system can miss?", "Does it cover the real workload?"],
    "options": [
        {"index": i, "results": [{"passes": a, "result": x}, {"passes": b, "result": y}]}
        for i, (a, x, b, y) in enumerate(
            [
                (True, "A minimum score", True, "Labeled examples of it"),
                (True, "A time at a percentile", True, "Measured at a stated load"),
                (False, "A model is no limit", False, "Nothing is measured"),
                (False, "An opinion each time", True, "Reviewers see real output"),
                (True, "A score on one layout", False, "The rest is left out"),
            ]
        )
    ],
    "trap": {
        "index": 4,
        "shared": "Both measure against labeled documents.",
        "difference": "One layout says nothing about the documents that were left out.",
    },
    "terms": [{"term": "percentile", "meaning": "The share of requests that finish within a time."}],
    "ignore": [],
    "rule": "Turn each vague word into a measure, a limit and the conditions it holds under.",
}


@pytest.fixture
def client_developer():
    composed, lacks = compose.compose(
        DEVELOPER,
        DEVELOPER_TAGS,
        DEVELOPER_STORY,
        DEVELOPER_DECOMPOSITION,
        case=DEVELOPER_CASE,
        explainer=DEVELOPER_EXPLAINER,
    )
    assert lacks == []
    composed = with_answer_texts(composed, DEVELOPER_STORY, DEVELOPER_TAGS)
    cards = [
        {**composed, "_id": ObjectId("65f0000000000000000000f5"), "question_id": str(Q5), "held": False},
        *v2_cards(),
    ]
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([DEVELOPER, *EXAM])
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection([])
    return TestClient(app)


def test_game_v2_developer_responses(client_developer):
    client = client_developer
    asks = {"assessment_type": "any", "kind": "developer"}
    # A client that doesn't say how many cards it lays out never gets five.
    assert client.post("/v2/game/rounds", json={"count": 5, **asks}).status_code == 404
    game_round = client.post("/v2/game/rounds", json={"count": 5, **asks, "max_answers": 6}).json()
    assert [c["kind"] for c in game_round["items"]] == ["developer"]
    check("v2_round_developer.json", {**game_round, "round_id": ROUND_ID})
    guided = client.post("/v2/game/rounds", json={"count": 5, **asks, "max_answers": 6, "guide": True}).json()
    check("v2_round_guide.json", {**guided, "round_id": ROUND_ID})
    base = f"/v2/game/rounds/{game_round['round_id']}"
    pick = {"question_id": str(Q5)}
    client.post(f"{base}/answers", json={**pick, "answer_index": 0})
    check(
        "v2_answer_developer_scored.json",
        client.post(f"{base}/answers", json={**pick, "answer_index": 1}).json(),
    )
    architect = client.post(
        "/v2/game/rounds", json={"count": 5, "assessment_type": "any", "kind": "architect", "max_answers": 6}
    ).json()
    assert [c["kind"] for c in architect["items"]] == ["architect"]
    architect_base = f"/v2/game/rounds/{architect['round_id']}"
    # Its batches stay in the exam: the developer card is never drawn into it.
    assert client.post(f"{architect_base}/batches", json={"batch_index": 1}).json()["items"] == []
    # Search adds across exams, within the round's answer limit.
    assert client.post(f"{architect_base}/questions", json=pick).status_code == 200
    four = client.post("/v2/game/rounds", json={"count": 1, "assessment_type": "any"}).json()["round_id"]
    refused = client.post(f"/v2/game/rounds/{four}/questions", json=pick)
    assert refused.status_code == 422 and refused.json()["code"] == "question_not_playable"
    found = client.post("/v2/search/game-questions", json={"q": "testable", "assessment_type": "any"}).json()
    assert str(Q5) not in [c["id"] for c in found["items"]]
    found = client.post(
        "/v2/search/game-questions", json={"q": "testable", "assessment_type": "any", "max_answers": 6}
    ).json()
    assert str(Q5) in [c["id"] for c in found["items"]]
    lists = {"assessment_type": "any", "kind": "developer", "max_answers": 6}
    check("v2_objectives_developer.json", client.get("/v2/game/objectives", params=lists).json())
    check("v2_sections_developer.json", client.get("/v2/game/sections", params=lists).json())


def test_game_v2_empty_round_responses(client_developer):
    """The game's freeflow: a round with no questions, then search results of both exams
    added one by one."""
    client = client_developer
    started = client.post(
        "/v2/game/rounds", json={"count": 1, "assessment_type": "any", "max_answers": 6, "empty": True}
    ).json()
    assert started["items"] == [] and started["total"] == 0
    check("v2_round_empty.json", {**started, "round_id": ROUND_ID})
    base = f"/v2/game/rounds/{started['round_id']}"
    assert client.post(f"{base}/batches", json={"batch_index": 1}).json() == {
        "batch_index": 1,
        "items": [],
        "remaining": 0,
        "walk": [],
    }
    for added in (Q5, Q1):
        assert client.post(f"{base}/questions", json={"question_id": str(added)}).status_code == 200
    client.post(f"{base}/answers", json={"question_id": str(Q1), "answer_index": 1})
    state = client.get(base).json()
    assert [c["id"] for c in state["items"]] == [str(Q5), str(Q1)]
    assert [c["kind"] for c in state["items"]] == ["developer", "architect"]
    assert [a["question_id"] for a in state["answers"]] == [str(Q1)]
    assert (state["batch_count"], state["remaining"]) == (1, 0)
    check("v2_round_state_empty.json", {**state, "round_id": ROUND_ID})


PLAYER = "0123456789abcdef0123456789abcdef"


def test_game_v2_learned_responses(client_v2):
    """A player's correct answer is learned: their counts, a search that marks it, "new
    only" rounds and counts without it, and the reset."""
    learned = FakeStore()
    app.dependency_overrides[get_async_learned_collection] = lambda: learned
    client = client_v2
    rid = client.post("/v2/game/rounds", json={"count": 2, "player_id": PLAYER}).json()["round_id"]
    client.post(f"/v2/game/rounds/{rid}/answers", json={"question_id": str(Q1), "answer_index": 1})
    check("v2_learned.json", client.get(f"/v2/game/players/{PLAYER}/learned").json())
    found = client.post("/v2/search/game-questions", json={"q": "key", "player_id": PLAYER}).json()
    assert found["learned_ids"] == [str(Q1)]
    check("v2_search_learned.json", found)
    # The bank's only question is learned: a "new only" round has nothing left.
    fresh = client.post("/v2/game/rounds", json={"count": 2, "player_id": PLAYER, "new_only": True})
    assert (fresh.status_code, fresh.json()["code"]) == (404, "no_questions")
    counts = client.get("/v2/game/story", params={"player_id": PLAYER, "new_only": True}).json()
    assert sum(c["count"] for c in counts["chapters"]) == 0
    check(
        "v2_learned_reset.json",
        client.post(f"/v2/game/players/{PLAYER}/learned/reset", json={"kind": ""}).json(),
    )


def test_game_v2_device_save_responses(client_v2):
    """The device's board save kept on a round, and the player's saved rounds read back
    after a reinstall (the round id and the time are fixed for the snapshot)."""
    client = client_v2
    rid = client.post("/v2/game/rounds", json={"count": 2, "player_id": PLAYER}).json()["round_id"]
    progress = f'{{"roundId":"{ROUND_ID}","request":"board","questionIds":["{Q1}"],"done":false}}'
    saved = client.put(f"/v2/game/rounds/{rid}/device", json={"progress": progress}).json()
    assert saved["round_id"] == rid and saved["saved_at"].endswith("Z")
    check("v2_round_device_saved.json", {"round_id": ROUND_ID, "saved_at": "2026-12-18T10:00:00.000Z"})
    listed = client.get(f"/v2/game/players/{PLAYER}/rounds").json()
    assert [(i["round_id"], i["progress"]) for i in listed["items"]] == [(rid, progress)]
    check(
        "v2_saved_rounds.json",
        {
            "items": [
                {**i, "round_id": ROUND_ID, "saved_at": "2026-12-18T10:00:00.000Z"} for i in listed["items"]
            ]
        },
    )


def test_validation_error_response(client_v2):
    check("error_validation.json", client_v2.post("/v2/game/rounds", json={"count": 0}).json())


def test_openapi_game_schema():
    prefixes, name = ("/v2/game", "/v2/search/game"), "openapi_game_v2.json"
    spec = app.openapi()
    paths = {p: v for p, v in spec["paths"].items() if p.startswith(prefixes)}
    used = set()

    def collect(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if ref and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[1]
                if name not in used:
                    used.add(name)
                    collect(spec["components"]["schemas"][name])
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    collect(paths)
    schemas = {n: spec["components"]["schemas"][n] for n in sorted(used)}
    snapshot = {"paths": paths, "schemas": schemas}
    path = CONTRACT_DIR / name
    text = json.dumps(snapshot, indent=2, sort_keys=True) + "\n"
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        assert path.is_file() and path.read_text(encoding="utf-8") == text, (
            "The game API's OpenAPI schema changed; if intended, run with UPDATE_CONTRACT=1"
        )
