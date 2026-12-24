"""A round that plays a campaign (`campaign` on `POST /v2/game/rounds`): its order, what
its texts reveal and when, and the doors a scored answer opens."""

import json

import pytest

from fakes import FakeCollection
from test_game_v2 import many, no_backoff  # noqa: F401  (fixtures)

from claude_exam.api.dependencies import (
    get_async_campaigns_collection,
    get_async_capability_map_collection,
    get_async_game_question_collection,
    get_async_problems_collection,
)
from claude_exam.api.game.card_service import current_campaign, open_doors
from claude_exam.api.main import app
from claude_exam.knowledge import campaign as cp

SPOILERS = ("OUTRO", "BRIDGE", "ENDING", "INTRO-2", "REPAIR-LINE", "NEXT-LINE", "LEAD-LINE")


@pytest.fixture
def story(many):  # noqa: F811
    """Five questions in two problems, played backwards by their campaign: act one holds
    questions 4 and 3, act two 2 and 0; question 1 is newer than the campaign."""
    ids, client, rounds = many
    problems = [
        {"key": "one", "title": "One", "order": 0, "question_ids": [ids[3], ids[4]]},
        {"key": "two", "title": "Two", "order": 1, "question_ids": [ids[0], ids[1], ids[2]]},
    ]
    cmap = [
        {
            "key": "claude",
            "domains": [
                {
                    "key": "cost",
                    "title": "Cost",
                    "order": 0,
                    "capabilities": [{"title": "All", "problem_keys": ["one", "two"]}],
                }
            ],
        }
    ]
    door = {"answer": None}
    campaign = {
        "domain": "cost",
        "kind": "architect",
        "title": "T",
        "goal": "G",
        "opening": "O",
        "meter": {"name": "Bill", "levels": ["a", "b", "c", "d", "e"]},
        "acts": [
            {
                "hub": "one",
                "title": "Act 1",
                "intro": "INTRO-1",
                "outro": "OUTRO-1",
                "question_ids": [ids[4], ids[3]],
            },
            {
                "hub": "two",
                "title": "Act 2",
                "intro": "INTRO-2",
                "outro": "OUTRO-2",
                "question_ids": [ids[2], ids[0]],
            },
        ],
        "bridges": ["BRIDGE-1"],
        "endings": {"good": "ENDING-G", "mixed": "ENDING-M", "bad": "ENDING-B"},
        "doors": {
            ids[4]: [
                {**door, "target": ids[3], "type": "NEXT", "line": "NEXT-LINE"},
                {"answer": 0, "target": ids[2], "type": "REPAIRS", "line": "REPAIR-LINE-0"},
                {"answer": 2, "target": ids[0], "type": "REPAIRS", "line": "REPAIR-LINE-2"},
            ],
            ids[3]: [{**door, "target": ids[0], "type": "LEADS_TO", "line": "LEAD-LINE"}],
        },
    }
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(problems)
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(cmap)
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([campaign])
    return ids, client


BODY = {"domain": "cost", "kind": "architect", "ordered": True, "walk": "route", "campaign": True, "count": 5}


def start(client, **changes):
    response = client.post("/v2/game/rounds", json={**BODY, **changes})
    assert response.status_code == 201, response.text
    body = response.json()
    return f"/v2/game/rounds/{body['round_id']}", body


def answer(client, base, qid, index=1):
    return client.post(f"{base}/answers", json={"question_id": qid, "answer_index": index}).json()


def test_the_round_is_served_in_the_campaigns_order(story):
    ids, client = story
    base, body = start(client)
    # The newer question closes the act of its problem.
    assert [c["id"] for c in body["items"]] == [ids[4], ids[3], ids[2], ids[0], ids[1]]
    assert [w["station"] for w in body["walk"]] == ["one", "one", "two", "two", "two"]
    c = body["campaign"]
    assert (c["key"], c["title"], c["meter"]["name"]) == ("cost", "T", "Bill")
    assert [(a["station"], a["intro"], a["finished"]) for a in c["acts"]] == [
        ("one", "INTRO-1", False),
        ("two", "", False),
    ]


def test_nothing_the_answers_teach_leaves_before_they_are_given(story):
    ids, client = story
    base, body = start(client)
    state = client.get(base).json()
    for text in (json.dumps(body), json.dumps(state), client.get(f"{base}/campaign").text):
        assert not [s for s in SPOILERS if s in text]


def test_a_scored_answer_opens_its_doors_and_only_the_repair_of_its_own_mistake(story):
    ids, client = story
    base, _ = start(client)
    wrong = answer(client, base, ids[4], 2)
    assert [(d["type"], d["question_id"], d["line"]) for d in wrong["doors"]] == [
        ("NEXT", ids[3], "NEXT-LINE"),
        ("REPAIRS", ids[0], "REPAIR-LINE-2"),
    ]
    # A retry and a round read back say the same.
    assert answer(client, base, ids[4], 2)["doors"] == wrong["doors"]
    assert client.get(base).json()["answers"][0]["doors"] == wrong["doors"]
    assert client.get(f"{base}/answers/{ids[4]}").json()["doors"] == wrong["doors"]
    base, _ = start(client)
    assert [d["type"] for d in answer(client, base, ids[4])["doors"]] == ["NEXT"]


def test_a_question_is_offered_once_by_the_line_about_the_mistake():
    entry = {
        "doors": [
            {"target": "b", "type": "NEXT", "answer": None, "line": "on"},
            {"target": "c", "type": "DEEPENS", "answer": None, "line": "deeper"},
            {"target": "b", "type": "REPAIRS", "answer": 3, "line": "your mistake"},
        ]
    }
    assert [(d.question_id, d.line) for d in open_doors(entry, [3])] == [
        ("b", "your mistake"),
        ("c", "deeper"),
    ]
    assert [(d.question_id, d.line) for d in open_doors(entry, [1])] == [("b", "on"), ("c", "deeper")]


def test_an_act_tells_what_it_taught_once_all_of_it_is_scored(story):
    ids, client = story
    base, _ = start(client)
    answer(client, base, ids[4])
    assert "OUTRO" not in client.get(f"{base}/campaign").text
    answer(client, base, ids[3], 0)
    view = client.get(f"{base}/campaign").json()
    first, second = view["acts"]
    assert (first["finished"], first["outro"], first["bridge"]) == (True, "OUTRO-1", "BRIDGE-1")
    assert (second["finished"], second["intro"], second["outro"]) == (False, "INTRO-2", "")
    assert not view["finished"] and view["endings"]["good"] == ""
    for i in (2, 0, 1):
        answer(client, base, ids[i])
    view = client.get(f"{base}/campaign").json()
    assert view["finished"] and view["endings"]["bad"] == "ENDING-B" and view["acts"][1]["outro"] == "OUTRO-2"
    assert client.get(base).json()["campaign"] == view


def test_an_act_still_loading_is_not_finished(story):
    ids, client = story
    base, _ = start(client, count=1)
    answer(client, base, ids[4])
    assert not client.get(f"{base}/campaign").json()["acts"][0]["finished"]
    batch = client.post(f"{base}/batches", json={"batch_index": 1, "count": 2}).json()
    assert [c["id"] for c in batch["items"]] == [ids[3], ids[2]]
    # Its doors came with the batch.
    assert [d["type"] for d in answer(client, base, ids[3])["doors"]] == ["LEADS_TO"]
    assert client.get(f"{base}/campaign").json()["acts"][0]["finished"]


def test_the_clients_board_alone_decides_what_is_finished(story):
    """A board cut short: the round could serve more, or holds a batch the client never got."""
    ids, client = story
    base, _ = start(client, count=3, board_size=5)
    for i in (4, 3, 2):
        answer(client, base, ids[i])
    assert not client.get(f"{base}/campaign").json()["finished"]
    view = client.get(f"{base}/campaign", params={"board": 3}).json()
    assert view["finished"] and view["endings"]["good"] == "ENDING-G"
    client.post(f"{base}/batches", json={"batch_index": 1, "count": 2})
    assert not client.get(f"{base}/campaign").json()["finished"]
    assert client.get(f"{base}/campaign", params={"board": 3}).json() == view


def test_a_board_with_a_question_to_answer_is_not_finished(story):
    ids, client = story
    base, _ = start(client)
    answer(client, base, ids[4])
    view = client.get(f"{base}/campaign", params={"board": 5}).text
    assert not [s for s in ("OUTRO", "BRIDGE", "ENDING", "INTRO-2") if s in view]


def test_a_smaller_board_ends_without_telling_of_acts_it_never_reached(story):
    ids, client = story
    base, _ = start(client, count=2, board_size=2)
    answer(client, base, ids[4])
    answer(client, base, ids[3])
    view = client.get(f"{base}/campaign").json()
    assert view["finished"] and [a["finished"] for a in view["acts"]] == [True, False]
    assert "OUTRO-2" not in json.dumps(view)


@pytest.mark.parametrize(
    "changes", [{"campaign": False}, {"walk": "story"}, {"ordered": False}, {"kind": ""}]
)
def test_any_other_round_has_no_campaign(story, changes):
    ids, client = story
    base, body = start(client, **changes)
    assert body["campaign"]["key"] == "" and body["campaign"]["acts"] == []
    assert answer(client, base, ids[4], 2)["doors"] == []
    assert client.get(f"{base}/campaign").json()["key"] == ""


def test_a_domain_without_a_campaign_is_the_plain_walk(story):
    ids, client = story
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([])
    _, body = start(client)
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([])
    _, plain = start(client, campaign=False)
    assert body["campaign"]["key"] == "" and [c["id"] for c in body["items"]] == [
        c["id"] for c in plain["items"]
    ]


def test_the_campaign_of_an_unknown_round_is_404(story):
    _, client = story
    response = client.get("/v2/game/rounds/6b1e884307f8c470f7a6ffff/campaign")
    assert (response.status_code, response.json()["code"]) == (404, "round_not_found")


def test_a_campaign_file_is_stored_under_this_databases_ids():
    finished = {
        "domain": "cost",
        "kind": "developer",
        "status": "approved",
        "path": [{"hub": "h", "question_ids": ["old1", "old2", "old3"]}],
        "hashes": {"old1": "h1", "old2": "h2", "old3": "h3"},
        "doors": {
            "old1": [
                {"target": "old2", "type": "NEXT", "answer": None, "line": "l"},
                {"target": "old3", "type": "LEADS_TO", "answer": None, "line": "m"},
            ],
            "old2": [],
        },
    }
    texts = {
        "title": "T",
        "goal": "G",
        "opening": "O",
        "meter": {},
        "bridges": {},
        "endings": {},
        "acts": {"h": {"title": "A", "intro": "I", "outro": "X"}},
    }
    doc, missing = cp.stored(finished, texts, {"h1": "new1", "h3": "new3"})
    assert missing == ["old2"]
    assert doc["acts"] == [
        {"hub": "h", "title": "A", "intro": "I", "outro": "X", "question_ids": ["new1", "new3"]}
    ]
    assert [d["target"] for d in doc["doors"]["new1"]] == ["new3"] and "status" not in doc
    assert doc["hashes"] == {"new1": "h1", "new3": "h3"}


def test_a_question_newer_than_the_campaign_holds_back_what_its_act_taught(story):
    ids, client = story
    base, _ = start(client)
    for i in (4, 3, 2, 0):
        answer(client, base, ids[i])
    view = client.get(f"{base}/campaign").json()
    assert not view["acts"][1]["finished"] and "OUTRO-2" not in json.dumps(view)
    answer(client, base, ids[1])
    assert client.get(f"{base}/campaign").json()["acts"][1]["outro"] == "OUTRO-2"


def add(client, base, qid):
    response = client.post(f"{base}/questions", json={"question_id": qid})
    assert response.status_code in (200, 201), response.text


def test_a_question_added_by_its_id_finishes_no_act_and_no_board(story):
    ids, client = story
    base, _ = start(client, count=1, board_size=2)
    add(client, base, ids[2])
    answer(client, base, ids[4])
    answer(client, base, ids[2])
    view = client.get(f"{base}/campaign").json()
    assert not view["finished"] and not any(a["finished"] for a in view["acts"])
    assert not [s for s in ("OUTRO", "BRIDGE", "ENDING", "INTRO-2") if s in json.dumps(view)]


def test_an_added_question_holds_back_its_act_until_it_is_scored(story):
    ids, client = story
    base, _ = start(client, count=1)
    add(client, base, ids[3])
    client.post(f"{base}/batches", json={"batch_index": 1, "count": 1})
    answer(client, base, ids[4])
    assert "OUTRO-1" not in client.get(f"{base}/campaign").text
    answer(client, base, ids[3])
    assert "OUTRO-1" in client.get(f"{base}/campaign").text


def test_an_added_question_of_the_campaign_has_its_station_and_doors(story):
    ids, client = story
    base, _ = start(client, count=1)
    add(client, base, ids[3])
    assert [d["type"] for d in answer(client, base, ids[3])["doors"]] == ["LEADS_TO"]
    walk = {w["question_id"]: w["station"] for w in client.get(base).json()["walk"]}
    assert walk[ids[3]] == "one"


def test_an_edited_or_deleted_question_leaves_the_campaign_without_a_reload():
    campaign = {
        "acts": [{"hub": "h", "question_ids": ["a", "b", "c", "d"]}],
        "hashes": {"a": "1", "b": "2", "c": "3", "d": "4"},
        "doors": {"a": [{"target": "b"}, {"target": "c"}, {"target": "d"}], "b": [{"target": "a"}]},
    }
    # b was edited, c deleted; d's card has no hash, which says nothing.
    now = current_campaign(campaign, {"a": "1", "b": "new", "d": ""})
    assert now["acts"][0]["question_ids"] == ["a", "d"]
    assert now["doors"] == {"a": [{"target": "d"}]}
    assert (
        current_campaign({k: v for k, v in campaign.items() if k != "hashes"}, {})["acts"] == campaign["acts"]
    )


def test_a_round_plays_an_edited_question_at_the_end_of_its_act_without_doors(story):
    ids, client = story
    stored = app.dependency_overrides[get_async_campaigns_collection]().docs[0]
    cards = app.dependency_overrides[get_async_game_question_collection]().docs
    hashes = {c["question_id"]: c["text_hash"] for c in cards}
    edited = {**stored, "hashes": {**hashes, ids[4]: "the old text"}}
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([edited])
    base, body = start(client)
    assert [c["id"] for c in body["items"]][:2] == [ids[3], ids[4]]
    assert answer(client, base, ids[4], 2)["doors"] == []
    assert [d["type"] for d in answer(client, base, ids[3])["doors"]] == ["LEADS_TO"]


def test_a_campaign_of_one_act_ends_with_that_act(many):  # noqa: F811
    ids, client, _ = many
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(
        [{"key": "one", "title": "One", "order": 0, "question_ids": ids}]
    )
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(
        [
            {
                "key": "claude",
                "domains": [
                    {
                        "key": "cost",
                        "title": "Cost",
                        "order": 0,
                        "capabilities": [{"title": "All", "problem_keys": ["one"]}],
                    }
                ],
            }
        ]
    )
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection(
        [
            {
                "domain": "cost",
                "kind": "architect",
                "title": "T",
                "goal": "G",
                "opening": "O",
                "meter": {"name": "Bill", "levels": ["a", "b", "c", "d", "e"]},
                "acts": [
                    {
                        "hub": "one",
                        "title": "Act 1",
                        "intro": "INTRO-1",
                        "outro": "OUTRO-1",
                        "question_ids": ids,
                    }
                ],
                "bridges": [],
                "endings": {"good": "ENDING-G", "mixed": "ENDING-M", "bad": "ENDING-B"},
                "doors": {},
            }
        ]
    )
    base, body = start(client)
    assert [c["id"] for c in body["items"]] == ids
    for qid in ids:
        assert "OUTRO" not in (view := client.get(f"{base}/campaign").text) and "ENDING" not in view
        answer(client, base, qid)
    end = client.get(f"{base}/campaign").json()
    assert end["finished"] and end["endings"]["good"] == "ENDING-G"
    assert [(a["outro"], a["bridge"]) for a in end["acts"]] == [("OUTRO-1", "")]


# --- a part of the campaign -------------------------------------------------------------

SHORT = {
    "opening": "SHORT-O",
    "endings": {"good": "SHORT-G", "mixed": "SHORT-M", "bad": "SHORT-B"},
    "parts": {},
}


@pytest.fixture
def short(story):
    """`story`, whose campaign can be played in part."""
    ids, client = story
    stored = app.dependency_overrides[get_async_campaigns_collection]().docs[0]
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection(
        [{**stored, "short": SHORT}]
    )
    return ids, client


@pytest.mark.parametrize(
    "pick", [{"problem": "two"}, {"problems": ["two"]}, {"problems": ["two", "elsewhere"]}]
)
def test_picked_problems_narrow_the_domain_to_a_short_campaign(short, pick):
    ids, client = short
    base, body = start(client, **pick)
    assert [c["id"] for c in body["items"]] == [ids[2], ids[0], ids[1]] and body["total"] == 3
    c = body["campaign"]
    assert (c["key"], c["opening"], [a["station"] for a in c["acts"]]) == ("cost", "SHORT-O", ["two"])
    # The only act is the first: its intro is there at once, nothing it teaches is.
    assert (
        c["acts"][0]["intro"] == "INTRO-2"
        and "OUTRO" not in json.dumps(body)
        and "SHORT-G" not in json.dumps(body)
    )
    for i in (2, 0):
        answer(client, base, ids[i])
    assert not client.get(f"{base}/campaign").json()["finished"]
    answer(client, base, ids[1])
    view = client.get(f"{base}/campaign").json()
    assert view["finished"] and view["endings"]["good"] == "SHORT-G" and view["acts"][0]["outro"] == "OUTRO-2"


def test_a_short_campaign_opens_no_door_out_of_it(short):
    ids, client = short
    base, _ = start(client, problems=["one"])
    assert [d["question_id"] for d in answer(client, base, ids[4], 2)["doors"]] == [ids[3]]
    assert answer(client, base, ids[3])["doors"] == []


def test_a_short_campaign_keeps_its_order_over_batches_and_a_resume(short):
    ids, client = short
    base, body = start(client, problems=["two"], count=1, board_size=3)
    rest = client.post(f"{base}/batches", json={"batch_index": 1, "count": 5}).json()
    assert [c["id"] for c in body["items"] + rest["items"]] == [ids[2], ids[0], ids[1]]
    state = client.get(base).json()
    assert {w["station"] for w in state["walk"]} == {"two"} and state["campaign"]["opening"] == "SHORT-O"


def test_every_problem_picked_is_the_whole_campaign(short):
    ids, client = short
    _, picked = start(client, problems=["two", "one"])
    _, domain = start(client)
    assert picked["campaign"] == domain["campaign"] and picked["campaign"]["opening"] == "O"
    assert [c["id"] for c in picked["items"]] == [c["id"] for c in domain["items"]]


def test_picks_the_domain_lacks_are_404(short):
    _, client = short
    response = client.post("/v2/game/rounds", json={**BODY, "problems": ["elsewhere"]})
    assert (response.status_code, response.json()["code"]) == (404, "no_questions")


@pytest.mark.parametrize("campaigns", [None, []])
def test_a_pick_without_short_texts_or_a_campaign_is_the_plain_walk_of_the_pick(story, campaigns):
    ids, client = story
    if campaigns is not None:
        app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection(campaigns)
    _, body = start(client, problems=["one"])
    assert body["campaign"]["key"] == "" and {c["id"] for c in body["items"]} == {ids[3], ids[4]}


def test_without_a_campaign_problems_still_add_to_the_domain(short):
    _, client = short
    _, body = start(client, problems=["one"], campaign=False)
    assert body["total"] == 5


def test_an_edited_question_leaves_the_joins_too():
    campaign = {
        "acts": [{"hub": "h", "question_ids": ["a", "b"]}],
        "hashes": {"a": "1", "b": "2"},
        "doors": {},
        "joins": {"a": [{"target": "b"}], "b": [{"target": "a"}]},
    }
    assert current_campaign(campaign, {"a": "1", "b": "new"})["joins"] == {"a": []}
