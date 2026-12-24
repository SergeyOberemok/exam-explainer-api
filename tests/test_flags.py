"""Marks on a question's texts (`game/flags.py`): a player's open route to put one, and the
study routes that read and close them."""

import copy

import pytest
from fastapi.testclient import TestClient

from claude_exam.api.core import collections
from claude_exam.api.main import app
from fakes import DB, FakeCollection, FakeStore
from test_game_multi import QID, multi_card

PLAYER = "0123456789abcdef0123"
FLAG = f"/v2/game/questions/{QID}/flag"
MARK = {"player_id": PLAYER, "state": "needs_update", "fields": ["fact"], "note": " outdated "}


@pytest.fixture
def client():
    DB[collections.GAME_QUESTION] = FakeCollection([multi_card()])
    DB[collections.QUESTION_FLAGS] = FakeStore(unique=(("player_id", "question_id"),))
    return TestClient(app)


def flags(client, **params):
    return client.get("/examination/flags", params=params).json()


def test_a_mark_is_stored_once_per_player_and_can_be_changed_and_taken_back(client):
    put = client.put(FLAG, json=MARK)
    assert put.status_code == 200
    assert {**put.json(), "flagged_at": ""} == {
        "question_id": QID,
        "state": "needs_update",
        "fields": ["fact"],
        "note": "outdated",
        "flagged_at": "",
    }
    client.put(FLAG, json={"player_id": PLAYER, "state": "needs_review"})
    listed = flags(client)
    assert listed["total"] == 1 and listed["items"][0]["state"] == "needs_review"
    assert flags(client, state="needs_update")["total"] == 0
    client.put(FLAG, json={**MARK, "player_id": "another-player-0001"})
    assert flags(client)["total"] == 2
    assert client.delete(FLAG, params={"player_id": PLAYER}).status_code == 204
    assert flags(client)["total"] == 1


def test_the_player_never_gets_the_texts_the_mark_keeps(client):
    assert "EXPLAINED" not in client.put(FLAG, json=MARK).text
    assert flags(client)["items"][0]["shown"]["cause"] == "EXPLAINED"


def test_a_mark_keeps_the_texts_it_was_put_on(client):
    client.put(FLAG, json=MARK)
    assert flags(client)["items"][0]["rewritten"] is False
    card = copy.deepcopy(multi_card())
    card["key"]["explainer"]["cause"] = "BETTER"
    DB[collections.GAME_QUESTION] = FakeCollection([card])
    mark = flags(client)["items"][0]
    assert mark["rewritten"] is True and mark["shown"]["cause"] == "EXPLAINED"


def test_a_resolved_mark_is_left_out_until_the_player_marks_again(client):
    client.put(FLAG, json=MARK)
    flag_id = flags(client)["items"][0]["id"]
    assert client.post(f"/examination/flags/{flag_id}/resolve").json()["resolved_at"]
    assert flags(client)["total"] == 0 and flags(client, open=False)["total"] == 1
    client.put(FLAG, json=MARK)
    assert flags(client)["total"] == 1
    for unknown in ("nonsense", "65f0000000000000000000aa"):
        missing = client.post(f"/examination/flags/{unknown}/resolve")
        assert (missing.status_code, missing.json()["code"]) == (404, "flag_not_found")


@pytest.mark.parametrize(
    "change",
    [
        {"state": "bad"},
        {"fields": ["key"]},
        {"note": "x" * 501},
        {"player_id": ""},
        {"fields": ["fact"] * 11},
    ],
)
def test_a_malformed_mark_is_refused(client, change):
    assert client.put(FLAG, json={**MARK, **change}).status_code == 422


def test_an_unknown_question_can_not_be_marked(client):
    response = client.put("/v2/game/questions/65f0000000000000000000aa/flag", json=MARK)
    assert (response.status_code, response.json()["code"]) == (404, "question_not_found")


def test_marking_is_rate_limited_and_reading_the_marks_needs_the_key(client):
    codes = [client.put(FLAG, json=MARK).status_code for _ in range(31)]
    assert codes == [200] * 30 + [429]
    app.state.api_key = "secret"
    assert client.get("/examination/flags").status_code == 401
    assert client.post("/examination/flags/65f0000000000000000000aa/resolve").status_code == 401
    assert client.get("/examination/flags", headers={"X-API-Key": "secret"}).status_code == 200
