"""Learned questions: a player's correct scored answer marks the question learned, a
"new only" round (and its batches and counts) leaves the learned ones out, and only the
player's reset brings them back. Four served copies of the composed four-answer question
(answer 1 is correct), as in `test_game_v2`."""

import pytest
from bson import ObjectId
from fakes import FakeCollection, FakeRounds, FakeStore
from fastapi.testclient import TestClient
from test_game_v2 import _bank, clones
from test_game_multi import QID as MULTI_QID
from test_game_multi import multi_card
from test_contract import MULTI

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_game_question_collection,
    get_async_learned_collection,
    get_async_learned_resets_collection,
    get_async_rounds_collection,
)
from claude_exam.api.main import app

PLAYER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
OTHER = "ffffffffffffffffffffffffffffffff"
RIGHT, WRONG = 1, 2


@pytest.fixture
def learned():
    return FakeStore()


@pytest.fixture
def game(learned):
    """The question ids and a client over four questions, with one learned store."""
    _, db = _bank()
    cards = clones(db, 4)
    exam = [{"_id": ObjectId(c["question_id"])} for c in cards]
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection(exam)
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_learned_collection] = lambda: learned
    resets = FakeStore()
    app.dependency_overrides[get_async_learned_resets_collection] = lambda: resets
    return [c["question_id"] for c in cards], TestClient(app)


def start(client, **body):
    response = client.post("/v2/game/rounds", json={"count": 50, **body})
    assert response.status_code == 201, response.json()
    return response.json()


def answer(client, round_id, qid, index):
    url = f"/v2/game/rounds/{round_id}/answers"
    response = client.post(url, json={"question_id": qid, "answer_index": index})
    assert response.status_code == 200, response.json()
    return response.json()


def learned_counts(client, player=PLAYER):
    return client.get(f"/v2/game/players/{player}/learned").json()


def test_a_correct_answer_is_learned_and_a_wrong_one_is_not(game, learned):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    answer(client, round_id, ids[1], WRONG)
    assert learned_counts(client) == {"total": 1, "architect": 1, "developer": 0}
    assert [d["question_id"] for d in learned.docs] == [ids[0]]
    # A retried answer marks nothing twice.
    answer(client, round_id, ids[0], RIGHT)
    assert len(learned.docs) == 1
    assert learned_counts(client, OTHER)["total"] == 0


def test_without_a_player_nothing_is_learned_or_left_out(game, learned):
    ids, client = game
    round_id = start(client)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    assert learned.docs == []
    assert start(client, new_only=True)["total"] == 4


def test_a_new_only_round_and_its_counts_leave_learned_questions_out(game):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    answer(client, round_id, ids[1], RIGHT)

    fresh = start(client, player_id=PLAYER, new_only=True)
    assert fresh["total"] == 2
    assert sorted(i["id"] for i in fresh["items"]) == sorted(ids[2:])
    # An ordinary round of the same player still serves everything.
    assert start(client, player_id=PLAYER)["total"] == 4

    scope = {"player_id": PLAYER, "new_only": True}
    objectives = client.get("/v2/game/objectives", params=scope).json()["items"]
    assert {o["key"]: o["count"] for o in objectives}["claude-code-planning"] == 2
    chapters = client.get("/v2/game/story", params=scope).json()["chapters"]
    assert sum(c["count"] for c in chapters) == 2
    assert sum(c["count"] for c in client.get("/v2/game/story").json()["chapters"]) == 4


def test_a_new_only_round_with_nothing_left_is_no_questions(game):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    for qid in ids:
        answer(client, round_id, qid, RIGHT)
    response = client.post(
        "/v2/game/rounds", json={"count": 5, "player_id": PLAYER, "new_only": True}
    )
    assert (response.status_code, response.json()["code"]) == (404, "no_questions")


def test_batches_skip_what_was_learned_meanwhile(game):
    ids, client = game
    first = start(client, count=1, player_id=PLAYER, new_only=True)
    assert first["total"] == 4
    # Learned in another round while this one is played.
    other = start(client, player_id=PLAYER)["round_id"]
    rest = [i for i in ids if i != first["items"][0]["id"]]
    answer(client, other, rest[0], RIGHT)
    batch = client.post(
        f"/v2/game/rounds/{first['round_id']}/batches", json={"batch_index": 1, "count": 10}
    ).json()
    assert sorted(i["id"] for i in batch["items"]) == sorted(rest[1:])
    assert batch["remaining"] == 0


def test_reset_brings_learned_questions_back(game):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    for qid in ids:
        answer(client, round_id, qid, RIGHT)
    url = f"/v2/game/players/{PLAYER}/learned/reset"
    # Another exam's reset leaves these alone.
    assert client.post(url, json={"kind": "developer"}).json()["total"] == 4
    assert client.post(url, json={}).json() == {"total": 0, "architect": 0, "developer": 0}
    assert start(client, player_id=PLAYER, new_only=True)["total"] == 4


def test_freeflow_answers_are_learned_too(game):
    ids, client = game
    round_id = start(client, empty=True, player_id=PLAYER)["round_id"]
    added = client.post(f"/v2/game/rounds/{round_id}/questions", json={"question_id": ids[2]})
    assert added.status_code == 200
    answer(client, round_id, ids[2], RIGHT)
    assert learned_counts(client)["total"] == 1


def test_search_lists_the_learned_hits(game):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    found = client.post(
        "/v2/search/game-questions", json={"q": "which mode", "player_id": PLAYER}
    ).json()
    assert found["learned_ids"] == [ids[0]]
    anonymous = client.post("/v2/search/game-questions", json={"q": "which mode"}).json()
    assert anonymous["learned_ids"] == []


def cards():
    """The game documents the client reads (the same dicts on every call)."""
    return app.dependency_overrides[get_async_game_question_collection]().docs


def test_a_mark_counts_only_for_the_text_it_was_learned_on(game, learned):
    ids, client = game
    for doc in cards():
        doc["text_hash"] = "old"
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    assert learned.docs[0]["text_hash"] == "old"
    assert learned_counts(client)["total"] == 1

    # The question is corrected: it is new again for the counts, rounds and search.
    next(d for d in cards() if d["question_id"] == ids[0])["text_hash"] = "new"
    assert learned_counts(client)["total"] == 0
    assert start(client, player_id=PLAYER, new_only=True)["total"] == 4
    found = client.post("/v2/search/game-questions", json={"q": "which mode", "player_id": PLAYER}).json()
    assert found["learned_ids"] == []
    # Answered right on the new text, it is learned again, still one record.
    fresh = start(client, player_id=PLAYER)["round_id"]
    answer(client, fresh, ids[0], RIGHT)
    assert [d["text_hash"] for d in learned.docs] == ["new"]
    assert learned_counts(client)["total"] == 1


def test_a_mark_made_before_text_hashes_still_counts(game, learned):
    ids, client = game
    learned.docs.append({"player_id": PLAYER, "question_id": ids[1], "kind": "architect"})
    assert learned_counts(client)["total"] == 1
    assert start(client, player_id=PLAYER, new_only=True)["total"] == 3


def test_a_question_no_longer_served_is_not_counted_until_it_is_back(game, learned):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    held = next(d for d in cards() if d["question_id"] == ids[0])
    held["held"] = True
    assert learned_counts(client)["total"] == 0
    assert len(learned.docs) == 1
    held["held"] = False
    assert learned_counts(client)["total"] == 1


def test_a_bad_player_id_is_refused(game):
    _, client = game
    assert client.post("/v2/game/rounds", json={"player_id": "x"}).status_code == 422
    assert client.get("/v2/game/players/short/learned").status_code == 422
    assert client.get("/v2/game/problems", params={"player_id": "a b"}).status_code == 422


def test_a_multi_select_question_is_learned_once_scored_right(learned):
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(
        [multi_card()]
    )
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_learned_collection] = lambda: learned
    client = TestClient(app)
    body = {"count": 1, "assessment_type": "multi-select", "player_id": PLAYER}
    round_id = client.post("/v2/game/rounds", json=body).json()["round_id"]
    answer(client, round_id, MULTI_QID, 0)
    assert learned.docs == []  # found, not scored yet
    answer(client, round_id, MULTI_QID, 2)
    assert [d["question_id"] for d in learned.docs] == [MULTI_QID]


def test_a_failed_mark_never_fails_the_answer_and_a_read_back_marks_it(game, learned):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    original = learned.find_one_and_update

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    learned.find_one_and_update = broken
    answer(client, round_id, ids[0], RIGHT)
    assert learned.docs == []
    learned.find_one_and_update = original
    # The client's other answer is refused, and it reads the recorded one back.
    url = f"/v2/game/rounds/{round_id}/answers"
    assert client.post(url, json={"question_id": ids[0], "answer_index": WRONG}).status_code == 409
    assert client.get(f"{url}/{ids[0]}").status_code == 200
    assert [d["question_id"] for d in learned.docs] == [ids[0]]


def test_a_repeat_of_an_answer_given_before_a_reset_marks_nothing(game, learned):
    ids, client = game
    round_id = start(client, player_id=PLAYER)["round_id"]
    answer(client, round_id, ids[0], RIGHT)
    reset = f"/v2/game/players/{PLAYER}/learned/reset"
    assert client.post(reset, json={}).json()["total"] == 0
    # A late retry, and a read-back, repeat what the round recorded before the reset.
    answer(client, round_id, ids[0], RIGHT)
    assert client.get(f"/v2/game/rounds/{round_id}/answers/{ids[0]}").status_code == 200
    assert learned.docs == []
    # A new answer in the same round is learned: it was given after the reset.
    answer(client, round_id, ids[1], RIGHT)
    assert [d["question_id"] for d in learned.docs] == [ids[1]]
    # Another exam's reset leaves this exam's repeats alone.
    client.post(reset, json={"kind": "developer"})
    learned.docs.clear()
    later = start(client, player_id=PLAYER)["round_id"]
    answer(client, later, ids[2], RIGHT)
    learned.docs.clear()
    answer(client, later, ids[2], RIGHT)
    assert [d["question_id"] for d in learned.docs] == [ids[2]]


def test_the_story_total_counts_every_playable_question(game):
    ids, client = game
    params = {"player_id": PLAYER, "new_only": "true"}
    assert client.get("/v2/game/story").json()["total"] == 4
    round_id = start(client, player_id=PLAYER)["round_id"]
    for qid in ids:
        answer(client, round_id, qid, RIGHT)
    assert client.get("/v2/game/story", params=params).json()["total"] == 0


# ---------- device saves: a reinstalled game finds its boards again ----------


def save(client, round_id, progress):
    return client.put(f"/v2/game/rounds/{round_id}/device", json={"progress": progress})


def saved(client, player=PLAYER, **params):
    response = client.get(f"/v2/game/players/{player}/rounds", params=params)
    assert response.status_code == 200, response.json()
    return response.json()["items"]


def test_a_device_save_is_listed_under_its_player_newest_first(game):
    _, client = game
    first = start(client, player_id=PLAYER)["round_id"]
    second = start(client, player_id=PLAYER)["round_id"]
    other = start(client, player_id=OTHER)["round_id"]
    anonymous = start(client)["round_id"]
    unsaved = start(client, player_id=PLAYER)["round_id"]

    response = save(client, first, '{"roundId":"a"}')
    assert response.status_code == 200
    assert response.json()["round_id"] == first
    assert response.json()["saved_at"].endswith("Z")
    save(client, second, '{"roundId":"b"}')
    save(client, other, '{"roundId":"c"}')
    save(client, anonymous, '{"roundId":"d"}')
    # A later save replaces the round's last one and puts it first.
    save(client, first, '{"roundId":"a2"}')

    items = saved(client)
    assert [(i["round_id"], i["progress"]) for i in items] == [(first, '{"roundId":"a2"}'), (second, '{"roundId":"b"}')]
    assert unsaved not in {i["round_id"] for i in items}
    assert [i["round_id"] for i in saved(client, OTHER)] == [other]
    assert len(saved(client, limit=1)) == 1
    assert saved(client, "0" * 32) == []

    # A game finished or deleted on the device is no longer listed; the round stays.
    assert client.delete(f"/v2/game/rounds/{second}/device").status_code == 204
    assert [i["round_id"] for i in saved(client)] == [first]
    assert client.delete(f"/v2/game/rounds/{second}/device").status_code == 204
    assert client.get(f"/v2/game/rounds/{second}").status_code == 200


def test_a_device_save_is_refused_for_an_unknown_round_or_too_big(game):
    _, client = game
    missing = save(client, str(ObjectId()), "{}")
    assert (missing.status_code, missing.json()["code"]) == (404, "round_not_found")
    gone = client.delete(f"/v2/game/rounds/{ObjectId()}/device")
    assert (gone.status_code, gone.json()["code"]) == (404, "round_not_found")
    round_id = start(client, player_id=PLAYER)["round_id"]
    assert save(client, round_id, "").status_code == 422
    assert save(client, round_id, "x" * 65537).status_code == 422
    assert client.get(f"/v2/game/players/{PLAYER}/rounds", params={"limit": 0}).status_code == 422
    assert client.get("/v2/game/players/short/rounds").status_code == 422
