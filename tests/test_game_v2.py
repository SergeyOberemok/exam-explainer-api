"""`/v2/game` and `/v2/search/game-questions` over composed questions (`compose.py`):
rounds, batches, answers with their outcome, the 50/50, adding a searched question, and
the browse, objective and story counts. The documents are composed by a real "full" job
over the job fakes, then served from the in-memory collections of `fakes.py`."""

import asyncio
import copy
import json

import pytest
from bson import ObjectId
from fakes import FakeCollection, FakeRounds, run_job
from fastapi.testclient import TestClient
from test_jobs import (
    MODEL,
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    in_chapter,
    objectives_reply,
    reply,
)

from claude_exam.api.dependencies import (
    get_async_capability_map_collection,
    get_async_collection,
    get_async_game_question_collection,
    get_async_problem_colours_collection,
    get_async_problems_collection,
    get_async_question_findings_collection,
    get_async_rounds_collection,
)
from claude_exam.api.main import app
from claude_exam.api import pattern_catalog as pc
from claude_exam.api.pipeline import batch

FOUR = ["acceptEdits mode", "plan mode", "auto mode", "bypass mode"]


def _bank():
    """Three composed questions (the first with four answers) and one held one."""
    four = in_chapter(section=TAGGABLE)
    four["prompt"]["answers"] = list(FOUR)
    four["prompt"]["feedbacks"] = ["no", "yes", "no", "no"]
    questions = [four, *(in_chapter(section=TAGGABLE) for _ in range(3))]
    tagged = objectives_reply()
    tagged["distractors"] = [
        {"misconception": "Auto-accepting edits keeps files unchanged.", "confused_with": None},
        None,
        {"misconception": "Auto mode asks before each edit.", "confused_with": None},
        {"misconception": "Bypassing permissions is safe here.", "confused_with": None},
    ]
    mongo = FakeMongo(questions)
    ica = ScriptedIca(objectives=[reply(tagged)])
    asyncio.run(run_job(mongo.get_default_database(), ica, [q["_id"] for q in questions], model=MODEL))
    db = mongo.get_default_database()
    # The last one is held afterwards by hand (`POST /evaluate/questions/{id}/hold`
    # mirrors the hold on its game document): composed, but not served.
    db["examination"].docs[3]["pipeline_mode"] = "manual"
    db["game_question"].docs[3]["held"] = True
    return questions, db


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


@pytest.fixture
def bank():
    questions, db = _bank()
    assert [d["question_id"] for d in db["game_question"].docs] == [str(q["_id"]) for q in questions]
    cards = FakeCollection(db["game_question"].docs)
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection(db["examination"].docs)
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    return questions, TestClient(app)


def test_a_round_serves_cards_without_their_key(bank):
    questions, client = bank
    resp = client.post("/v2/game/rounds", json={"count": 10})
    assert resp.status_code == 201
    body = resp.json()
    assert body["total"] == 3 and body["fifty_fifty_charges"] == 3
    ids = [i["id"] for i in body["items"]]
    assert sorted(ids) == sorted(str(q["_id"]) for q in questions[:3])  # not the held one
    text = json.dumps(body)
    assert "Plan mode blocks edits." not in text  # the explanation
    assert not {"correct", "outcomes", "key", "simplified"} & (set(body) | set(body["items"][0]))
    card = body["items"][0]
    assert card["ask"]["text"] == "Which mode?"
    assert [t["index"] for t in card["tools"]] == list(range(len(card["tools"])))
    assert card["map"]["nodes"] and card["cast"]


def test_answering_returns_the_outcome_of_that_answer_once(bank):
    questions, client = bank
    round_id = client.post("/v2/game/rounds", json={"count": 3}).json()["round_id"]
    qid = str(questions[0]["_id"])
    url = f"/v2/game/rounds/{round_id}/answers"

    wrong = client.post(url, json={"question_id": qid, "answer_index": 2})
    assert wrong.status_code == 200
    result = wrong.json()
    assert (result["is_correct"], result["correct_index"]) == (False, 1)
    assert result["outcome"]["index"] == 2 and result["outcome"]["impact"] == "failure"
    assert result["outcome"]["consequence"] == "The edits land unreviewed."
    assert result["outcome"]["misconception"] == "Auto mode asks before each edit."
    assert [o["index"] for o in result["outcomes"]] == list(range(len(result["outcomes"])))
    assert result["outcomes"][2] == result["outcome"]
    assert result["story_line"] == "Edits land unreviewed."
    assert result["review"]["explanation"] == "Plan mode blocks edits."
    assert result["rule"] and result["resolution_flow"]["nodes"]

    assert client.post(url, json={"question_id": qid, "answer_index": 2}).json() == result
    other = client.post(url, json={"question_id": qid, "answer_index": 1})
    assert (other.status_code, other.json()["code"]) == (409, "already_answered")
    assert client.get(f"{url}/{qid}").json() == result


def test_batches_go_on_without_repeats_until_the_pool_is_used_up(bank):
    _, client = bank
    start = client.post("/v2/game/rounds", json={"count": 2}).json()
    url = f"/v2/game/rounds/{start['round_id']}/batches"
    first = client.post(url, json={"batch_index": 1, "count": 5}).json()
    assert first["remaining"] == 0 and len(first["items"]) == 1
    assert first["items"][0]["id"] not in {i["id"] for i in start["items"]}
    assert client.post(url, json={"batch_index": 1}).json() == first  # a retry
    assert client.post(url, json={"batch_index": 2}).json()["items"] == []
    late = client.post(url, json={"batch_index": 4})
    assert late.json()["code"] == "batch_out_of_order"


def test_fifty_fifty_removes_two_wrong_tools(bank):
    questions, client = bank
    round_id = client.post("/v2/game/rounds", json={"count": 3}).json()["round_id"]
    url = f"/v2/game/rounds/{round_id}/fifty-fifty"
    four = client.post(url, json={"question_id": str(questions[0]["_id"])}).json()
    assert len(four["eliminated_indices"]) == 2 and 1 not in four["eliminated_indices"]
    assert four["fifty_fifty_remaining"] == 2
    two = client.post(url, json={"question_id": str(questions[1]["_id"])})
    assert (two.status_code, two.json()["code"]) == (409, "too_few_answers")


def test_adding_a_question_needs_one_the_game_serves(bank):
    questions, client = bank
    round_id = client.post("/v2/game/rounds", json={"count": 1}).json()["round_id"]
    url = f"/v2/game/rounds/{round_id}/questions"
    added = [client.post(url, json={"question_id": str(q["_id"])}) for q in questions[:3]]
    assert all(r.status_code == 200 for r in added)
    assert added[1].json()["item"]["id"] == str(questions[1]["_id"])
    held = client.post(url, json={"question_id": str(questions[3]["_id"])})
    assert (held.status_code, held.json()["code"]) == (422, "question_not_playable")
    unknown = client.post(url, json={"question_id": "0" * 24})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "question_not_found")


def test_browse_counts_and_search_serve_only_what_the_game_serves(bank):
    questions, client = bank
    listed = client.get("/v2/game/questions", params={"count": 50}).json()
    assert listed["total"] == 3 and len(listed["items"]) == 3
    one = client.get(f"/v2/game/questions/{questions[0]['_id']}").json()
    assert one["id"] == str(questions[0]["_id"])
    assert client.get(f"/v2/game/questions/{questions[3]['_id']}").json()["code"] == "question_not_found"
    assert client.get("/v2/game/sections").json() == {"items": [TAGGABLE]}
    objectives = {o["key"]: o["count"] for o in client.get("/v2/game/objectives").json()["items"]}
    assert objectives["claude-code-planning"] == 3
    chapters = {c["key"]: c for c in client.get("/v2/game/story").json()["chapters"]}
    assert chapters["pipeline"]["count"] == 3
    found = client.post("/v2/search/game-questions", json={"q": "which mode"}).json()
    assert {i["id"] for i in found["items"]} == {str(q["_id"]) for q in questions[:3]}
    assert "outcomes" not in json.dumps(found)


# --- the round rules (`game.service.RoundRules`): errors, retries and limits ------------

NO_ID = "0" * 24


def clones(db, count):
    """`count` served copies of the composed four-answer question, each its own question."""
    docs = []
    for _ in range(count):
        doc = copy.deepcopy(db["game_question"].docs[0])
        question_id = str(ObjectId())
        doc.update(_id=ObjectId(), question_id=question_id)
        doc["public"]["id"] = question_id
        docs.append(doc)
    return docs


@pytest.fixture
def many():
    """A client over five four-answer questions (enough for every 50/50 charge): their
    ids, the client and the round store."""
    _, db = _bank()
    cards = clones(db, 5)
    exam = [{"_id": ObjectId(c["question_id"])} for c in cards]
    rounds = FakeRounds()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection(exam)
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    return [c["question_id"] for c in cards], TestClient(app), rounds


def test_answer_errors_carry_a_code(many):
    ids, client, _ = many
    round_id = client.post("/v2/game/rounds", json={"count": 4}).json()["round_id"]
    url = f"/v2/game/rounds/{round_id}/answers"
    out_of_range = client.post(url, json={"question_id": ids[0], "answer_index": 4})
    assert (out_of_range.status_code, out_of_range.json()["code"]) == (422, "answer_out_of_range")
    assert client.post(url, json={"question_id": ids[0], "answer_index": -1}).status_code == 422
    other = client.post(url, json={"question_id": NO_ID, "answer_index": 0})
    assert other.json() == {"detail": "question is not in this round", "code": "question_not_in_round"}
    # Not an ObjectId hex string, so it can't reach a Mongo field path.
    assert client.post(url, json={"question_id": "$where.x", "answer_index": 0}).status_code == 422
    unknown = client.post(f"/v2/game/rounds/{NO_ID}/answers", json={"question_id": ids[0], "answer_index": 0})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "round_not_found")
    bad_round = client.post("/v2/game/rounds/nope/answers", json={"question_id": ids[0], "answer_index": 0})
    assert bad_round.status_code == 404


def test_recorded_answer_errors(many):
    ids, client, _ = many
    round_id = client.post("/v2/game/rounds", json={"count": 4}).json()["round_id"]
    base = f"/v2/game/rounds/{round_id}/answers"
    unanswered = client.get(f"{base}/{ids[0]}")
    assert (unanswered.status_code, unanswered.json()["code"]) == (404, "question_not_answered")
    assert client.get(f"{base}/{NO_ID}").json()["code"] == "question_not_in_round"
    assert client.get(f"/v2/game/rounds/{NO_ID}/answers/{ids[0]}").json()["code"] == "round_not_found"


def test_fifty_fifty_repeats_blocks_its_answers_and_runs_out(many):
    ids, client, _ = many
    round_id = client.post("/v2/game/rounds", json={"count": 5}).json()["round_id"]
    base = f"/v2/game/rounds/{round_id}"
    first = client.post(f"{base}/fifty-fifty", json={"question_id": ids[0]}).json()
    # Asking again repeats the result without using a charge.
    assert client.post(f"{base}/fifty-fifty", json={"question_id": ids[0]}).json() == first
    removed = first["eliminated_indices"][0]
    blocked = client.post(f"{base}/answers", json={"question_id": ids[0], "answer_index": removed})
    assert (blocked.status_code, blocked.json()["code"]) == (422, "answer_eliminated")
    assert client.post(f"{base}/answers", json={"question_id": ids[0], "answer_index": 1}).status_code == 200

    client.post(f"{base}/answers", json={"question_id": ids[1], "answer_index": 1})
    answered = client.post(f"{base}/fifty-fifty", json={"question_id": ids[1]})
    assert (answered.status_code, answered.json()["code"]) == (409, "already_answered")
    second = client.post(f"{base}/fifty-fifty", json={"question_id": ids[2]}).json()
    assert second["fifty_fifty_remaining"] == 1
    last = client.post(f"{base}/fifty-fifty", json={"question_id": ids[3]}).json()
    assert last["fifty_fifty_remaining"] == 0
    empty = client.post(f"{base}/fifty-fifty", json={"question_id": ids[4]})
    assert (empty.status_code, empty.json()["code"]) == (409, "no_fifty_fifty_charges")


def _play(client, count=5):
    """A new round: its base url and its question ids, in order."""
    body = client.post("/v2/game/rounds", json={"count": count}).json()
    return f"/v2/game/rounds/{body['round_id']}", [i["id"] for i in body["items"]]


def _answer(client, base, question_id, answer_index=1):
    """(charges, streak) after an answer; 1 is the correct one."""
    body = client.post(
        f"{base}/answers", json={"question_id": question_id, "answer_index": answer_index}
    ).json()
    return body["fifty_fifty_remaining"], body["correct_streak"]


def test_three_correct_in_a_row_give_a_charge_back(many):
    _, client, _ = many
    base, ids = _play(client)
    for question_id in ids[3:]:
        client.post(f"{base}/fifty-fifty", json={"question_id": question_id})
    assert _answer(client, base, ids[0]) == (1, 1)
    assert _answer(client, base, ids[1]) == (1, 2)
    assert _answer(client, base, ids[2]) == (2, 0)
    # A retry and a read repeat the result without counting again.
    assert _answer(client, base, ids[2]) == (2, 0)
    assert _answer(client, base, ids[3]) == (2, 1)
    assert _answer(client, base, ids[3]) == (2, 1)
    recorded = client.get(f"{base}/answers/{ids[0]}").json()
    assert (recorded["fifty_fifty_remaining"], recorded["correct_streak"]) == (2, 1)


def test_a_wrong_answer_restarts_the_streak(many):
    _, client, _ = many
    base, ids = _play(client)
    client.post(f"{base}/fifty-fifty", json={"question_id": ids[4]})
    _answer(client, base, ids[0])
    _answer(client, base, ids[1])
    assert _answer(client, base, ids[2], 0) == (2, 0)
    assert _answer(client, base, ids[3]) == (2, 1)


def test_a_full_round_gains_nothing_and_saves_nothing_up(many):
    _, client, _ = many
    base, ids = _play(client)
    _answer(client, base, ids[0])
    _answer(client, base, ids[1])
    assert _answer(client, base, ids[2]) == (3, 0)
    spent = client.post(f"{base}/fifty-fifty", json={"question_id": ids[3]}).json()
    assert spent["fifty_fifty_remaining"] == 2
    assert _answer(client, base, ids[3]) == (2, 1)


def test_a_round_read_back_has_its_state_and_only_the_answered_keys(many):
    ids, client, _ = many
    base, in_round = _play(client, 3)
    fresh = client.get(base).json()
    assert [c["id"] for c in fresh["items"]] == in_round
    assert fresh["answers"] == [] and fresh["eliminated"] == []
    assert "Plan mode blocks edits." not in json.dumps(fresh)  # the explanation
    assert (fresh["fifty_fifty_remaining"], fresh["correct_streak"]) == (3, 0)
    assert (fresh["batch_count"], fresh["remaining"]) == (1, 2)

    removed = client.post(f"{base}/fifty-fifty", json={"question_id": in_round[1]}).json()
    answered = client.post(f"{base}/answers", json={"question_id": in_round[0], "answer_index": 1})
    batch = client.post(f"{base}/batches", json={"batch_index": 1, "count": 1}).json()
    added = next(i for i in ids if i not in {*in_round, batch["items"][0]["id"]})
    client.post(f"{base}/questions", json={"question_id": added})

    state = client.get(base).json()
    assert [c["id"] for c in state["items"]] == [*in_round, batch["items"][0]["id"], added]
    assert state["answers"] == [answered.json() | {"fifty_fifty_remaining": 2, "correct_streak": 1}]
    assert state["eliminated"] == [
        {"question_id": in_round[1], "eliminated_indices": removed["eliminated_indices"]}
    ]
    assert (state["batch_count"], state["remaining"]) == (2, 0)
    # One explanation: the answered question's. No open question's key comes along.
    assert json.dumps(state).count("Plan mode blocks edits.") == 1
    assert all("key" not in c and "correct" not in c for c in state["items"])


def test_reading_back_an_unknown_round_is_404(many):
    _, client, _ = many
    for round_id in (NO_ID, "nope"):
        gone = client.get(f"/v2/game/rounds/{round_id}")
        assert (gone.status_code, gone.json()["code"]) == (404, "round_not_found")


def test_reading_back_leaves_out_a_question_edited_or_gone(many):
    _, client, rounds = many
    base, in_round = _play(client, 3)
    client.post(f"{base}/answers", json={"question_id": in_round[0], "answer_index": 1})
    cards = app.dependency_overrides[get_async_game_question_collection]()
    stored = next(iter(rounds.docs.values()))
    # The round took the card's hash; a card composed from other texts has another.
    stored["questions"][in_round[0]]["text_hash"] = "before-the-edit"
    for doc in cards.docs:
        doc["text_hash"] = "now"
    stored["questions"][in_round[1]]["text_hash"] = "now"
    stored["questions"][in_round[2]].pop("text_hash")  # a round from before hashes
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards
    state = client.get(base).json()
    assert [c["id"] for c in state["items"]] == in_round[1:] and state["answers"] == []

    cards.docs[:] = [d for d in cards.docs if d["question_id"] != in_round[1]]
    assert [c["id"] for c in client.get(base).json()["items"]] == in_round[2:]


def test_adding_a_question_edited_since_it_entered_the_round_is_refused(many):
    _, client, rounds = many
    base, in_round = _play(client, 2)
    cards = app.dependency_overrides[get_async_game_question_collection]()
    stored = next(iter(rounds.docs.values()))
    for doc in cards.docs:
        doc["text_hash"] = "now"
    stored["questions"][in_round[0]]["text_hash"] = "before-the-edit"
    stored["questions"][in_round[1]]["text_hash"] = "now"
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards
    before = copy.deepcopy(stored)

    refused = client.post(f"{base}/questions", json={"question_id": in_round[0]})
    assert (refused.status_code, refused.json()["code"]) == (409, "question_changed")
    assert "item" not in refused.json() and next(iter(rounds.docs.values())) == before

    unchanged = client.post(f"{base}/questions", json={"question_id": in_round[1]})
    assert unchanged.status_code == 200 and unchanged.json()["item"]["id"] == in_round[1]


def test_a_replayed_batch_leaves_out_a_question_edited_since(many):
    _, client, rounds = many
    base, _ = _play(client, 2)
    cards = app.dependency_overrides[get_async_game_question_collection]()
    for doc in cards.docs:
        doc["text_hash"] = "now"
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards
    stored = next(iter(rounds.docs.values()))
    for entry in stored["questions"].values():
        entry["text_hash"] = "now"
    batch = client.post(f"{base}/batches", json={"batch_index": 1, "count": 2}).json()
    first, second = (c["id"] for c in batch["items"])
    stored["questions"][first]["text_hash"] = "before-the-edit"
    again = client.post(f"{base}/batches", json={"batch_index": 1, "count": 2}).json()
    assert [c["id"] for c in again["items"]] == [second]


def test_a_question_held_since_it_entered_the_round_is_not_played_on(many):
    _, client, _ = many
    base, in_round = _play(client, 3)
    answered, held, other = in_round
    first = _answer(client, base, answered)
    cards = app.dependency_overrides[get_async_game_question_collection]()
    for doc in cards.docs:
        doc["held"] = doc["question_id"] in (answered, held)
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards

    state = client.get(base).json()
    assert [c["id"] for c in state["items"]] == [other] and state["answers"] == []
    for url, body in (
        ("answers", {"question_id": held, "answer_index": 1}),
        ("fifty-fifty", {"question_id": held}),
    ):
        refused = client.post(f"{base}/{url}", json=body)
        assert (refused.status_code, refused.json()["code"]) == (422, "question_not_playable")
    # What was recorded before the hold stays: a retry and a read repeat it.
    assert _answer(client, base, answered) == first
    assert client.get(f"{base}/answers/{answered}").status_code == 200


def test_a_replayed_batch_leaves_out_a_held_question(many):
    _, client, _ = many
    base, _ = _play(client, 2)
    batch = client.post(f"{base}/batches", json={"batch_index": 1, "count": 2}).json()
    first, second = (c["id"] for c in batch["items"])
    cards = app.dependency_overrides[get_async_game_question_collection]()
    for doc in cards.docs:
        doc["held"] = doc["question_id"] == first
    app.dependency_overrides[get_async_game_question_collection] = lambda: cards
    again = client.post(f"{base}/batches", json={"batch_index": 1, "count": 2}).json()
    assert [c["id"] for c in again["items"]] == [second]


def test_playing_and_reading_back_restart_the_expiry(many, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from claude_exam.api.game import repository

    ids, client, rounds = many
    clock = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    monkeypatch.setattr(repository, "utc_now", lambda: clock[0])
    base, in_round = _play(client, 2)
    stored = next(iter(rounds.docs.values()))
    assert stored["touched_at"] == stored["created_at"] == clock[0]

    def step(request):
        clock[0] += timedelta(days=1)
        assert request().status_code == 200
        assert next(iter(rounds.docs.values()))["touched_at"] == clock[0]

    step(lambda: client.post(f"{base}/fifty-fifty", json={"question_id": in_round[0]}))
    step(lambda: client.post(f"{base}/answers", json={"question_id": in_round[1], "answer_index": 1}))
    step(lambda: client.post(f"{base}/batches", json={"batch_index": 1, "count": 1}))
    last = next(i for i in ids if i not in next(iter(rounds.docs.values()))["question_ids"])
    step(lambda: client.post(f"{base}/questions", json={"question_id": last}))
    step(lambda: client.get(base))
    assert next(iter(rounds.docs.values()))["created_at"] == datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("code", [None, "IndexNotFound", "NamespaceNotFound"])
def test_the_creation_time_expiry_is_retired(code):
    from pymongo.errors import OperationFailure

    from claude_exam.api.indexes import retire_round_creation_ttl

    class Rounds:
        dropped = []

        async def update_many(self, query, update):
            assert query == {"touched_at": {"$exists": False}} and "touched_at" in update["$set"]

        async def drop_index(self, name):
            self.dropped.append(name)
            if code:
                raise OperationFailure("gone", details={"codeName": code})

    rounds = Rounds()
    asyncio.run(retire_round_creation_ttl({"game_rounds": rounds}))
    assert rounds.dropped[-1] == "created_at_1"


def test_batch_errors(many):
    _, client, _ = many
    round_id = client.post("/v2/game/rounds", json={"count": 1}).json()["round_id"]
    assert client.post(f"/v2/game/rounds/{round_id}/batches", json={"batch_index": 0}).status_code == 422
    missing = client.post(f"/v2/game/rounds/{NO_ID}/batches", json={"batch_index": 1})
    assert (missing.status_code, missing.json()["code"]) == (404, "round_not_found")


def test_round_is_capped(many, monkeypatch):
    from claude_exam.api.game import card_service, repository

    monkeypatch.setattr(repository, "MAX_ROUND_QUESTIONS", 2)
    monkeypatch.setattr(card_service, "MAX_ROUND_QUESTIONS", 2)
    ids, client, rounds = many
    body = client.post("/v2/game/rounds", json={"count": 1}).json()
    base = f"/v2/game/rounds/{body['round_id']}"
    more = client.post(f"{base}/batches", json={"batch_index": 1, "count": 10}).json()
    assert len(more["items"]) == 1  # Trimmed to the room left.
    in_round = next(iter(rounds.docs.values()))["question_ids"]
    left = next(i for i in ids if i not in in_round)
    full = client.post(f"{base}/questions", json={"question_id": left})
    assert (full.status_code, full.json()["code"]) == (409, "round_full")
    assert client.post(f"{base}/batches", json={"batch_index": 2}).json()["code"] == "round_full"
    # A question already in the round is still returned.
    assert client.post(f"{base}/questions", json={"question_id": in_round[0]}).status_code == 200


def _empty_round(client, **body):
    resp = client.post("/v2/game/rounds", json={"empty": True, **body})
    assert resp.status_code == 201
    assert resp.json()["items"] == [] and resp.json()["total"] == 0
    return f"/v2/game/rounds/{resp.json()['round_id']}"


def test_an_empty_round_draws_no_questions_of_its_own(many):
    ids, client, _ = many
    base = _empty_round(client)
    assert client.post(f"{base}/questions", json={"question_id": ids[0]}).status_code == 200
    nothing = {"batch_index": 1, "items": [], "remaining": 0, "walk": []}
    for _ in range(2):  # Nothing is stored, so batch 1 stays the next one.
        assert client.post(f"{base}/batches", json={"batch_index": 1}).json() == nothing
    late = client.post(f"{base}/batches", json={"batch_index": 2})
    assert (late.status_code, late.json()["code"]) == (409, "batch_out_of_order")
    state = client.get(base).json()
    assert [c["id"] for c in state["items"]] == [ids[0]]
    assert (state["batch_count"], state["remaining"]) == (1, 0)  # Four more are served.


@pytest.mark.parametrize("filters", [{"section": "nope"}, {"problem": "no-such"}, {"tag": "no-such"}])
def test_an_empty_round_ignores_the_filters(many, filters):
    _, client, _ = many
    assert client.post("/v2/game/rounds", json=filters).status_code == 404
    _empty_round(client, **filters)


def test_an_empty_round_takes_no_question_with_more_answers_than_the_client_lays_out(many):
    ids, client, _ = many
    base = _empty_round(client, max_answers=3)
    resp = client.post(f"{base}/questions", json={"question_id": ids[0]})
    assert (resp.status_code, resp.json()["code"]) == (422, "question_not_playable")


def test_an_empty_round_is_capped_too(many, monkeypatch):
    from claude_exam.api.game import card_service, repository

    monkeypatch.setattr(repository, "MAX_ROUND_QUESTIONS", 2)
    monkeypatch.setattr(card_service, "MAX_ROUND_QUESTIONS", 2)
    ids, client, _ = many
    base = _empty_round(client)
    for question_id in ids[:2]:
        assert client.post(f"{base}/questions", json={"question_id": question_id}).status_code == 200
    full = client.post(f"{base}/questions", json={"question_id": ids[2]})
    assert (full.status_code, full.json()["code"]) == (409, "round_full")


def test_a_round_nothing_matches_is_404_and_not_stored(many):
    _, client, rounds = many
    r = client.post("/v2/game/rounds", json={"count": 10, "objective": "no-such-objective"})
    assert (r.status_code, r.json()["code"]) == (404, "no_questions")
    assert rounds.docs == {}


def test_validation_error_detail_is_a_string(many):
    _, client, _ = many
    r = client.post("/v2/game/rounds", json={"count": 0})
    body = r.json()
    assert r.status_code == 422 and body["code"] == "validation_error" and isinstance(body["detail"], str)
    assert "count" in body["detail"] and body["errors"][0]["loc"] == ["body", "count"]


def test_round_creation_is_rate_limited(many, monkeypatch):
    from claude_exam.api.security import round_rate_limit

    monkeypatch.setattr(round_rate_limit, "times", 2)
    _, client, _ = many
    codes = [client.post("/v2/game/rounds", json={"count": 1}).status_code for _ in range(3)]
    assert codes == [201, 201, 429]


def test_the_game_needs_no_api_key_and_v1_game_is_gone(many):
    _, client, _ = many
    app.state.api_key = "secret"
    assert client.get("/questions/").status_code == 401
    assert client.post("/v2/game/rounds", json={"count": 1}).status_code == 201
    app.state.api_key = None
    for path in ("/v1/game/sections", "/game/sections", "/v1/search/game-questions?q=ok"):
        assert client.get(path).status_code == 404


# ---------- the vault's findings: problems and tags ----------

LEAKS = ("summary", "synthesis", "see")


def _with_findings(bank_ids):
    """Problems and findings as `push_findings.py` stores them, with every field the game
    must not see filled in."""
    a, b, c, held = bank_ids
    problems = [
        {
            "key": "second-problem",
            "title": "Second problem",
            "order": 1,
            "summary": "FIX-SUMMARY",
            "question_ids": [c, held],
            "see": ["FIX-PAGE"],
            "synthesis": "FIX-SYNTHESIS",
        },
        {
            "key": "first-problem",
            "title": "First problem",
            "order": 0,
            "summary": "FIX-SUMMARY",
            "question_ids": [a, b],
            "see": ["FIX-PAGE"],
            "synthesis": "FIX-SYNTHESIS",
        },
    ]
    findings = [
        {
            "question_id": a,
            "title": "FIX-TITLE a",
            "tags": ["support", "domain-1", "pattern/near-twin"],
            # The classifier's per-question detail names wrong letters: never served.
            "patterns": [{"label": "near-twin", "options": ["FIX-OPTION"], "why": "FIX-WHY"}],
        },
        {"question_id": c, "title": "FIX-TITLE c", "tags": ["support"]},
        {"question_id": held, "title": "FIX-TITLE held", "tags": ["support"]},
    ]
    # A colour of its own for the first problem (not its order); none yet for the second.
    colours = [{"key": "first-problem", "colour": 7}]
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(problems)
    app.dependency_overrides[get_async_problem_colours_collection] = lambda: FakeCollection(colours)
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection(findings)


@pytest.fixture
def found(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_findings(ids)
    return ids, client


def _no_leak(body):
    text = json.dumps(body)
    assert "FIX-" not in text
    return body


def test_cards_carry_their_problems_and_tags_but_nothing_that_names_the_fix(found):
    ids, client = found
    items = _no_leak(client.post("/v2/game/rounds", json={"count": 10}).json())["items"]
    by_id = {c["id"]: c for c in items}
    assert by_id[ids[0]]["problems"] == [
        {"key": "first-problem", "title": "First problem", "order": 0, "colour": 7}
    ]
    assert by_id[ids[2]]["problems"][0]["colour"] == -1
    assert by_id[ids[0]]["tags"] == ["support", "domain-1"]
    assert by_id[ids[2]]["problems"][0]["key"] == "second-problem"
    assert by_id[ids[1]]["tags"] == []
    _no_leak(client.get(f"/v2/game/questions/{ids[0]}").json())
    _no_leak(client.get("/v2/game/questions").json())


def test_pattern_tags_come_on_the_cards_as_patterns_and_with_the_scored_answer(found):
    """A `pattern/*` tag names the question's shape: on the card as `patterns` (title,
    icon, generic summary; never the classifier's options or why), out of `tags`, and
    repeated in the scored answer result."""
    ids, client = found
    near_twin = {
        "key": "near-twin",
        "title": "Near twin",
        "icon": "pattern-near-twin",
        "summary": pc.BY_KEY["near-twin"].summary,
    }
    body = _no_leak(client.post("/v2/game/rounds", json={"count": 10}).json())
    by_id = {c["id"]: c for c in body["items"]}
    assert by_id[ids[0]]["patterns"] == [near_twin]
    assert by_id[ids[1]]["patterns"] == []
    for card in body["items"]:
        assert not any(t.startswith("pattern/") for t in card["tags"])
    assert client.get(f"/v2/game/questions/{ids[0]}").json()["patterns"] == [near_twin]
    tagged = client.post("/v2/game/rounds", json={"count": 10, "tag": "pattern/near-twin"}).json()
    assert [c["id"] for c in tagged["items"]] == [ids[0]]
    rid = body["round_id"]
    url = f"/v2/game/rounds/{rid}/answers"
    result = client.post(url, json={"question_id": ids[0], "answer_index": 0}).json()
    assert result["scored"] and result["patterns"] == ["pattern/near-twin"]
    other = client.post(url, json={"question_id": ids[1], "answer_index": 0}).json()
    assert other["patterns"] == []
    state = _no_leak(client.get(f"/v2/game/rounds/{rid}").json())
    assert {c["id"]: c["patterns"] for c in state["items"]}[ids[0]] == [near_twin]
    tags = {t["key"]: t for t in client.get("/v2/game/tags").json()["items"]}
    assert tags["pattern/near-twin"] == {
        "key": "pattern/near-twin",
        "count": 1,
        "title": "Near twin",
        "icon": "pattern-near-twin",
    }


def test_a_problem_round_serves_only_its_questions_in_every_batch(found):
    ids, client = found
    resp = client.post("/v2/game/rounds", json={"count": 1, "problem": "first-problem"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["total"] == 2 and len(body["items"]) == 1
    rid = body["round_id"]
    batch1 = client.post(f"/v2/game/rounds/{rid}/batches", json={"batch_index": 1, "count": 5}).json()
    served = {body["items"][0]["id"], *(c["id"] for c in batch1["items"])}
    assert served == {ids[0], ids[1]} and batch1["remaining"] == 0
    empty = client.post(f"/v2/game/rounds/{rid}/batches", json={"batch_index": 2, "count": 5}).json()
    assert empty["items"] == []


def test_a_tag_round_and_unknown_keys(found):
    ids, client = found
    body = client.post("/v2/game/rounds", json={"count": 10, "tag": "support"}).json()
    assert {c["id"] for c in body["items"]} == {ids[0], ids[2]}  # the held one is not served
    both = client.post("/v2/game/rounds", json={"count": 10, "tag": "support", "problem": "first-problem"})
    assert {c["id"] for c in both.json()["items"]} == {ids[0]}
    assert client.post("/v2/game/rounds", json={"count": 10, "problem": "nope"}).status_code == 404
    assert client.post("/v2/game/rounds", json={"count": 10, "tag": "nope"}).status_code == 404


def test_problem_and_tag_lists_count_served_questions(found):
    ids, client = found
    problems = _no_leak(client.get("/v2/game/problems").json())["items"]
    assert problems == [
        {"key": "first-problem", "title": "First problem", "order": 0, "colour": 7, "count": 2, "domain": ""},
        {
            "key": "second-problem",
            "title": "Second problem",
            "order": 1,
            "colour": -1,
            "count": 1,
            "domain": "",
        },
    ]
    tags = client.get("/v2/game/tags").json()["items"]
    assert tags == [
        {"key": "domain-1", "count": 1, "title": "", "icon": ""},
        {"key": "pattern/near-twin", "count": 1, "title": "Near twin", "icon": "pattern-near-twin"},
        {"key": "support", "count": 2, "title": "", "icon": ""},
    ]


def test_search_results_carry_problems(found):
    ids, client = found
    items = _no_leak(client.post("/v2/search/game-questions", json={"q": "mode"}).json())["items"]
    for card in items:
        if card["id"] == ids[0]:
            assert card["problems"][0]["key"] == "first-problem"


# ---------- the capability map ----------


def _with_map(ids):
    """The findings above, a third problem that shares a question with the first, and a map
    placing all three."""
    a = ids[0]
    _with_findings(ids)
    problems = [
        {
            "key": "second-problem",
            "title": "Second problem",
            "order": 1,
            "summary": "FIX-SUMMARY",
            "question_ids": [ids[2], ids[3]],
            "see": ["Principle B"],
            "synthesis": "FIX-SYNTHESIS",
        },
        {
            "key": "first-problem",
            "title": "First problem",
            "order": 0,
            "summary": "FIX-SUMMARY",
            "question_ids": [a, ids[1]],
            "see": ["Principle A", "Principle B"],
            "synthesis": "FIX-SYNTHESIS",
        },
        {
            "key": "third-problem",
            "title": "Third problem",
            "order": 2,
            "summary": "FIX-SUMMARY",
            "question_ids": [a],
            "see": [],
            "synthesis": "FIX-SYNTHESIS",
        },
    ]
    cmap = [
        {
            "key": "claude",
            "root": "Claude",
            "domains": [
                {
                    "key": "tools",
                    "title": "Tool use",
                    "summary": "The model asks.",
                    "order": 1,
                    "capabilities": [
                        {"title": "Errors", "problem_keys": ["second-problem", "gone-problem"]},
                        {"title": "Loop", "problem_keys": ["third-problem"]},
                    ],
                },
                {
                    "key": "api",
                    "title": "Messages API",
                    "summary": "One endpoint.",
                    "order": 0,
                    "capabilities": [{"title": "Requests", "problem_keys": ["first-problem"]}],
                },
            ],
            "relations": [{"source": "api", "target": "tools", "label": "tools ride on the request"}],
        }
    ]
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection(problems)
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(cmap)


def test_the_capability_map_carries_crate_colours_and_served_counts(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    body = client.get("/v2/game/capability-map").json()
    text = json.dumps(body)
    assert "FIX-" not in text and "question_ids" not in text and ids[0] not in text
    assert body["root"] == "Claude"
    assert [d["key"] for d in body["domains"]] == ["api", "tools"]
    api, tools = body["domains"]
    assert api == {
        "key": "api",
        "title": "Messages API",
        "summary": "One endpoint.",
        "order": 0,
        "problem_count": 1,
        "question_count": 2,
        "capabilities": [
            {
                "title": "Requests",
                "problems": [
                    {
                        "key": "first-problem",
                        "title": "First problem",
                        "order": 0,
                        "colour": 7,
                        "count": 2,
                        "principles": ["Principle A", "Principle B"],
                    },
                ],
            }
        ],
    }
    # A key no problem has any more is left out; the held question is not counted.
    assert [[p["key"] for p in c["problems"]] for c in tools["capabilities"]] == [
        ["second-problem"],
        ["third-problem"],
    ]
    assert tools["problem_count"] == 2 and tools["question_count"] == 2
    # The colours are the crates': the same slot as /v2/game/problems gives each key.
    listed = client.get("/v2/game/problems").json()["items"]
    crates = {p["key"]: p["colour"] for p in listed}
    on_map = {
        p["key"]: p["colour"] for d in body["domains"] for c in d["capabilities"] for p in c["problems"]
    }
    assert on_map == {k: crates[k] for k in on_map}
    # The list names each problem's domain, for a campaign round of it.
    placed = {p["key"]: d["key"] for d in body["domains"] for c in d["capabilities"] for p in c["problems"]}
    assert {p["key"]: p["domain"] for p in listed} == {k: placed.get(k, "") for k in crates}
    assert body["relations"] == [{"source": "api", "target": "tools", "label": "tools ride on the request"}]
    assert body["principles"] == [
        {"domain": "api", "principle": "Principle A", "count": 1},
        {"domain": "api", "principle": "Principle B", "count": 1},
        {"domain": "tools", "principle": "Principle B", "count": 1},
    ]
    assert body["shared"] == [{"source": "first-problem", "target": "third-problem", "count": 1}]


def test_the_capability_map_is_empty_before_one_is_pushed(found):
    _, client = found
    body = client.get("/v2/game/capability-map").json()
    assert body == {"root": "Claude", "domains": [], "relations": [], "principles": [], "shared": []}


def test_the_capability_map_leaves_out_what_only_gone_problems_filled(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    cmap = [
        {
            "key": "claude",
            "root": "Claude",
            "domains": [
                {
                    "key": "api",
                    "title": "Messages API",
                    "order": 0,
                    "capabilities": [
                        {"title": "Requests", "problem_keys": ["first-problem"]},
                        {"title": "Gone", "problem_keys": ["gone-problem"]},
                    ],
                },
                {
                    "key": "old",
                    "title": "Old domain",
                    "order": 1,
                    "capabilities": [
                        {"title": "Gone too", "problem_keys": ["gone-problem", "first-problem"]}
                    ],
                },
            ],
            "relations": [{"source": "api", "target": "old", "label": "gone"}],
        }
    ]
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(cmap)
    body = client.get("/v2/game/capability-map").json()
    # The empty capability goes; so does the domain whose only problem is already placed,
    # and the relation to it.
    assert [d["key"] for d in body["domains"]] == ["api"]
    assert [c["title"] for c in body["domains"][0]["capabilities"]] == ["Requests"]
    assert body["relations"] == [] and body["shared"] == []


# ---------- rounds of several problems or a map domain ----------


def _served(client, body):
    """Every question id a round serves: its first cards and all its batches."""
    first = client.post("/v2/game/rounds", json=body)
    assert first.status_code == 201, first.text
    round_ = first.json()
    ids = {c["id"] for c in round_["items"]}
    rid = round_["round_id"]
    for i in range(1, 10):
        batch = client.post(f"/v2/game/rounds/{rid}/batches", json={"batch_index": i, "count": 5}).json()
        if not batch["items"]:
            break
        ids |= {c["id"] for c in batch["items"]}
    return round_["total"], ids


def test_a_round_of_several_problems_serves_their_union_in_every_batch(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    # first: a, b; second: c (and the held one, never served); third: a, shared with first.
    total, served = _served(
        client, {"count": 1, "problems": ["first-problem", "second-problem", "third-problem"]}
    )
    assert total == 3 and served == {ids[0], ids[1], ids[2]}
    # The old single field joins the list; a key nothing knows is skipped.
    total, served = _served(
        client, {"count": 1, "problem": "second-problem", "problems": ["third-problem", "nope"]}
    )
    assert total == 2 and served == {ids[0], ids[2]}
    # An empty list is no filter, as JsonUtility sends it.
    assert client.post("/v2/game/rounds", json={"count": 10, "problems": []}).json()["total"] == 3


def test_several_problems_meet_a_tag_and_only_unknown_keys_are_404(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    _, served = _served(
        client, {"count": 10, "problems": ["first-problem", "second-problem"], "tag": "support"}
    )
    assert served == {ids[0], ids[2]}  # b has no tag
    resp = client.post("/v2/game/rounds", json={"count": 10, "problems": ["nope", "gone-problem"]})
    assert resp.status_code == 404 and resp.json()["code"] == "no_questions"


def test_a_domain_round_holds_the_problems_its_map_node_shows(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    cmap = client.get("/v2/game/capability-map").json()
    counts = {d["key"]: d["question_count"] for d in cmap["domains"]}
    total, served = _served(client, {"count": 1, "domain": "tools"})
    # second-problem and third-problem (gone-problem is left out, as on the map).
    assert served == {ids[0], ids[2]} and total == counts["tools"] == 2
    total, served = _served(client, {"count": 1, "domain": "api"})
    assert served == {ids[0], ids[1]} and total == counts["api"]
    # With problems the domain doesn't hold, the round takes them too.
    _, served = _served(client, {"count": 10, "domain": "api", "problems": ["second-problem"]})
    assert served == {ids[0], ids[1], ids[2]}


def test_a_domain_round_places_a_problem_where_the_map_does(bank):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    # first-problem is listed under both domains: the first in map order has it.
    cmap = [
        {
            "key": "claude",
            "root": "Claude",
            "domains": [
                {
                    "key": "api",
                    "title": "Messages API",
                    "order": 0,
                    "capabilities": [{"title": "Requests", "problem_keys": ["first-problem"]}],
                },
                {
                    "key": "tools",
                    "title": "Tool use",
                    "order": 1,
                    "capabilities": [{"title": "Again", "problem_keys": ["first-problem", "second-problem"]}],
                },
            ],
        }
    ]
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(cmap)
    _, served = _served(client, {"count": 10, "domain": "tools"})
    assert served == {ids[2]}


@pytest.mark.parametrize("domain", ["nope", "old"])
def test_a_domain_round_nothing_fills_is_404(bank, domain):
    questions, client = bank
    ids = [str(q["_id"]) for q in questions]
    _with_map(ids)
    cmap = [
        {
            "key": "claude",
            "root": "Claude",
            "domains": [
                {
                    "key": "old",
                    "title": "Old",
                    "order": 0,
                    "capabilities": [{"title": "Gone", "problem_keys": ["gone-problem"]}],
                }
            ],
        }
    ]
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection(cmap)
    resp = client.post("/v2/game/rounds", json={"count": 10, "domain": domain})
    assert resp.status_code == 404 and resp.json()["code"] == "no_questions"


def test_a_domain_round_without_a_map_is_404(found):
    _, client = found
    resp = client.post("/v2/game/rounds", json={"count": 10, "domain": "api"})
    assert resp.status_code == 404 and resp.json()["code"] == "no_questions"
