"""Secret crates and the Reveal: a board's hardest questions hide a skill, a correct scored
answer on one (without a Reveal on it) earns one Reveal charge, and a Reveal shows one
correct answer of a question not scored yet: on a multi-select question one not picked
yet. A revealed question is never learned and leaves the streak as it is. Four served
copies of the composed four-answer question (answer 1 is correct), as in `test_game_v2`."""

import pytest
from bson import ObjectId
from fakes import FakeCollection, FakeRounds, FakeStore
from fastapi.testclient import TestClient
from test_contract import MULTI
from test_game_multi import QID as MULTI_QID
from test_game_multi import multi_card
from test_game_v2 import _bank, clones

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_game_question_collection,
    get_async_learned_collection,
    get_async_learned_resets_collection,
    get_async_problems_collection,
    get_async_question_findings_collection,
    get_async_rounds_collection,
)
from claude_exam.api.game.domain import pick_secrets, secret_count, spread_secrets
from claude_exam.api.main import app

PLAYER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
RIGHT, WRONG = 1, 2


@pytest.fixture
def rounds():
    return FakeRounds()


@pytest.fixture
def learned():
    return FakeStore()


@pytest.fixture
def game(rounds, learned):
    """The question ids and a client over four questions."""
    _, db = _bank()
    cards = clones(db, 4)
    exam = [{"_id": ObjectId(c["question_id"])} for c in cards]
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection(cards)
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection(exam)
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_learned_collection] = lambda: learned
    resets = FakeStore()
    app.dependency_overrides[get_async_learned_resets_collection] = lambda: resets
    return [c["question_id"] for c in cards], TestClient(app)


def start(client, rounds, secrets=None, **body):
    """A round of every question; `secrets` replaces the secret crates it drew."""
    response = client.post("/v2/game/rounds", json={"count": 50, **body})
    assert response.status_code == 201, response.json()
    round_id = response.json()["round_id"]
    if secrets is not None:
        rounds.docs[ObjectId(round_id)]["secrets"] = list(secrets)
    return round_id


def answer(client, round_id, qid, index):
    url = f"/v2/game/rounds/{round_id}/answers"
    response = client.post(url, json={"question_id": qid, "answer_index": index})
    assert response.status_code == 200, response.json()
    return response.json()


def reveal(client, round_id, qid):
    return client.post(f"/v2/game/rounds/{round_id}/reveal", json={"question_id": qid})


# ---------- which crates are secret ----------


def test_one_secret_per_twelve_crates_at_most_four():
    assert [secret_count(n) for n in (0, 1, 11, 12, 24, 36, 48, 200)] == [0, 1, 1, 1, 2, 3, 4, 4]


def test_secrets_are_drawn_from_the_hardest_questions():
    docs = [{"question_id": f"q{i}", "difficulty": d} for i, d in enumerate([1, 3, 2, 3, 0, 1])]
    for _ in range(20):
        assert set(pick_secrets(docs, 24)) == {"q1", "q3"}
        # One wanted: either of the two hardest.
        assert pick_secrets(docs, 12)[0] in {"q1", "q3"}
    # Ties at the cut-off are all in the pool.
    three = pick_secrets(docs, 36)
    assert len(three) == 3 and {"q1", "q3"} <= set(three) and set(three) <= {"q1", "q3", "q2"}
    assert pick_secrets([], 24) == []


def test_a_walks_secrets_come_one_per_stretch_of_the_board():
    # A 48-crate walk: four stretches of 12, each with one 3 among 1s; past the board, 3s.
    docs = [{"question_id": f"q{i}", "difficulty": 3 if i % 12 == 5 or i >= 48 else 1} for i in range(60)]
    for _ in range(10):
        assert spread_secrets(docs, 48) == ["q5", "q17", "q29", "q41"]
    # A tie inside a stretch is drawn from; a stretch of equals still gives one.
    flat = [{"question_id": f"q{i}", "difficulty": 2} for i in range(24)]
    picked = spread_secrets(flat, 24)
    assert len(picked) == 2 and int(picked[0][1:]) < 12 <= int(picked[1][1:])
    assert spread_secrets([], 24) == []
    # No board size: every document given is the board.
    assert spread_secrets(docs[:12]) == ["q5"]


def test_a_board_round_lists_its_secrets_and_freeflow_has_none(game, rounds):
    _, client = game
    body = client.post("/v2/game/rounds", json={"count": 2, "board_size": 24}).json()
    # The board is capped at the 4 questions the round can serve: one secret, not two.
    assert len(body["secret_ids"]) == 1
    assert set(body["secret_ids"]) <= {i["id"] for i in body["items"]}
    empty = client.post("/v2/game/rounds", json={"empty": True}).json()
    assert empty["secret_ids"] == []


# ---------- earning a charge ----------


def test_a_correct_answer_on_a_secret_crate_earns_one_charge_once(game, rounds):
    ids, client = game
    round_id = start(client, rounds, secrets=[ids[0], ids[1]])
    plain = answer(client, round_id, ids[2], RIGHT)
    assert (plain["skill_earned"], plain["reveal_remaining"]) == (False, 0)
    earned = answer(client, round_id, ids[0], RIGHT)
    assert (earned["skill_earned"], earned["reveal_remaining"]) == (True, 1)
    # A retry and a read-back say it again without a second charge.
    assert answer(client, round_id, ids[0], RIGHT) == earned
    read = client.get(f"/v2/game/rounds/{round_id}/answers/{ids[0]}").json()
    assert (read["skill_earned"], read["reveal_remaining"]) == (True, 1)
    wrong = answer(client, round_id, ids[1], WRONG)
    assert (wrong["skill_earned"], wrong["reveal_remaining"]) == (False, 1)


def test_a_lost_grant_is_made_up_by_a_retry(game, rounds):
    ids, client = game
    round_id = start(client, rounds, secrets=[ids[0]])
    answer(client, round_id, ids[0], RIGHT)
    doc = rounds.docs[ObjectId(round_id)]
    # As if the request died between recording the answer and granting the skill.
    doc["secrets_earned"], doc["reveal_remaining"] = [], 0
    retried = answer(client, round_id, ids[0], RIGHT)
    assert (retried["skill_earned"], retried["reveal_remaining"]) == (True, 1)


# ---------- using it ----------


def test_reveal_shows_the_correct_answer_once_and_uses_a_charge(game, rounds):
    ids, client = game
    round_id = start(client, rounds, secrets=[ids[0]])
    none = reveal(client, round_id, ids[1])
    assert (none.status_code, none.json()["code"]) == (409, "no_reveal_charges")
    answer(client, round_id, ids[0], RIGHT)
    shown = reveal(client, round_id, ids[1])
    assert shown.status_code == 200
    assert shown.json() == {"question_id": ids[1], "revealed_index": RIGHT, "reveal_remaining": 0}
    assert reveal(client, round_id, ids[1]).json() == shown.json()  # a retry
    again = reveal(client, round_id, ids[2])
    assert again.json()["code"] == "no_reveal_charges"
    state = client.get(f"/v2/game/rounds/{round_id}").json()
    assert state["secret_ids"] == [ids[0]] and state["reveal_remaining"] == 0
    assert state["revealed"] == [{"question_id": ids[1], "revealed_index": RIGHT}]


def test_reveal_is_refused_once_answered(game, rounds):
    ids, client = game
    round_id = start(client, rounds, secrets=[])
    rounds.docs[ObjectId(round_id)]["reveal_remaining"] = 1
    answer(client, round_id, ids[0], WRONG)
    late = reveal(client, round_id, ids[0])
    assert (late.status_code, late.json()["code"]) == (409, "already_answered")
    assert rounds.docs[ObjectId(round_id)]["reveal_remaining"] == 1


def test_a_revealed_answer_scores_but_is_not_learned_and_keeps_the_streak(game, rounds, learned):
    ids, client = game
    round_id = start(client, rounds, secrets=[ids[0]], player_id=PLAYER)
    first = answer(client, round_id, ids[0], RIGHT)
    assert first["correct_streak"] == 1 and len(learned.docs) == 1
    reveal(client, round_id, ids[1])
    helped = answer(client, round_id, ids[1], RIGHT)
    assert helped["is_correct"] and helped["correct_streak"] == 1
    assert [d["question_id"] for d in learned.docs] == [ids[0]]
    # A wrong answer after a Reveal doesn't restart the streak either.
    rounds.docs[ObjectId(round_id)]["reveal_remaining"] = 1
    reveal(client, round_id, ids[2])
    assert answer(client, round_id, ids[2], WRONG)["correct_streak"] == 1


def test_a_secret_crate_answered_after_a_reveal_earns_nothing(game, rounds):
    ids, client = game
    round_id = start(client, rounds, secrets=[ids[0]])
    rounds.docs[ObjectId(round_id)]["reveal_remaining"] = 1
    reveal(client, round_id, ids[0])
    helped = answer(client, round_id, ids[0], RIGHT)
    assert (helped["skill_earned"], helped["reveal_remaining"]) == (False, 0)


# ---------- multi-select ----------


@pytest.fixture
def multi(rounds):
    card = multi_card()
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection([card])
    app.dependency_overrides[get_async_collection] = lambda: FakeCollection([MULTI])
    app.dependency_overrides[get_async_rounds_collection] = lambda: rounds
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection([])
    return TestClient(app)


def test_on_a_multi_select_question_reveal_shows_a_correct_card_not_picked(multi, rounds):
    round_id = start(multi, rounds, secrets=[], assessment_type="multi-select", count=1)
    rounds.docs[ObjectId(round_id)]["reveal_remaining"] = 1
    url = f"/v2/game/rounds/{round_id}/answers"
    first = multi.post(url, json={"question_id": MULTI_QID, "answer_index": 0}).json()
    assert not first["scored"]
    shown = reveal(multi, round_id, MULTI_QID).json()
    assert shown["revealed_index"] == 2  # A and C are correct; A is picked already
    scored = multi.post(url, json={"question_id": MULTI_QID, "answer_index": 2}).json()
    assert scored["scored"] and scored["is_correct"] and scored["correct_streak"] == 0
    solved = reveal(multi, round_id, MULTI_QID)
    assert solved.json() == shown  # repeats, never a second charge


# ---------- races ----------


def test_an_answer_racing_a_reveal_does_not_count_into_the_streak(game, rounds, monkeypatch):
    """A Reveal written after the answer read the round, before its write: the write
    misses (409 `round_changed`) and the retry plays it as revealed."""
    from claude_exam.api.game.repository import RoundRepository

    ids, client = game
    round_id = start(client, rounds, secrets=[])
    real = RoundRepository.record_answer
    raced = []

    async def reveal_first(self, rid, qid, *args, **kwargs):
        if not raced:
            raced.append(qid)
            rounds.docs[rid].setdefault("revealed", {})[qid] = RIGHT
        return await real(self, rid, qid, *args, **kwargs)

    monkeypatch.setattr(RoundRepository, "record_answer", reveal_first)
    url = f"/v2/game/rounds/{round_id}/answers"
    lost = client.post(url, json={"question_id": ids[0], "answer_index": RIGHT})
    assert (lost.status_code, lost.json()["code"]) == (409, "round_changed")
    retried = answer(client, round_id, ids[0], RIGHT)
    assert retried["is_correct"] and retried["correct_streak"] == 0


def test_a_board_size_beyond_the_pool_draws_no_more_secrets(game, rounds):
    _, client = game
    body = client.post("/v2/game/rounds", json={"count": 4, "board_size": 48}).json()
    assert len(body["secret_ids"]) == 1
