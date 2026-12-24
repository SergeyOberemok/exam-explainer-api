"""The `/v2/game` rounds (`RoundService` over composed `game_question` documents) against a
real MongoDB, to prove the conditional writes (and the operator semantics `tests/fakes.py`
imitates).

Opt-in: set TEST_MONGO_URL (e.g. mongodb://127.0.0.1:27017). Each run uses a fresh,
randomly named database and drops it afterwards; nothing else on the server is touched.

    TEST_MONGO_URL=mongodb://127.0.0.1:27017 uv run --with pytest pytest tests/test_game_mongo.py
"""

import asyncio
import os
import secrets

import pytest
from bson import ObjectId
from pymongo import AsyncMongoClient

from claude_exam.api.core import collections
from claude_exam.api.game import errors, repository
from claude_exam.api.game import rounds as rounds_module
from claude_exam.api.game.answers import AnswerService
from claude_exam.api.game.browse import BrowseService
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.flag_repository import FlagRepository
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.rounds import RoundService
from claude_exam.api.game.schemas import GameRoundRequest
from claude_exam.api.indexes import ensure_indexes
from claude_exam.api.questions.repository import QuestionRepository

MONGO_URL = os.environ.get("TEST_MONGO_URL")
pytestmark = [
    pytest.mark.skipif(not MONGO_URL, reason="set TEST_MONGO_URL to run against MongoDB"),
    pytest.mark.anyio,
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def db():
    client = AsyncMongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
    name = f"claude_exam_test_{secrets.token_hex(6)}"
    try:
        yield client[name]
    finally:
        await client.drop_database(name)
        await client.close()


def card(question_id: str, **kw):
    """A composed `game_question` document, as `compose.compose_and_store` writes one."""
    return {
        "question_id": question_id,
        "held": False,
        "section": "S",
        "assessment_type": "t",
        "scenario": "",
        "stage": "",
        "order": 0,
        "objectives": ["o1"],
        "difficulty": 1,
        "count": 4,
        "public": {
            "id": question_id,
            "section": "S",
            "assessment_type": "t",
            "question": "q",
            "ask": {"text": "q?"},
        },
        "key": {
            "correct": 1,
            "review": {"explanation": "e", "feedbacks": ["a", "b", "c", "d"]},
            "outcomes": [
                {
                    "index": i,
                    "verdict": "correct" if i == 1 else "incorrect",
                    "impact": "success" if i == 1 else "failure",
                    "consequence": f"c{i}",
                }
                for i in range(4)
            ],
        },
        **kw,
    }


class Game(AnswerService):
    """The game's services over the same repositories, as one object."""

    def __init__(self, *repositories):
        data = GameData(*repositories)
        super().__init__(data)
        playing, browsing = RoundService(data), BrowseService(data)
        self.create, self.next_batch = playing.create, playing.next_batch
        self.add_question, self.round_state = playing.add_question, playing.round_state
        self.list_questions, self.sections = browsing.list_questions, browsing.sections


async def make_service(db, count):
    """A service over `count` composed questions (and their `examination` docs); their ids."""
    ids = [str(ObjectId()) for _ in range(count)]
    if ids:
        await db["game_question"].insert_many([card(i) for i in ids])
        await db["examination"].insert_many([{"_id": ObjectId(i)} for i in ids])
    svc = Game(
        CardRepository(db["game_question"]),
        RoundRepository(db["game_rounds"]),
        QuestionRepository(db["examination"]),
    )
    return svc, ids


async def test_answer_once_eliminated_blocked_and_recorded(db):
    svc, ids = await make_service(db, 1)
    game_round = await svc.create(GameRoundRequest(count=10))
    rid, qid = ObjectId(game_round.round_id), ids[0]

    fifty = await svc.fifty_fifty(rid, qid)
    assert len(fifty.eliminated_indices) == 2 and 1 not in fifty.eliminated_indices
    # `$ne` on the eliminated array refuses either removed answer.
    with pytest.raises(errors.AnswerEliminated):
        await svc.answer(rid, qid, fifty.eliminated_indices[0])

    result = await svc.answer(rid, qid, 1)
    assert result.is_correct
    with pytest.raises(errors.AlreadyAnswered):
        await svc.answer(rid, qid, 0)
    assert await svc.recorded_answer(rid, qid) == result


@pytest.mark.parametrize("guide", [True, False])
async def test_an_answer_knows_whether_its_round_is_guided(db, guide):
    """The payoff of an analogy a guided round did not show stays out of its results: every
    read and write behind a result has to fetch the round's `guide`."""
    svc, ids = await make_service(db, 1)
    told = {"key.analogy": "PAYOFF", "key.explainer": {"cause": "C", "fact": "F", "plain": True}}
    await db["game_question"].update_one({"question_id": ids[0]}, {"$set": told})
    rid = ObjectId((await svc.create(GameRoundRequest(count=1, guide=guide))).round_id)

    result = await svc.answer(rid, ids[0], 1)
    assert result.explainer.plain and result.analogy == ("" if guide else "PAYOFF")
    assert await svc.recorded_answer(rid, ids[0]) == result
    assert (await svc.round_state(rid)).answers[0].analogy == result.analogy


async def test_multi_select_picks_are_conditional_on_the_picks_before(db):
    """A multi-select question (B and D correct): the first pick matches a missing
    `picks` field (an equality on [] would not), a pick decided on stale picks misses,
    and the second pick scores all or nothing in the same write."""
    qid = str(ObjectId())
    multi = card(qid, assessment_type="multi-select")
    multi["key"]["correct_indices"] = [1, 3]
    await db["game_question"].insert_one(multi)
    await db["examination"].insert_one({"_id": ObjectId(qid)})
    svc = Game(
        CardRepository(db["game_question"]),
        RoundRepository(db["game_rounds"]),
        QuestionRepository(db["examination"]),
    )
    rid = ObjectId((await svc.create(GameRoundRequest(count=10, assessment_type="any"))).round_id)

    first = await svc.answer(rid, qid, 3)
    assert (first.scored, first.is_correct, first.correct_indices) == (False, True, [])
    # Decided on the picks before the first one: the write misses.
    assert await svc.rounds.record_pick(rid, qid, 0, [], completes=False, correct=False) is None
    scored = await svc.answer(rid, qid, 1)
    assert scored.scored and scored.is_correct and scored.correct_streak == 1
    stored = await db["game_rounds"].find_one({"_id": rid})
    assert stored["picks"][qid] == [3, 1] and stored["answers"][qid] == 3
    assert await svc.recorded_answer(rid, qid) == scored


async def test_a_streak_gives_a_charge_back_up_to_the_most(db):
    svc, ids = await make_service(db, 7)
    game_round = await svc.create(GameRoundRequest(count=7))
    rid = ObjectId(game_round.round_id)
    order = [c.id for c in game_round.items]
    await svc.fifty_fifty(rid, order[6])

    seen = []
    for question_id in order[:6]:
        result = await svc.answer(rid, question_id, 1)
        seen.append((result.fifty_fifty_remaining, result.correct_streak))
    # The third in a row refills; at the most, the sixth only starts the streak over.
    assert seen == [(2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 0)]
    removed = (await svc.fifty_fifty(rid, order[6])).eliminated_indices
    left = next(i for i in range(4) if i != 1 and i not in removed)
    assert (await svc.answer(rid, order[6], left)).correct_streak == 0


async def test_batches_exclude_everything_in_the_round(db):
    svc, ids = await make_service(db, 6)
    game_round = await svc.create(GameRoundRequest(count=2))
    rid = ObjectId(game_round.round_id)
    started = [c.id for c in game_round.items]
    searched = next(i for i in ids if i not in started)
    await svc.add_question(rid, searched)

    batch = await svc.next_batch(rid, 1, 10)
    got = [c.id for c in batch.items]
    assert sorted(started + [searched] + got) == sorted(ids) and batch.remaining == 0
    assert await svc.next_batch(rid, 1, 10) == batch  # A retry returns the stored batch.
    assert (await svc.next_batch(rid, 2, 10)).items == []


async def test_concurrent_batch_and_add_cannot_duplicate(db):
    svc, ids = await make_service(db, 3)
    started = await svc.create(GameRoundRequest(count=1))
    rid = ObjectId(started.round_id)
    rounds = RoundRepository(db.game_rounds)
    # A question the round does not have yet (the start samples one at random).
    other = next(i for i in ids if i != started.items[0].id)
    # A search add lands between sampling a batch and writing it: the batch write must miss.
    assert await rounds.add_question(rid, other, {"correct": 1, "count": 4, "key": {}})
    assert not await rounds.add_batch(rid, 1, {other: {}})
    stored = await db.game_rounds.find_one({"_id": rid})
    assert stored["question_ids"].count(other) == 1


async def test_round_cap_uses_the_question_ids_index(db, monkeypatch):
    monkeypatch.setattr(repository, "MAX_ROUND_QUESTIONS", 2)
    monkeypatch.setattr(rounds_module, "MAX_ROUND_QUESTIONS", 2)
    svc, ids = await make_service(db, 3)
    rid = ObjectId((await svc.create(GameRoundRequest(count=2))).round_id)
    in_round = (await db.game_rounds.find_one({"_id": rid}))["question_ids"]
    left = next(i for i in ids if i not in in_round)
    with pytest.raises(errors.RoundFull):
        await svc.add_question(rid, left)


async def test_v2_rounds_serve_composed_documents_and_answer_once(db):
    ids = [str(ObjectId()) for _ in range(3)]
    await db["game_question"].insert_many([card(ids[0]), card(ids[1]), card(ids[2], held=True)])
    svc = Game(
        CardRepository(db["game_question"]),
        RoundRepository(db["game_rounds"]),
        QuestionRepository(db["examination"]),
    )

    started = await svc.create(GameRoundRequest(count=5))
    assert sorted(c.id for c in started.items) == sorted(ids[:2]) and started.total == 2
    rid = ObjectId(started.round_id)
    # The key is kept in the round, not sent; answering returns that answer's outcome.
    stored = await db["game_rounds"].find_one({"_id": rid})
    assert stored["questions"][ids[0]]["key"]["outcomes"][2]["consequence"] == "c2"
    result = await svc.answer(rid, ids[0], 2)
    assert (result.is_correct, result.outcome.consequence) == (False, "c2")
    with pytest.raises(errors.AlreadyAnswered):
        await svc.answer(rid, ids[0], 1)
    assert (await svc.next_batch(rid, 1, 5)).items == []
    # A held question exists but is not served; an unknown one is not found.
    await db["examination"].insert_one({"_id": ObjectId(ids[2])})
    with pytest.raises(errors.QuestionNotPlayable):
        await svc.add_question(rid, ids[2])
    with pytest.raises(errors.QuestionNotFound):
        await svc.add_question(rid, str(ObjectId()))
    listed = await svc.list_questions(10, None, None, shuffle=False)
    assert [c.id for c in listed.items] == sorted(ids[:2]) and listed.total == 2
    assert await svc.sections() == ["S"]


async def test_a_round_is_read_back_and_the_old_expiry_index_retired(db):
    from claude_exam.api.core import collections

    svc, ids = await make_service(db, 2)
    rid = ObjectId((await svc.create(GameRoundRequest(count=2))).round_id)
    await db[collections.ROUNDS].create_index("created_at", expireAfterSeconds=86400)
    await db[collections.ROUNDS].update_one({"_id": rid}, {"$unset": {"touched_at": ""}})
    await ensure_indexes(db)
    await ensure_indexes(db)  # Safe to run again.
    indexes = await db[collections.ROUNDS].index_information()
    assert "created_at_1" not in indexes
    assert indexes["touched_at_1"]["expireAfterSeconds"] == 30 * 24 * 60 * 60

    before = (await db[collections.ROUNDS].find_one({"_id": rid}))["touched_at"]
    await svc.answer(rid, ids[0], 1)
    state = await svc.round_state(rid)
    assert sorted(c.id for c in state.items) == sorted(ids)
    assert [a.question_id for a in state.answers] == [ids[0]] and state.batch_count == 1
    assert (await db[collections.ROUNDS].find_one({"_id": rid}))["touched_at"] >= before
    with pytest.raises(errors.RoundNotFound):
        await svc.round_state(ObjectId())


# --- the vault's findings: titles swapped within one push, against the real indexes ----


async def test_findings_push_swaps_titles_against_the_unique_indexes(db):
    from claude_exam.api.core import collections
    from claude_exam.api.findings.repository import ProblemRepository, QuestionFindingsRepository
    from claude_exam.api.findings.schemas import VaultIteration
    from claude_exam.api.findings.service import FindingsService

    await ensure_indexes(db)
    a, b = str(ObjectId()), str(ObjectId())
    await db[collections.EXAMINATION].insert_many([{"_id": ObjectId(a)}, {"_id": ObjectId(b)}])
    service = FindingsService(
        QuestionRepository(db[collections.EXAMINATION]),
        ProblemRepository(db[collections.PROBLEMS]),
        QuestionFindingsRepository(db[collections.QUESTION_FINDINGS]),
    )

    def iteration(qa, qb, pa, pb, keys=None):
        keys = keys or {}
        return VaultIteration.model_validate(
            {
                "questions": [
                    {"question_id": a, "title": qa, "tags": []},
                    {"question_id": b, "title": qb, "tags": []},
                ],
                "problems": [
                    {"key": keys.get("p"), "title": pa, "question_ids": [a]},
                    {"key": keys.get("q"), "title": pb, "question_ids": [b]},
                ],
            }
        )

    first = await service.push(iteration("Alpha", "Beta", "Problem one", "Problem two"))
    keys = {"p": first.keys["Problem one"], "q": first.keys["Problem two"]}
    # Swapped, and changed only in case for one of them: the real indexes compare without case.
    await service.push(iteration("beta", "Alpha", "Problem two", "Problem one", keys))
    titles = {d["question_id"]: d["title"] async for d in db[collections.QUESTION_FINDINGS].find()}
    assert titles == {a: "beta", b: "Alpha"}
    problems = {d["key"]: d["title"] async for d in db[collections.PROBLEMS].find()}
    assert problems == {keys["p"]: "Problem two", keys["q"]: "Problem one"}
    again = await service.push(iteration("beta", "Alpha", "Problem two", "Problem one", keys))
    assert again.questions == [] and again.problems == []


# --- exams: the kind is backfilled onto older game documents and filters rounds ---------


async def test_game_documents_get_their_question_kind_and_rounds_keep_one_exam(db):
    from claude_exam.api.core import collections
    from claude_exam.api.indexes import ensure_game_kinds, ensure_indexes

    architect, developer, orphan = (str(ObjectId()) for _ in range(3))
    await db[collections.EXAMINATION].insert_many(
        [{"_id": ObjectId(architect)}, {"_id": ObjectId(developer), "kind": "developer"}]
    )
    await db[collections.GAME_QUESTION].insert_many([card(architect), card(developer), card(orphan)])
    await ensure_indexes(db)
    stored = {d["question_id"]: d["kind"] async for d in db[collections.GAME_QUESTION].find()}
    assert stored == {architect: "architect", developer: "developer", orphan: "architect"}
    assert await ensure_game_kinds(db) == 0  # Safe to run again.

    svc = Game(CardRepository(db[collections.GAME_QUESTION]), RoundRepository(db[collections.ROUNDS]))
    dev = await svc.create(GameRoundRequest(count=10, kind="developer"))
    assert [(c.id, c.kind) for c in dev.items] == [(developer, "developer")]
    arch = await svc.create(GameRoundRequest(count=10, kind="architect"))
    assert sorted(c.id for c in arch.items) == sorted([architect, orphan])


async def test_learned_questions_mark_once_count_and_reset(db):
    """Marking is an upsert keyed by player and question (the unique index makes it
    race-safe), counted per exam, and a reset forgets one exam or all."""
    from claude_exam.api.game.learned_repository import LearnedRepository

    collection = db["learned_questions"]
    await collection.create_index([("player_id", 1), ("question_id", 1)], unique=True)
    resets = db["learned_resets"]
    await resets.create_index([("player_id", 1), ("kind", 1)], unique=True)
    learned = LearnedRepository(collection, resets)
    player = "p" * 32
    assert await learned.last_reset(player, "architect") is None
    a, b, c = (str(ObjectId()) for _ in range(3))
    for question_id, kind in ((a, "architect"), (a, "architect"), (b, "architect"), (c, "developer")):
        await learned.mark(player, question_id, kind, "h1")
    await learned.mark("q" * 32, a, "architect")

    def kinds(marks):
        return sorted((m["question_id"], m["kind"]) for m in marks)

    assert kinds(await learned.marks(player)) == sorted(
        [(a, "architect"), (b, "architect"), (c, "developer")]
    )
    # Learning it again on a new text brings the mark's text up to date, still one record.
    await learned.mark(player, a, "architect", "h2")
    assert {m["question_id"]: m["text_hash"] for m in await learned.marks(player)}[a] == "h2"
    assert await collection.count_documents({"player_id": player}) == 3
    await learned.clear(player, "developer")
    assert kinds(await learned.marks(player)) == sorted([(a, "architect"), (b, "architect")])
    assert await learned.last_reset(player, "architect") is None
    developer = await learned.last_reset(player, "developer")
    assert developer is not None
    await learned.clear(player)
    assert await learned.last_reset(player, "architect") is not None
    assert await learned.last_reset(player, "developer") >= developer
    assert await learned.marks(player) == []
    assert [m["question_id"] for m in await learned.marks("q" * 32)] == [a]


async def test_device_saves_are_listed_per_player_newest_first(db):
    """`save_device` keeps the device's board save on the round, and `saved_for_player`
    lists the player's saved rounds by the index `ensure_indexes` makes."""

    await ensure_indexes(db)
    rounds = RoundRepository(db[collections.ROUNDS])
    player, other = "p" * 32, "q" * 32
    first = await rounds.create({"player": player}, {})
    second = await rounds.create({"player": player}, {})
    theirs = await rounds.create({"player": other}, {})
    await rounds.create({"player": player}, {})  # never saved
    assert await rounds.save_device(ObjectId(first), "a") is not None
    await rounds.save_device(ObjectId(second), "b")
    await rounds.save_device(ObjectId(theirs), "c")
    await rounds.save_device(ObjectId(first), "a2")
    assert await rounds.save_device(ObjectId(), "x") is None

    listed = await rounds.saved_for_player(player, 20)
    assert [(str(d["_id"]), d["device"]) for d in listed] == [(first, "a2"), (second, "b")]
    assert len(await rounds.saved_for_player(player, 1)) == 1
    assert await rounds.forget_device(ObjectId(second))
    assert [str(d["_id"]) for d in await rounds.saved_for_player(player, 20)] == [first]
    plan = (
        await db[collections.ROUNDS]
        .find({"filters.player": player, "device": {"$exists": True}})
        .sort([("device_saved_at", -1)])
        .explain()
    )
    assert "filters.player_1_device_saved_at_-1" in str(plan)


async def test_a_mark_is_one_per_player_and_question_and_opens_again(db):
    await ensure_indexes(db)
    flags = FlagRepository(db[collections.QUESTION_FLAGS])
    fields = {"state": "needs_review", "fields": [], "note": "", "text_hash": "h", "shown": {}}
    # Two marks at once can't make two records (the unique index).
    await asyncio.gather(*(flags.put("p1", "q1", fields) for _ in range(5)), return_exceptions=True)
    await flags.put("p2", "q1", {**fields, "state": "needs_update"})
    assert [f["player_id"] for f in await flags.list()] == ["p2", "p1"]
    (mine,) = await flags.list("needs_review")
    await flags.resolve(mine["_id"])
    assert await flags.list("needs_review") == []
    assert len(await flags.list("needs_review", open_only=False)) == 1
    await flags.put("p1", "q1", fields)
    assert len(await flags.list("needs_review")) == 1
    await flags.remove("p1", "q1")
    assert await db[collections.QUESTION_FLAGS].count_documents({}) == 1
