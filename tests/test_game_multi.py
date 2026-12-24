"""Multi-select questions ("Select TWO") in `/v2/game`: one pick per call, the first two
picks scored all or nothing, the key held back until then, the 50/50 removing one wrong
card. The question and its composed document come from `test_contract` (Q4: A and C
correct)."""

import asyncio

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from claude_exam.api.core import collections
from claude_exam.api.game.answers import AnswerService
from claude_exam.api.game.cards import GameData, card_entry
from claude_exam.api.game.domain import STREAK_FOR_CHARGE, context_phrases
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.main import app
from claude_exam.api.pipeline.steps import compose
from claude_exam.api.questions.domain import is_playable
from fakes import DB, FakeCollection, FakeRounds
from test_contract import (
    EXAM,
    MULTI,
    MULTI_DECOMPOSITION,
    MULTI_STORY,
    MULTI_TAGS,
    Q4,
    v2_cards,
    with_answer_texts,
)

QID = str(Q4)
# What only the key may tell before the scoring pick.
HELD_BACK = ("consequence", "misconception", "reason", "gaps", "supported_requirements")


def multi_card() -> dict:
    now = compose.text_hash(MULTI)
    correct = compose.correct_indices(MULTI)
    explainer = {
        "text_hash": now,
        "tests": ["EXPLAINED?"],
        "options": [
            {"index": i, "results": [{"passes": i in correct, "result": "EXPLAINED"}]}
            for i in range(len(MULTI["prompt"]["answers"]))
        ],
        "trap": {"index": next(i for i in range(4) if i not in correct), "shared": "s", "difference": "d"},
        "rule": "EXPLAINED",
    }
    case = {"text_hash": now, "cause": "EXPLAINED", "if_wrong": []}
    composed, lacks = compose.compose(
        MULTI, MULTI_TAGS, MULTI_STORY, MULTI_DECOMPOSITION, case=case, explainer=explainer
    )
    assert lacks == []
    composed = with_answer_texts(composed, MULTI_STORY, MULTI_TAGS)
    return {**composed, "_id": ObjectId(), "question_id": QID, "held": False}


@pytest.fixture
def rounds():
    return FakeRounds()


@pytest.fixture
def client(rounds):
    card = multi_card()
    DB[collections.GAME_QUESTION] = FakeCollection([card])
    DB[collections.EXAMINATION] = FakeCollection([MULTI])
    DB[collections.ROUNDS] = rounds
    DB[collections.PROBLEMS] = FakeCollection([])
    DB[collections.QUESTION_FINDINGS] = FakeCollection([])
    return TestClient(app)


def start(client) -> str:
    response = client.post("/v2/game/rounds", json={"count": 1, "assessment_type": "multi-select"})
    assert response.status_code == 201
    return f"/v2/game/rounds/{response.json()['round_id']}"


def pick(client, base, index):
    return client.post(f"{base}/answers", json={"question_id": QID, "answer_index": index})


def test_multi_select_is_playable_and_composed():
    assert is_playable(MULTI)
    assert not is_playable({**MULTI, "assessment_type": "multiple-choice"})
    # Two correct of three leaves one wrong card: too few to discover anything.
    three = {**MULTI, "prompt": {**MULTI["prompt"], "answers": MULTI["prompt"]["answers"][:3]}}
    assert not is_playable(three)
    card = multi_card()
    assert card["public"]["pick_count"] == 2
    assert card["key"]["correct"] == 0 and card["key"]["correct_indices"] == [0, 2]
    assert [o["verdict"] for o in card["key"]["outcomes"]] == ["correct", "incorrect"] * 2


def test_the_explainer_comes_with_the_scoring_pick_only(client):
    assert "EXPLAINED" not in client.get("/v2/game/questions", params={"assessment_type": "any"}).text
    found = client.post(
        "/v2/search/game-questions", json={"q": "settings key logs", "assessment_type": "any"}
    )
    assert found.json()["items"] and "EXPLAINED" not in found.text
    created = client.post("/v2/game/rounds", json={"count": 1, "assessment_type": "any"})
    assert "EXPLAINED" not in created.text
    base = f"/v2/game/rounds/{created.json()['round_id']}"
    first = pick(client, base, 0)
    assert first.json()["scored"] is False and first.json()["explainer"]["tests"] == []
    assert "EXPLAINED" not in first.text and "EXPLAINED" not in client.get(base).text
    told = pick(client, base, 1).json()["explainer"]
    assert told["tests"] == ["EXPLAINED?"] and told["cause"] == "EXPLAINED" and len(told["options"]) == 4
    # A round read back explains what it scored.
    assert client.get(base).json()["answers"][0]["explainer"] == told


def test_a_guide_comes_only_on_the_cards_of_a_round_that_asks_for_it(client):
    """The cause, fact, tests, terms and ignore help to think before answering; how the
    answers do on the tests, the trap and the rule stay in the key until it is scored."""
    empty = {"cause": "", "fact": "", "tests": [], "terms": [], "ignore": []}
    guide = {**empty, "cause": "EXPLAINED", "tests": ["EXPLAINED?"]}
    asks = {"count": 1, "assessment_type": "any"}
    plain = client.post("/v2/game/rounds", json=asks).json()
    assert plain["items"][0]["guide"] == empty
    created = client.post("/v2/game/rounds", json={**asks, "guide": True})
    assert created.json()["items"][0]["guide"] == guide
    base = f"/v2/game/rounds/{created.json()['round_id']}"
    # A second question comes in a later batch, which a retry reads back.
    other = {**multi_card(), "question_id": str(ObjectId())}
    DB[collections.GAME_QUESTION] = FakeCollection([multi_card(), other])
    for _ in range(2):
        batch = client.post(f"{base}/batches", json={"batch_index": 1, "count": 1})
        assert [c["guide"] for c in batch.json()["items"]] == [guide]
    added = client.post(f"{base}/questions", json={"question_id": QID})
    assert added.json()["item"]["guide"] == guide
    first = pick(client, base, 0)
    state = client.get(base)
    assert [c["guide"] for c in state.json()["items"]] == [guide, guide]
    for response in (created, batch, added, first, state):
        assert '"passes"' not in response.text and '"EXPLAINED"}' not in response.text
        assert "shared" not in response.text.replace('"shared":""', "")
    # A freeflow round asks once and gets a guide with each question added.
    free = client.post(
        "/v2/game/rounds", json={"count": 1, "empty": True, "guide": True, "max_answers": 6}
    ).json()
    added = client.post(f"/v2/game/rounds/{free['round_id']}/questions", json={"question_id": QID})
    assert added.json()["item"]["guide"] == guide
    assert "guide" not in multi_card()["public"]


def test_a_plain_guide_replaces_the_background_and_analogy_of_the_briefing(client):
    """The cause and fact of a plain explainer say what those parts said, so a guided round
    drops them, and the analogy's payoff too; any other round keeps them. What is said of
    each answer waits for the score."""
    card = multi_card()
    card["public"]["briefing"] = [
        {"role": "context", "text": "CONTEXT", "entity_ids": []},
        {"role": "background", "text": "BACKGROUND", "entity_ids": []},
        {"role": "analogy", "text": "ANALOGY", "entity_ids": []},
    ]
    card["key"]["analogy"] = "PAYOFF"
    told = card["key"]["explainer"]
    told["plain"] = True
    for option in told["options"]:
        option["then"] = "AFTER"
    DB[collections.GAME_QUESTION] = FakeCollection([card])

    def play(guide):
        asks = {"count": 1, "assessment_type": "any", "guide": guide}
        created = client.post("/v2/game/rounds", json=asks)
        base = f"/v2/game/rounds/{created.json()['round_id']}"
        first = pick(client, base, 0)
        assert "AFTER" not in created.text and "AFTER" not in first.text
        roles = [p["role"] for p in created.json()["items"][0]["briefing"]]
        return roles, pick(client, base, 1).json()

    roles, scored = play(guide=True)
    assert roles == ["context"] and scored["analogy"] == ""
    assert [o["then"] for o in scored["explainer"]["options"]] == ["AFTER"] * 4
    roles, scored = play(guide=False)
    assert roles == ["context", "background", "analogy"] and scored["analogy"] == "PAYOFF"


def test_multi_select_is_served_only_when_asked_for(client):
    """A client that does not ask for multi-select questions never meets one: not in a
    round, a browse, the game search or the counts."""
    none = client.post("/v2/game/rounds", json={"count": 5})
    assert none.status_code == 404 and none.json()["code"] == "no_questions"
    assert client.get("/v2/game/questions").json()["items"] == []
    assert client.get("/v2/game/questions", params={"assessment_type": "multi-select"}).json()["total"] == 1
    assert client.post("/v2/search/game-questions", json={"q": "settings key logs"}).json()["items"] == []
    found = client.post(
        "/v2/search/game-questions", json={"q": "settings key logs", "assessment_type": "multi-select"}
    ).json()
    assert [c["id"] for c in found["items"]] == [QID]
    assert all(o["count"] == 0 for o in client.get("/v2/game/objectives").json()["items"])
    assert client.get("/v2/game/sections").json()["items"] == []
    assert all(c["count"] == 0 for c in client.get("/v2/game/story").json()["chapters"])
    # An opt-in client gets counts that match what its rounds serve.
    opt_in = {"assessment_type": "multi-select"}
    objectives = client.get("/v2/game/objectives", params=opt_in).json()["items"]
    assert sum(o["count"] for o in objectives) >= 1
    assert client.get("/v2/game/sections", params=opt_in).json()["items"] == [MULTI["section"]]
    story = client.get("/v2/game/story", params=opt_in).json()
    assert sum(c["count"] for c in story["chapters"]) == 1


def test_any_serves_single_and_multi_select_mixed(rounds):
    """`assessment_type: "any"` is how a client with the discovery play asks for every
    kind: rounds, the game search and the counts then include both; the default still
    leaves multi-select out."""
    cards = [*v2_cards(), multi_card()]
    DB[collections.GAME_QUESTION] = FakeCollection(cards)
    DB[collections.EXAMINATION] = FakeCollection([*EXAM, MULTI])
    DB[collections.ROUNDS] = rounds
    DB[collections.PROBLEMS] = FakeCollection([])
    DB[collections.QUESTION_FINDINGS] = FakeCollection([])
    client = TestClient(app)
    any_kind = {"assessment_type": "any"}

    mixed = client.post("/v2/game/rounds", json={"count": 5, **any_kind}).json()
    assert sorted(c["pick_count"] for c in mixed["items"]) == [1, 2]
    assert mixed["total"] == 2
    single = client.post("/v2/game/rounds", json={"count": 5}).json()
    assert [c["pick_count"] for c in single["items"]] == [1]

    found = client.post("/v2/search/game-questions", json={"q": "settings key logs", **any_kind}).json()
    assert QID in [c["id"] for c in found["items"]]
    story = client.get("/v2/game/story", params=any_kind).json()
    assert sum(c["count"] for c in story["chapters"]) == 2
    assert sum(c["count"] for c in client.get("/v2/game/story").json()["chapters"]) == 1


def test_first_pick_holds_the_key_back(client):
    base = start(client)
    body = pick(client, base, 0).json()
    assert body["is_correct"] is True and body["scored"] is False and body["solved"] is False
    assert body["correct_index"] == -1 and body["correct_indices"] == []
    assert body["picked"] == [0] and body["found"] == [0] and body["needed"] == 2
    assert [o["index"] for o in body["outcomes"]] == [0]
    for outcome in (body["outcome"], *body["outcomes"]):
        assert all(not outcome[field] for field in HELD_BACK)
        assert outcome["beats"] and outcome["finding"] and outcome["next_move"]
    assert body["story_line"] == "" and body["rule"] == "" and body["answer_requirements"] == []
    assert body["review"] == {"explanation": "", "feedbacks": []}
    assert body["resolution_flow"]["nodes"] == []
    assert body["correct_streak"] == 0


def test_two_right_picks_score_correct_and_count_once(client):
    base = start(client)
    pick(client, base, 2)
    body = pick(client, base, 0).json()
    assert body["scored"] and body["is_correct"] and body["solved"]
    assert body["correct_indices"] == [0, 2] and body["correct_index"] == 0
    assert len(body["outcomes"]) == 4 and body["outcome"]["consequence"]
    assert body["story_line"] and body["review"]["explanation"]
    assert body["correct_streak"] == 1
    # The same pick again repeats its result and counts nothing.
    again = pick(client, base, 0).json()
    assert again == body
    # A retry of the first pick shows the round as it stands: never unscored again.
    first = pick(client, base, 2).json()
    assert first["scored"] and first["is_correct"] and first["picked"] == [2, 0]
    assert first["answer_index"] == 2 and first["outcome"]["index"] == 2
    assert first["correct_indices"] == [0, 2]


def test_no_new_pick_once_solved(client):
    base = start(client)
    pick(client, base, 0)
    pick(client, base, 2)
    response = pick(client, base, 1)
    assert response.status_code == 409 and response.json()["code"] == "already_answered"
    assert client.get(f"{base}/answers/{QID}").json()["picked"] == [0, 2]


def test_held_question_repeats_a_pick_but_takes_no_new_one(client, rounds):
    base = start(client)
    first = pick(client, base, 0).json()
    cards = DB[collections.GAME_QUESTION]
    for card in cards.docs:
        card["held"] = True
    assert pick(client, base, 0).json() == first
    response = pick(client, base, 2)
    assert response.status_code == 422 and response.json()["code"] == "question_not_playable"


def test_one_wrong_pick_scores_wrong_and_later_picks_score_nothing(client):
    base = start(client)
    pick(client, base, 0)
    scored = pick(client, base, 1).json()
    assert scored["scored"] and not scored["is_correct"] and not scored["solved"]
    assert scored["found"] == [0] and scored["correct_streak"] == 0
    assert scored["outcome"]["misconception"]
    later = pick(client, base, 2).json()
    assert later["picked"] == [0, 1, 2] and later["solved"]
    assert later["is_correct"] is False and later["correct_streak"] == 0
    # The recorded answer is the last pick's result.
    recorded = client.get(f"{base}/answers/{QID}").json()
    assert recorded == later


def test_recorded_answer_before_scoring_is_partial(client):
    base = start(client)
    assert client.get(f"{base}/answers/{QID}").status_code == 404
    first = pick(client, base, 3).json()
    assert first["is_correct"] is False and first["scored"] is False
    assert client.get(f"{base}/answers/{QID}").json() == first


def test_round_state_lists_unscored_picks_apart(client):
    base = start(client)
    pick(client, base, 2)
    state = client.get(base).json()
    assert state["answers"] == []
    assert [p["picked"] for p in state["picks"]] == [[2]]
    assert state["picks"][0]["correct_indices"] == []
    pick(client, base, 0)
    state = client.get(base).json()
    assert state["picks"] == [] and state["answers"][0]["scored"]


def test_out_of_range_and_eliminated_picks(client):
    base = start(client)
    assert pick(client, base, 4).status_code == 422
    fifty = client.post(f"{base}/fifty-fifty", json={"question_id": QID}).json()
    eliminated = fifty["eliminated_indices"]
    assert len(eliminated) == 1 and eliminated[0] in (1, 3)
    response = pick(client, base, eliminated[0])
    assert response.status_code == 422 and response.json()["code"] == "answer_eliminated"


def test_fifty_fifty_is_refused_after_a_pick(client):
    base = start(client)
    pick(client, base, 1)
    response = client.post(f"{base}/fifty-fifty", json={"question_id": QID})
    assert response.status_code == 409 and response.json()["code"] == "already_answered"


def test_concurrent_pick_is_round_changed(rounds):
    """A pick decided on picks that changed meanwhile does not apply."""
    service = AnswerService(GameData(cards=None, rounds=RoundRepository(rounds)))  # type: ignore[arg-type]

    async def run():
        round_id = await service.rounds.create({}, {QID: card_entry(multi_card())})
        doc = await service.rounds.get_for_question(ObjectId(round_id), QID)
        # Another request records a pick between the read and the write.
        await service.rounds.record_pick(ObjectId(round_id), QID, 3, [], completes=False, correct=False)
        from claude_exam.api.game import errors

        with pytest.raises(errors.RoundChanged):
            await service._answer_pick(ObjectId(round_id), QID, 0, doc, doc["questions"][QID])

    asyncio.run(run())


def test_old_round_entry_without_correct_indices_plays_as_single(client, rounds):
    base = start(client)
    round_doc = next(iter(rounds.docs.values()))
    entry = round_doc["questions"][QID]
    entry.pop("correct_indices")
    entry["key"]["correct_indices"] = []
    body = pick(client, base, 0).json()
    assert body["needed"] == 1 and body["scored"] and body["is_correct"]


def test_streak_grants_a_charge_at_the_scoring_pick(client, rounds):
    base = start(client)
    round_doc = next(iter(rounds.docs.values()))
    round_doc["correct_streak"] = STREAK_FOR_CHARGE - 1
    round_doc["fifty_fifty_remaining"] = 1
    first = pick(client, base, 0).json()
    assert first["correct_streak"] == STREAK_FOR_CHARGE - 1
    scored = pick(client, base, 2).json()
    assert scored["fifty_fifty_remaining"] == 2 and scored["correct_streak"] == 0


def test_keywords_give_context_until_the_scoring_pick(client, rounds):
    """The game may ask for the keywords at any time. Before the scoring pick it gets
    only those the card already shows that mark no answer card; the scoring pick opens
    the rest."""
    card = multi_card()
    every = ["support agent", "keep the key", "the key", "secret store", "billing team"]
    card["key"]["highlights"] = every
    DB[collections.GAME_QUESTION] = FakeCollection([card])
    base = start(client)
    url = f"{base}/highlights/{QID}"
    # "the key" marks "Print the key" only, "secret store" not shown before answering
    # and only on its own card, "billing team" nowhere the card shows.
    context = {"question_id": QID, "phrases": ["support agent", "keep the key"], "scope": "context"}
    assert client.get(url).json() == context
    assert not pick(client, base, 2).json()["scored"]
    assert client.get(url).json() == context
    assert pick(client, base, 0).json()["scored"]
    assert client.get(url).json() == {"question_id": QID, "phrases": every, "scope": "full"}
    assert client.get(f"{base}/highlights/{'0' * 24}").json()["code"] == "question_not_in_round"


def test_context_keywords_point_at_no_card():
    public = {
        "question": "The agent retries the call.",
        "briefing": [{"text": "Each retry sends the same request."}],
        "ask": {"text": "Why does the request fail?"},
        "map": {"nodes": [{"label": "Request sent"}], "edges": []},
        "tools": [
            {"text": "Fix the request header", "label": "", "steps": {"nodes": [], "edges": []}},
            {"text": "Retry the request", "label": "", "steps": {"nodes": [{"label": "same request"}]}},
        ],
    }
    phrases = ["same request", "the request", "request sent", "retries the call", "a deny rule"]
    # "same request" is in card 1's steps only; "the request" in both cards; "a deny
    # rule" nowhere shown.
    assert context_phrases(phrases, public) == ["the request", "request sent", "retries the call"]


def test_a_plain_guide_brings_its_own_analogy_as_a_part_of_the_briefing(client):
    """It replaces the briefing's background and analogy, before the goal, in the rounds
    that ask for guides only; the old analogy's payoff has no setup there."""
    card = multi_card()
    card["key"]["analogy"] = "OLD-PAYOFF"
    card["key"]["explainer"] |= {"plain": True, "analogy": "NEW-PICTURE"}
    roles = ("problem", "background", "analogy", "goal")
    card["public"]["briefing"] = [{"role": r, "text": f"OLD-{r}", "entity_ids": []} for r in roles]
    DB[collections.GAME_QUESTION] = FakeCollection([card])
    asks = {"count": 1, "assessment_type": "any"}

    def played(**extra):
        created = client.post("/v2/game/rounds", json={**asks, **extra})
        base = f"/v2/game/rounds/{created.json()['round_id']}"
        pick(client, base, 0)
        scored = pick(client, base, 1).json()
        return [(p["role"], p["text"]) for p in created.json()["items"][0]["briefing"]], created, scored

    briefing, _, scored = played(guide=True)
    assert briefing == [("problem", "OLD-problem"), ("analogy", "NEW-PICTURE"), ("goal", "OLD-goal")]
    assert scored["analogy"] == "" and scored["explainer"]["analogy"] == "NEW-PICTURE"
    briefing, created, scored = played()
    assert [text for _, text in briefing] == [f"OLD-{r}" for r in roles]
    assert "NEW-PICTURE" not in created.text and scored["analogy"] == "OLD-PAYOFF"
