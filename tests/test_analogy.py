"""The analogy of a question: a key-free everyday picture of its problem in the briefing
(`analogy.py`), stopping before any remedy, and the line that finishes it with the
correct mechanism (`analogy_payoff.py`), which only the answer result carries."""

import json

import pytest

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import Analogy, Background, QuestionDecomposition
from claude_exam.api.evaluation.preview import DRY_STAGES
from claude_exam.api.game.card_service import card_answer_result
from claude_exam.api.game.schemas import GameCard, GameCardKey, GameOutcome, GameReview
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.steps import analogy, analogy_payoff, briefing, compose, decompose
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.switches import OPTIONAL_STAGES
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    client_for,
    decomposition_reply,
    in_chapter,
    question,
    reply,
    run_job,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


# The reference question (6b1c2947…5f333): claude.ai project instructions that a
# Messages API call does not see.
STEM = (
    "A team built a contract-review workflow in a claude.ai project, where project "
    "instructions define tone, required sections, and refusal rules. It then moved the "
    "same user prompt into a backend Messages API call, and the API output no longer "
    "follows those rules. What should the developer do?"
)
ANSWERS = [
    "Add the claude.ai project's URL to the user message in each API request, so that "
    "Claude can look up and apply the instructions stored in that project",
    "Send the project's instructions in the request's system field, then test the API "
    "output against the same set of contract review cases used before",
    "Repeat the user prompt two or three times in each API request, so that Claude gives "
    "the review task more weight",
    "Authenticate the API request with the same account that owns the project",
]
DOC = {
    "_id": "6b1c29475ec63bc1a685f333",
    "kind": "developer",
    "section": "Applications and Integration",
    "correct_response": ["b"],
    "prompt": {
        "question": STEM,
        "answers": ANSWERS,
        "feedbacks": ["SENTINEL-FEEDBACK"] * 4,
        "explanation": "SENTINEL-EXPLANATION",
    },
}


def _entity(id, name, type="system", aliases=()):
    return {
        "id": id,
        "name": name,
        "type": type,
        "aliases": list(aliases),
        "description": name,
        "source_status": "inferred",
        "evidence": "",
    }


def _decomposition() -> QuestionDecomposition:
    d = decomposition_reply(4)
    d["entities"] = [
        _entity("e1", "Team", type="actor"),
        _entity("e2", "claude.ai Project"),
        _entity("e3", "Project Instructions", type="artifact"),
        _entity("e4", "Messages API"),
        _entity("e5", "User Prompt", type="artifact"),
        # Only answer B names it: what that answer proposes.
        _entity("e6", "System Field", type="concept"),
    ]
    d["context"]["desired_state"] = [
        {"text": "The API output follows the rules.", "source_status": "inferred", "evidence": ""}
    ]
    return QuestionDecomposition.model_validate(d)


DECOMPOSITION = _decomposition()
SETUP = (
    "An assistant keeps the house rulebook on their desk. You hire a new assistant at "
    "another office and hand over only the task; the rulebook stays on the old desk."
)
MAPPING = [
    {"element": "rulebook", "entity_id": "e3"},
    {"element": "old desk", "entity_id": "e2"},
    {"element": "new assistant", "entity_id": "e4"},
    {"element": "task", "entity_id": "e5"},
]
PAYOFF = (
    "So the rulebook has to travel with every task: send the project's instructions in "
    "each request's system field."
)


def setup(text=SETUP, mapping=MAPPING):
    return {"setup": text, "mapping": list(mapping)}


def errors(parsed) -> str:
    return "\n".join(analogy.analogy_errors(DOC, DECOMPOSITION, parsed))


# --- the gate ----------------------------------------------------------------------------


def test_an_everyday_setup_that_stops_at_the_problem_passes():
    assert errors(setup()) == ""


def test_no_analogy_is_a_valid_reply():
    assert errors({"setup": "", "mapping": []}) == ""


@pytest.mark.parametrize(
    ("parsed", "fault"),
    [
        # A product term: the setup must stay in everyday words.
        (setup(SETUP + " The Messages API sees nothing else."), "use everyday words only"),
        (setup(SETUP.replace("rulebook stays", "`rulebook` stays")), "identifier"),
        # The remedy is the payoff's, after answering.
        (setup(SETUP + " So you have to send it along."), "resolves the problem"),
        (setup(SETUP + " The new assistant needs to see it."), "resolves the problem"),
        # Even though the stem asks "What should the developer do?".
        (setup(SETUP + " The new assistant should read it."), "resolves the problem"),
        # The mapping: scenario entities only, in the setup's own words.
        (setup(mapping=[{"element": "rulebook", "entity_id": "e9"}]), "not an ENTITIES id"),
        (setup(mapping=[{"element": "rulebook", "entity_id": "e6"}]), "not an ENTITIES id"),
        (setup(mapping=[{"element": "filing cabinet", "entity_id": "e3"}]), "words of the setup"),
        (setup(mapping=[]), "map each everyday element"),
        (setup(mapping=MAPPING * 2), "at most 5 mapping items"),
        (setup(SETUP + " " + "word " * 20), "at most 45"),
        (setup(SETUP + " It has 12 pages."), "number the question does not give"),
        ({"setup": "", "mapping": MAPPING}, "empty mapping"),
        ({"setup": 3}, "setup"),
    ],
)
def test_the_gate_names_what_is_wrong(parsed, fault):
    assert fault in errors(parsed)


def test_an_actor_name_is_an_everyday_word():
    # "Team" is the scenario's actor: an analogy may have a team too.
    assert errors(setup("A team keeps " + SETUP[len("An assistant keeps ") :])) == ""


def test_the_messages_carry_no_key_and_only_scenario_entities():
    system, user = analogy.messages(key_free(DOC), DECOMPOSITION)
    text = system + user
    assert "SENTINEL" not in text and "[CORRECT]" not in text
    entities = json.loads(user.split("ENTITIES:\n", 1)[1].split("\n\n")[0])
    assert {e["id"] for e in entities} == {"e1", "e2", "e3", "e4", "e5"}
    assert analogy.input_key(DOC, DECOMPOSITION) == analogy.input_key(
        {**DOC, "correct_response": ["a"]}, DECOMPOSITION
    )


def test_the_background_facts_are_read_and_in_the_key():
    facts = Background.model_validate(
        {"facts": [{"text": "The Messages API uses only what each request contains.", "entity_ids": ["e4"]}]}
    )
    _, user = analogy.messages(key_free(DOC), DECOMPOSITION, facts)
    assert "HOW THE COMPONENTS WORK:\n- The Messages API uses only" in user
    assert analogy.input_key(DOC, DECOMPOSITION, facts) != analogy.input_key(DOC, DECOMPOSITION)


# --- the payoff --------------------------------------------------------------------------


ANALOGY = Analogy.model_validate(setup())


def payoff_errors(text) -> str:
    return "\n".join(analogy_payoff.payoff_errors(DOC, ANALOGY, {"text": text}))


def test_a_payoff_that_continues_the_picture_passes():
    assert payoff_errors(PAYOFF) == ""


@pytest.mark.parametrize(
    ("text", "fault"),
    [
        ("Send the instructions in the system field.", "reuse at least one element"),
        ("So the rulebook goes along, as answer B says.", "by letter"),
        ("So the rulebook goes along with 5 copies.", "number the question does not give"),
        ("So the rulebook " + "goes " * 40, "at most 32"),
        ("", "write the payoff"),
        ('{"text": "So the rulebook goes along."', "not a JSON object"),
    ],
)
def test_the_payoff_gate_names_what_is_wrong(text, fault):
    assert fault in payoff_errors(text)


def test_the_payoff_reads_the_key_and_what_the_setup_stands_for():
    system, user = analogy_payoff.messages(DOC, DECOMPOSITION, ANALOGY)
    assert "[CORRECT]" in user and SETUP in user
    assert "rulebook -> Project Instructions" in user


async def test_a_payoff_wrapped_in_json_is_unwrapped_without_asking_again():
    wrapped = json.dumps({"text": json.dumps({"text": PAYOFF})})
    ica = ScriptedIca(analogy_payoff=[reply({"text": wrapped})])
    payoff, _ = await analogy_payoff.payoff_item(ica, DOC, DECOMPOSITION, ANALOGY, "m")
    assert payoff.text == PAYOFF and ica.calls == ["analogy_payoff"]


def test_unwrap_leaves_anything_else_as_it_is():
    for parsed in ({"text": PAYOFF}, {"text": "{not json"}, {"text": '{"line": "x"}'}, {"text": None}):
        assert analogy_payoff.unwrap_text(parsed) == parsed


async def test_without_a_setup_the_payoff_is_empty_and_asks_nothing():
    ica = ScriptedIca()
    payoff, meta = await analogy_payoff.payoff_item(ica, DOC, DECOMPOSITION, None, "m")
    assert payoff.text == "" and meta is None and ica.calls == []


# --- the briefing and the game -----------------------------------------------------------


def test_the_briefing_shows_the_analogy_before_the_goal():
    parts = briefing.parts_from(DECOMPOSITION, key_free(DOC), None, ANALOGY)
    roles = [p.role for p in parts]
    assert roles[-3:] == ["analogy", "goal", "ask"]
    shown = parts[-3]
    assert shown.text == SETUP and shown.entity_ids == ["e3", "e2", "e4", "e5"]
    without = briefing.parts_from(DECOMPOSITION, key_free(DOC))
    assert [p for p in parts if p.role != "analogy"] == without


def test_the_briefing_drops_an_analogy_that_leaks():
    leaking = Analogy.model_validate(setup(SETUP + " Nobody fills the system field."))
    parts = briefing.parts_from(DECOMPOSITION, key_free(DOC), None, leaking)
    assert all(p.role != "analogy" for p in parts)


def test_the_briefing_key_changes_only_with_a_setup():
    q, d = DOC, DECOMPOSITION
    empty = Analogy(setup="", mapping=[])
    assert briefing.input_key(q, d, None, empty) == briefing.input_key(q, d)
    assert briefing.input_key(q, d, None, ANALOGY) != briefing.input_key(q, d)


def test_the_game_orders_the_analogy_after_the_background():
    order = compose.BRIEFING_ORDER
    assert order.index("background") < order.index("analogy") < order.index("goal")


def _entry(analogy_text: str) -> dict:
    key = GameCardKey(
        correct=1,
        correct_indices=[1],
        review=GameReview(),
        outcomes=[
            GameOutcome(index=i, verdict="correct" if i == 1 else "incorrect", impact="failure")
            for i in range(4)
        ],
        analogy=analogy_text,
    )
    return {"correct": 1, "correct_indices": [1], "count": 4, "key": key.model_dump()}


def test_the_answer_result_carries_the_payoff():
    round_doc = {"fifty_fifty_remaining": 3, "correct_streak": 0}
    got = card_answer_result("q", 0, _entry(PAYOFF), round_doc)
    assert got.analogy == PAYOFF


def test_a_multi_select_question_holds_the_payoff_back_until_scored():
    entry = _entry(PAYOFF)
    entry["correct_indices"] = [1, 2]
    entry["key"]["correct_indices"] = [1, 2]
    got = card_answer_result("q", 1, entry, {"fifty_fifty_remaining": 3, "correct_streak": 0})
    assert not got.scored and got.analogy == ""


# --- the steps ---------------------------------------------------------------------------


def test_the_steps_are_optional_and_come_between_the_background_and_the_briefing():
    assert {"analogy", "analogy_payoff"} <= OPTIONAL_STAGES
    full = STAGES["full"]
    assert full.index("background") < full.index("analogy") < full.index("analogy_payoff")
    assert full.index("analogy_payoff") < full.index("briefing")
    assert STAGES["analogy"] == ("analogy", "analogy_payoff", "briefing", "compose")
    assert batch._NEEDS["analogy"] == "decompose" and batch._NEEDS["analogy_payoff"] == "analogy"
    assert {"analogy", "analogy_payoff"} <= set(DRY_STAGES)


# A job's question: the chapter paragraph names "Claude Code", the first entity.
JOB_SETUP = (
    "A cook keeps the house recipe card above the stove. A new cook in another kitchen "
    "gets only the order slip; the card stays above the first stove."
)
JOB_PAYOFF = "So the recipe card has to travel with every order slip: plan mode."


def _named_decomposition():
    d = decomposition_reply()
    d["entities"][0]["name"] = "Claude Code"
    return reply(d)


def job_setup():
    return reply({"setup": JOB_SETUP, "mapping": [{"element": "recipe card", "entity_id": "e1"}]})


async def done(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(decompose=[_named_decomposition()], **ica)
    job = await run_job(mongo, ica, [q["_id"]], "full")
    return q, mongo, job, ica


async def test_a_full_job_shows_the_setup_before_and_the_payoff_after_answering():
    q, mongo, job, ica = await done(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    assert job.failed == 0 and {"analogy", "analogy_payoff"} <= set(ica.calls)
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["analogy"]["setup"] == JOB_SETUP and record["analogy_payoff"]["text"] == JOB_PAYOFF
    stores = Stores.from_db(db)
    for stage in ("analogy", "analogy_payoff", "briefing"):
        assert await is_current(stage, stores, q), stage
    game = db["game_question"].docs[0]
    card = GameCard.model_validate(game["public"])
    assert [p.text for p in card.briefing if p.role == "analogy"] == [JOB_SETUP]
    assert game["key"]["analogy"] == JOB_PAYOFF
    assert JOB_PAYOFF not in json.dumps(game["public"])

    ica.calls.clear()
    again = await run_job(mongo, ica, [q["_id"]], "analogy", only_missing=True)
    assert ica.calls == [] and again.failed == 0


async def test_without_an_analogy_the_game_key_is_as_before():
    q, mongo, job, ica = await done()
    assert ica.calls.count("analogy") == 1 and "analogy_payoff" not in ica.calls
    db = mongo.get_default_database()
    assert "analogy" not in db["game_question"].docs[0]["key"]
    assert db["question_decomposition"].docs[0]["analogy_payoff"] == {"text": ""}
    assert await is_current("analogy_payoff", Stores.from_db(db), q)


async def test_a_new_decomposition_clears_the_analogy_and_its_payoff():
    q, mongo, _, _ = await done(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    client = client_for(mongo, ScriptedIca(decompose=[_named_decomposition()]))
    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert record["analogy"] is None and record["analogy_payoff"] is None


async def test_the_route_writes_the_analogy_and_clears_its_payoff():
    q, mongo, _, _ = await done(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    ica = ScriptedIca(analogy=[job_setup()])
    got = client_for(mongo, ica).post(f"/examination/{q['_id']}/analogy")
    assert got.status_code == 200 and ica.calls == ["analogy"]
    assert got.json()["analogy"]["setup"] == JOB_SETUP and got.json()["analogy_payoff"] is None

    ica = ScriptedIca(analogy_payoff=[reply({"text": JOB_PAYOFF})])
    got = client_for(mongo, ica).post(f"/examination/{q['_id']}/analogy-payoff")
    assert got.status_code == 200 and got.json()["analogy_payoff"]["text"] == JOB_PAYOFF


async def test_no_payoff_is_served_when_the_briefing_does_not_show_its_setup():
    # The briefing dropped the setup (a leak): the payoff would finish an unseen picture.
    q, mongo, _, _ = await done(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    record["parts"] = [p for p in record["parts"] if p["role"] != "analogy"]
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "compose")
    assert job.failed == 0
    assert "analogy" not in db["game_question"].docs[0]["key"]


async def test_no_payoff_is_served_for_a_setup_newer_than_the_briefing():
    # A new analogy and payoff, then compose alone: the briefing still shows the old setup.
    q, mongo, _, _ = await done(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    newer = "A baker keeps the shop's rules on a board. A second bakery gets only the order."
    ica = ScriptedIca(
        analogy=[reply({"setup": newer, "mapping": [{"element": "rules", "entity_id": "e1"}]})],
        analogy_payoff=[reply({"text": "So the rules have to go with every order."})],
    )
    client = client_for(mongo, ica)
    assert client.post(f"/examination/{q['_id']}/analogy").status_code == 200
    assert client.post(f"/examination/{q['_id']}/analogy-payoff").status_code == 200
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "compose")
    assert job.failed == 0
    game = mongo.get_default_database()["game_question"].docs[0]
    assert [p["text"] for p in game["public"]["briefing"] if p["role"] == "analogy"] == [JOB_SETUP]
    assert "analogy" not in game["key"]


async def test_the_routes_need_a_decomposition_and_the_payoff_an_analogy():
    q = question()
    client = client_for(FakeMongo([q]), ScriptedIca())
    for path in ("analogy", "analogy-payoff"):
        got = client.post(f"/examination/{q['_id']}/{path}")
        assert got.status_code == 404 and got.json()["code"] == "missing_input"


async def test_the_backfill_writes_the_analogy_and_composes():
    q, mongo, _, _ = await done()
    db = mongo.get_default_database()
    for record in db["question_decomposition"].docs:
        record.update({**decompose.NO_ANALOGY, **decompose.NO_ANALOGY_PAYOFF})
    ica = ScriptedIca(analogy=[job_setup()], analogy_payoff=[reply({"text": JOB_PAYOFF})])
    got = client_for(mongo, ica).post("/examination/analogy/backfill")
    assert got.status_code == 202 and ica.calls == ["analogy", "analogy_payoff"]
    game = db["game_question"].docs[0]
    assert [p["text"] for p in game["public"]["briefing"] if p["role"] == "analogy"] == [JOB_SETUP]
    assert game["key"]["analogy"] == JOB_PAYOFF
