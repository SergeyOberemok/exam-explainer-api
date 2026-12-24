"""The background of a question (`background.py`): key-free facts about how the
components the question names work, gated so they never name what an answer proposes or
judge an option; shown in the briefing (`briefing.py`) before the goal."""

import json

import pytest

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import Background, QuestionDecomposition
from claude_exam.api.evaluation.preview import DRY_STAGES
from claude_exam.api.game.schemas import GameCard
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.steps import background, background_check, briefing, compose, decompose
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


# The reference question: a server tool that cannot reach a private site.
STEM = (
    'A hospital pharmacy assistant calls the Messages API with the "web_fetch" server tool '
    "so that Claude can read dosing guideline pages. The guideline site is on the "
    "hospital's private network and has no public address, but the backend runs on that "
    "network. Every fetch of a guideline link returns an error. Which change most directly "
    "fixes the defect?"
)
ANSWERS = [
    "Resend the request with exponential backoff whenever a fetch result contains an error.",
    "Add a system prompt instruction that names the guideline site as a trusted source.",
    'Add the hostname to the "allowed_domains" list of the "web_fetch" tool definition.',
    'Replace "web_fetch" with a client tool that the backend runs to load the page.',
]
DOC = {
    "_id": "6b15763cb370b9ee79e293d1",
    "section": "Applications and Integration",
    "correct_response": ["d"],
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
        _entity("e1", "Pharmacy Assistant"),
        _entity("e2", "web_fetch", aliases=["web_fetch server tool"]),
        _entity("e3", "Guideline Site", type="external_service"),
        _entity("e4", "Backend"),
        # Only answer D names it: what that answer proposes.
        _entity("e5", "Client Tool"),
        # Only answer A names it.
        _entity("e6", "Exponential Backoff", type="concept", aliases=["backoff"]),
    ]
    d["context"]["desired_state"] = [
        {"text": "Claude reads the guideline pages.", "source_status": "inferred", "evidence": ""}
    ]
    d["answer_options"][3]["entity_ids"] = ["e5"]
    return QuestionDecomposition.model_validate(d)


DECOMPOSITION = _decomposition()
GOOD = "Server tools such as web_fetch run on Anthropic's platform, outside the customer's network."


def facts(*texts, ids=("e2",)):
    return {"facts": [{"text": t, "entity_ids": list(ids)} for t in texts]}


def errors(parsed) -> str:
    return "\n".join(background.background_errors(DOC, DECOMPOSITION, parsed))


# --- the gate ----------------------------------------------------------------------------


def test_a_general_fact_about_a_named_component_passes():
    assert errors(facts(GOOD)) == ""


def test_a_plain_word_only_an_answer_uses_passes():
    # "resend" and "request" occur only in answer A, but name no answer-only entity and
    # are no identifier: no rewording avoids such words.
    fact = "Server tools such as web_fetch run on Anthropic's platform, so each request leaves from there."
    assert "only the answers use" not in errors(facts(fact))


def test_no_facts_is_a_valid_reply():
    assert errors({"facts": []}) == ""


@pytest.mark.parametrize(
    ("parsed", "fault"),
    [
        # What answer D proposes, by its entity and by its word.
        (
            facts("A client tool runs in the application, inside its network."),
            "only an answer option mentions",
        ),
        (facts("Exponential backoff spaces out web_fetch calls."), "only an answer option mentions"),
        # A one-word answer-only entity's name, on its own.
        (facts("Backoff spaces out web_fetch calls."), "which only the answers use"),
        (facts("web_fetch only requests hosts listed in allowed_domains."), "which only the answers use"),
        (facts("web_fetch fails on every private site."), "judges or advises"),
        (facts("web_fetch should not be used for private sites."), "judges or advises"),
        (facts("web_fetch reads at most 100 pages per turn."), "number the question does not give"),
        (facts("Unlike answer C, web_fetch runs on Anthropic's platform."), "refers to an answer"),
        (facts(GOOD, ids=("e9",)), "not ENTITIES ids"),
        # An answer-only entity is not one of the scenario's.
        (facts(GOOD, ids=("e5",)), "not ENTITIES ids"),
        (facts(GOOD, ids=()), "lists no entity"),
        (facts(GOOD, "x", "y", "z"), "at most 3 facts"),
        (facts("web_fetch " * 26), "at most 25"),
        (
            facts("The guideline site is on the hospital's private network and has no public address."),
            "repeats the question",
        ),
        (facts(GOOD, GOOD), "repeats an earlier fact"),
        ({"facts": "none"}, "facts"),
    ],
)
def test_the_gate_names_what_is_wrong(parsed, fault):
    assert fault in errors(parsed)


def test_the_messages_carry_no_key_and_only_scenario_entities():
    system, user = background.messages(key_free(DOC), DECOMPOSITION)
    text = system + user
    assert "SENTINEL" not in text and "[CORRECT]" not in text
    entities = json.loads(user.split("ENTITIES:\n", 1)[1])
    assert {e["id"] for e in entities} == {"e1", "e2", "e3", "e4"}
    # The same messages whatever key the record holds.
    assert background.input_key(DOC, DECOMPOSITION) == background.input_key(
        {**DOC, "correct_response": ["a"]}, DECOMPOSITION
    )


def test_the_warning_says_when_the_facts_point_at_the_correct_answer():
    telling = Background.model_validate(facts("Replace web_fetch so that the page can load from inside."))
    assert background.background_warnings(DOC, telling, [3])
    assert background.background_warnings(DOC, Background.model_validate(facts(GOOD)), [3]) == []


# --- the briefing ------------------------------------------------------------------------


def test_the_briefing_shows_the_background_before_the_goal():
    parts = briefing.parts_from(DECOMPOSITION, key_free(DOC), Background.model_validate(facts(GOOD)))
    roles = [p.role for p in parts]
    assert roles[-2:] == ["goal", "ask"] and roles[-3] == "background"
    shown = next(p for p in parts if p.role == "background")
    assert shown.text == GOOD and "e2" in shown.entity_ids
    # The facts of the scenario are all still there.
    without = briefing.parts_from(DECOMPOSITION, key_free(DOC))
    assert [p for p in parts if p.role != "background"] == without


def test_the_briefing_drops_a_background_fact_that_leaks_or_repeats():
    stored = Background.model_validate(facts("A Client Tool loads private pages.", GOOD, GOOD))
    parts = briefing.parts_from(DECOMPOSITION, key_free(DOC), stored)
    assert [p.text for p in parts if p.role == "background"] == [GOOD]


def test_the_briefing_key_changes_only_with_facts():
    q, d = DOC, DECOMPOSITION
    assert briefing.input_key(q, d, Background(facts=[])) == briefing.input_key(q, d)
    assert briefing.input_key(q, d, Background.model_validate(facts(GOOD))) != briefing.input_key(q, d)


def test_the_game_orders_the_background_before_the_goal():
    order = compose.BRIEFING_ORDER
    assert order.index("consequence") < order.index("background") < order.index("goal")


# --- the step ----------------------------------------------------------------------------


def test_the_step_is_optional_and_comes_between_the_decomposition_and_the_briefing():
    assert "background" in OPTIONAL_STAGES
    full = STAGES["full"]
    assert full.index("decompose") < full.index("background") < full.index("briefing")
    assert STAGES["background"] == (
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "briefing",
        "compose",
    )
    assert batch._NEEDS["background"] == "decompose"
    assert "background" in DRY_STAGES
    assert set(decompose.NO_BACKGROUND) == {"background", "background_ica", "background_input_key"}


FACT = "Claude Code reads its permission mode when a session starts."


def _named_decomposition():
    """A decomposition whose entity the chapter's paragraph names ("Claude Code")."""
    d = decomposition_reply()
    d["entities"][0]["name"] = "Claude Code"
    return reply(d)


async def done(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(decompose=[_named_decomposition()], **ica)
    job = await run_job(mongo, ica, [q["_id"]], "full")
    return q, mongo, job, ica


async def test_a_full_job_stores_the_background_and_shows_it_in_the_game_briefing():
    q, mongo, job, ica = await done(background=[reply(facts(FACT, ids=("e1",)))])
    assert job.failed == 0 and "background" in ica.calls
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["background"]["facts"][0]["text"] == FACT and record["background_input_key"]
    assert await is_current("background", Stores.from_db(db), q)
    assert await is_current("briefing", Stores.from_db(db), q)
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert [p.text for p in card.briefing if p.role == "background"] == [FACT]

    # Run again: nothing is missing, so the model is not asked.
    ica.calls.clear()
    again = await run_job(mongo, ica, [q["_id"]], "background", only_missing=True)
    assert ica.calls == [] and again.failed == 0


async def test_a_rejected_reply_is_sent_back_and_a_failed_step_holds_nothing_up():
    bad = reply(facts("A client tool fixes it.", ids=("e1",)))
    # Every repair and every retry of the job gets the same bad reply.
    q, mongo, job, ica = await done(background=[bad] * 9)
    assert job.stages_failed == {"background": 1} and ica.calls.count("background") == 9
    # The briefing and the game document are built without it.
    db = mongo.get_default_database()
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert card.briefing and all(p.role != "background" for p in card.briefing)


async def test_a_new_decomposition_clears_the_background():
    q, mongo, _, _ = await done(background=[reply(facts(FACT, ids=("e1",)))])
    client = client_for(mongo, ScriptedIca(decompose=[_named_decomposition()]))
    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert record["background"] is None and record["background_input_key"] is None


async def test_the_route_writes_the_background_of_one_question():
    q, mongo, _, _ = await done()
    ica = ScriptedIca(background=[reply(facts(FACT, ids=("e1",)))])
    got = client_for(mongo, ica).post(f"/examination/{q['_id']}/background")
    assert got.status_code == 200 and ica.calls == ["background"]
    assert got.json()["background"]["facts"][0]["text"] == FACT


async def test_the_route_needs_a_decomposition():
    q = question()
    got = client_for(FakeMongo([q]), ScriptedIca()).post(f"/examination/{q['_id']}/background")
    assert got.status_code == 404 and got.json()["code"] == "missing_input"


async def test_the_backfill_rebuilds_the_briefing_and_composes():
    q, mongo, _, _ = await done()
    db = mongo.get_default_database()
    ica = ScriptedIca(background=[reply(facts(FACT, ids=("e1",)))])
    for record in db["question_decomposition"].docs:
        record.update(background=None, background_ica=None, background_input_key=None)
    got = client_for(mongo, ica).post("/examination/background/backfill")
    assert got.status_code == 202 and ica.calls == ["background", "background_check", "analogy"]
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert [p.text for p in card.briefing if p.role == "background"] == [FACT]


def test_a_fact_naming_a_short_stems_components_is_no_repeat():
    # Measured on the fact's own words: a short stem whose words the fact mostly names
    # does not refuse it (the shorter text set the bar before).
    stem = "Why can web_fetch not reach the site?"
    fact = "web_fetch runs on Anthropic's servers, so it cannot reach a site on a private network."
    assert not briefing.restates(fact, [stem])
    assert briefing.restates("web_fetch cannot reach the site.", [stem])


# --- the check (`background_check.py`) ----------------------------------------------------

STALE = "When thinking is enabled, a tool_choice that forces a specific tool is not supported."


def test_an_unqualified_version_sensitive_claim_is_dropped_in_code():
    assert background_check.version_fault(STALE).startswith("code:")
    assert background_check.version_fault("Thinking is not compatible with modified temperature settings.")
    # Qualified by model, or no claim of support: kept.
    assert not background_check.version_fault(
        "Some Claude models reject requests that set temperature to a non-default value."
    )
    assert not background_check.version_fault(
        "Temperature controls how random token sampling is; it does not change the context window."
    )
    assert not background_check.version_fault(FACT)
    # A setting current models no longer take, described without a model: dropped.
    assert background_check.version_fault(
        "With thinking type enabled, budget_tokens sets the maximum number of tokens Claude may use."
    )
    assert not background_check.version_fault(
        "On Claude 4.5 and earlier models, budget_tokens sets the maximum thinking tokens."
    )


def test_the_check_sees_the_key_and_the_model_the_question_names():
    doc = in_chapter(section=TAGGABLE)
    doc["prompt"]["question"] = "The service runs on Claude Opus 5.5. " + doc["prompt"]["question"]
    _, user = background_check.messages(doc, Background.model_validate(facts(FACT)))
    assert "OFFICIAL EXPLANATION" in user and "[CORRECT]" in user
    assert "MODEL THE QUESTION NAMES: Claude Opus 5.5" in user
    assert f"1. {FACT}" in user


def test_the_gate_wants_one_verdict_per_fact_and_a_reason_for_each_drop():
    ok = {
        "verdicts": [{"fact": 1, "keep": True, "reason": ""}, {"fact": 2, "keep": False, "reason": "wrong"}]
    }
    assert background_check.check_errors(2, ok) == []
    assert background_check.check_errors(3, ok)
    no_reason = {"verdicts": [{"fact": 1, "keep": False, "reason": " "}]}
    assert "without a reason" in background_check.check_errors(1, no_reason)[0]


def test_the_briefing_reads_only_the_kept_facts_of_a_check_of_the_same_facts():
    stored = facts(FACT, STALE)
    check = {
        "verdicts": [
            {"text": FACT, "keep": True, "reason": ""},
            {"text": STALE, "keep": False, "reason": "code: x"},
        ]
    }
    record = {"background": stored, "background_check": check}
    assert [f.text for f in briefing.read_background(record).facts] == [FACT]
    assert len(briefing.read_background(record, checked=False).facts) == 2
    # A check made of other facts is ignored.
    other = {"background": facts(FACT, "Another fact about the named server."), "background_check": check}
    assert len(briefing.read_background(other).facts) == 2


def test_without_a_check_of_the_same_facts_the_briefing_still_drops_by_the_code_rule():
    # No check yet, a failed one (optional stage), or one of facts rewritten since.
    for record in (
        {"background": facts(FACT, STALE)},
        {"background": facts(FACT, STALE), "background_check": {"verdicts": "malformed"}},
        {
            "background": facts(FACT, STALE),
            "background_check": {"verdicts": [{"text": "An older fact.", "keep": True, "reason": ""}]},
        },
    ):
        assert [f.text for f in briefing.read_background(record).facts] == [FACT]
        assert len(briefing.read_background(record, checked=False).facts) == 2


async def test_a_full_job_drops_the_stale_fact_from_the_game_briefing_without_asking_about_it():
    q, mongo, job, ica = await done(background=[reply(facts(FACT, STALE, ids=("e1",)))])
    assert job.failed == 0 and "background_check" in ica.calls
    # Only the fact the code rule kept was asked about.
    asked = ica.prompts[ica.calls.index("background_check")]
    assert FACT in asked and STALE not in asked.split("FACTS TO CHECK:")[1]
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert [v["keep"] for v in record["background_check"]["verdicts"]] == [True, False]
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert [p.text for p in card.briefing if p.role == "background"] == [FACT]
    assert await is_current("background_check", Stores.from_db(db), q)


async def test_the_model_drops_a_fact_the_explanation_contradicts():
    verdict = {"verdicts": [{"fact": 1, "keep": False, "reason": "the explanation says otherwise"}]}
    q, mongo, job, ica = await done(
        background=[reply(facts(FACT, ids=("e1",)))], background_check=[reply(verdict)]
    )
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["background_check"]["verdicts"][0]["reason"].startswith("model:")
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert [p for p in card.briefing if p.role == "background"] == []
    # The check sees the key: neither its reasons nor the dropped fact reach the game.
    game = json.dumps(db["game_question"].docs[0], default=str)
    assert "the explanation says otherwise" not in game and FACT not in game


def test_a_new_background_clears_its_check():
    assert set(decompose.NO_BACKGROUND_CHECK) == {
        "background_check",
        "background_check_ica",
        "background_check_input_key",
    }
