"""The briefing (`briefing.py`): the semantic parts a player reads before answering,
built in code from the decomposition, as its own step (stored, cleared, composed, dry
run and backfilled without a model call)."""

import pytest

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.evaluation.preview import DRY_STAGES, run_dry
from claude_exam.api.game.schemas import GameCard
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.draft import Draft
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.steps import briefing
from claude_exam.api.pipeline.steps.briefing import (
    FILL_PARTS,
    MAX_PARTS,
    briefing_warnings,
    names_value,
    parts_from,
    stated_values,
)
from claude_exam.api.pipeline.steps.compose import missing
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.switches import OPTIONAL_STAGES
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    _fact,
    client_for,
    decomposition_reply,
    in_chapter,
    question,
    run_job,
)

pytestmark = pytest.mark.anyio
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


def parts(d, q):
    return parts_from(QuestionDecomposition.model_validate(d), key_free(q))


def _condition(id, text, status="explicit", evidence="x"):
    return {
        "id": id,
        "description": text,
        "condition_type": "state",
        "evaluation": "true_false",
        "source_status": status,
        "evidence": evidence,
    }


def _event(id, name, sequence, status="explicit"):
    return {
        "id": id,
        "name": name,
        "actor_id": None,
        "target_id": None,
        "input_ids": [],
        "output_ids": [],
        "sequence": sequence,
        "source_status": status,
        "evidence": "x" if status == "explicit" else "",
    }


# --- what is chosen -------------------------------------------------------------------


def test_parts_are_built_in_code_from_what_may_be_shown_before_answering():
    q = question()
    d = decomposition_reply()
    d["problem"]["symptoms"] = [_fact("Reviews come too late.")]
    got = parts(d, q)
    assert [p.role for p in got] == ["context", "current_state", "problem", "ask"]
    assert got[0].text == "A team works with an agent."
    # The ask is the question's own, word for word, and it comes last.
    assert got[-1].text == "Which mode?"


def test_parts_name_no_answer_only_entity_and_keep_the_ask_when_cut():
    q = question()
    d = decomposition_reply()
    d["entities"].append(
        {
            "id": "e3",
            "name": "plan mode",
            "type": "object",
            "aliases": [],
            "description": "",
            "source_status": "inferred",
            "evidence": "",
        }
    )
    d["problem"]["symptoms"] = [
        *(_fact(f"Symptom {i} with plan mode.") for i in range(3)),
        *(_fact(f"Symptom {i} as it is.") for i in range(12)),
    ]
    got = parts(d, q)
    # The second problem is one fact more than the usual fill.
    assert len(got) == FILL_PARTS + 2 and got[-1].role == "ask"
    # "plan mode" is what an answer proposes: a part naming it gives that answer away,
    # so it is dropped (not only its entity id).
    assert all("plan mode" not in p.text for p in got)
    assert all("e3" not in p.entity_ids for p in got)


def test_parts_drop_a_repeated_fact_and_keep_the_goal_the_ask_refers_to():
    q = question()
    d = decomposition_reply()
    d["context"]["current_state"] = [
        _fact("Developers contest the posted findings."),
        _fact("Most false positives involve uncovered patterns."),
        _fact("Findings are posted as definitive."),
        _fact("Reviewers skim the long threads."),
        _fact("Teams merge on Fridays."),
        _fact("Nightly builds take hours."),
    ]
    d["problem"]["symptoms"] = [
        # The first current state again, in other words: dropped.
        _fact("Developers contest findings as false positives."),
        _fact("Reviews come too late."),
    ]
    d["context"]["desired_state"] = [_fact("Uncovered cases go to a human reviewer.")]
    got = parts(d, q)
    texts = [p.text for p in got]
    assert "Developers contest findings as false positives." not in texts
    # The first symptom stands as the current state it copies, so there are two problems:
    # one fact more than the usual fill.
    assert len(got) == FILL_PARTS + 2
    # Context, six current states, a symptom and a goal are nine for six places: the
    # symptom (what the question turns on) and the goal (what the ask refers to) keep
    # theirs, and the last current states give way.
    assert [p.role for p in got][-3:] == ["problem", "goal", "ask"]
    assert "Reviews come too late." in texts
    assert "Nightly builds take hours." not in texts


def test_parts_drop_a_fact_spread_over_earlier_parts_but_keep_a_goal_naming_them():
    q = question()
    d = decomposition_reply()
    d["context"]["current_state"] = [
        _fact("Developers contest the posted findings."),
        _fact("Reviews are slow for large modules."),
    ]
    d["problem"]["symptoms"] = [
        # Each half was shown in another part, in other words (and a plural): dropped.
        _fact("Contested findings on large module reviews."),
    ]
    d["context"]["desired_state"] = [_fact("Developers trust findings on large modules.")]
    texts = [p.text for p in parts(d, q)]
    assert "Contested findings on large module reviews." not in texts
    assert "Developers trust findings on large modules." in texts


TRUNCATED = question(
    prompt={
        "question": (
            'A listing agent calls a client tool, "create_listing". Some calls fail '
            'validation in the handler. Each of these responses has "stop_reason" set '
            'to "max_tokens". Which change most directly fixes the cause?'
        ),
        "answers": ["Return a structured error.", "Send the request again with more room."],
        "feedbacks": ["no", "yes"],
        "explanation": "x",
    }
)


def truncated_decomposition():
    """The shape of the question that showed the gap: the decisive observation is an
    explicit condition, the last of many facts."""
    d = decomposition_reply()
    d["context"]["description"] = "A listing agent saves listings through a client tool."
    d["context"]["current_state"] = [
        _fact("create_listing input has a long description field."),
        _fact("The handler logs a validation error."),
        _fact("Users are told saving failed."),
    ]
    d["problem"]["symptoms"] = [_fact("tool_use input misses required fields.")]
    d["problem"]["consequences"] = [_fact("Listings are lost for good.")]
    d["context"]["desired_state"] = [_fact("Every listing arrives complete.")]
    d["conditions"] = [_condition("c1", "Only calls with stop_reason max_tokens fail.")]
    return d


def test_an_explicit_condition_keeps_its_place_however_many_facts_come_before():
    d = truncated_decomposition()
    d["context"]["current_state"] += [
        _fact(f"Fact number {w} holds.") for w in ("one", "two", "three", "four")
    ]
    got = parts(d, TRUNCATED)
    # A condition is one fact more than the usual fill, so it pushes out no current state.
    assert len(got) == FILL_PARTS + 2
    assert "Only calls with stop_reason max_tokens fail." in [p.text for p in got]
    assert briefing_warnings(QuestionDecomposition.model_validate(d), key_free(TRUNCATED)) == []


def test_protected_facts_go_past_the_fill_up_to_the_cap():
    d = truncated_decomposition()
    d["conditions"] += [
        _condition("c2", "Retries reuse the same request settings."),
        _condition("c3", "Descriptions vary a great deal in length."),
        _condition("c4", "Saved listings appear on the website within minutes."),
        _condition("c5", "Every listing passes through one shared handler."),
        _condition("c6", "Listings are reviewed by an editor weekly."),
    ]
    got = parts(d, TRUNCATED)
    assert len(got) == MAX_PARTS
    assert "Only calls with stop_reason max_tokens fail." in [p.text for p in got]


def test_a_condition_that_copies_a_fact_shows_that_fact_in_its_place():
    d = truncated_decomposition()
    first, handler, told = d["context"]["current_state"]
    d["context"]["current_state"] = [
        first,
        *(_fact(f"Fact number {w} holds.") for w in ("one", "two", "three")),
        handler,
        told,
    ]
    # Without the condition, the fill cuts this current state.
    assert handler["text"] not in [p.text for p in parts(d, TRUNCATED)]
    d["conditions"].append(_condition("c2", "Handler logs a validation error."))
    texts = [p.text for p in parts(d, TRUNCATED)]
    assert "The handler logs a validation error." in texts
    assert "Handler logs a validation error." not in texts


def test_a_stated_value_only_an_event_carries_is_shown_through_it():
    d = truncated_decomposition()
    d["conditions"] = []
    d["events"] = [
        _event("ev1", "Agent calls create_listing", 1),
        _event("ev2", "Response ends at max_tokens", 2),
        _event("ev3", "Response ends at stop_reason", None),
    ]
    texts = [p.text for p in parts(d, TRUNCATED)]
    assert "Response ends at max_tokens" in texts
    # An event that names nothing new is no part.
    assert "Agent calls create_listing" not in texts
    # stop_reason is still not shown (no fact names it): the soft check says so.
    warnings = briefing_warnings(QuestionDecomposition.model_validate(d), key_free(TRUNCATED))
    assert warnings == ["briefing does not state 'stop_reason', which the question does"]


def test_a_fact_that_adds_a_stated_value_is_no_repeat():
    q = question(
        prompt={
            "question": "A weekly job extracts catalog fields from 18,000 book descriptions. Which API approach?",
            "answers": ["Batch API", "Streaming"],
            "feedbacks": ["", ""],
            "explanation": "",
        }
    )
    d = decomposition_reply()
    d["context"]["description"] = (
        "A publisher extracts catalog fields from book descriptions in a weekly job."
    )
    d["context"]["current_state"] = [
        _fact("The weekly job extracts catalog fields from 18,000 book descriptions")
    ]
    texts = [p.text for p in parts(d, q)]
    # Most of its words were said, but the number was not.
    assert "The weekly job extracts catalog fields from 18,000 book descriptions" in texts
    # A condition that repeats a shown fact but adds the value keeps its place too.
    d["context"]["current_state"] = [_fact("The weekly job extracts catalog fields from book descriptions")]
    d["conditions"] = [
        _condition("c1", "The weekly job extracts catalog fields from 18,000 book descriptions")
    ]
    texts = [p.text for p in parts(d, q)]
    assert "The weekly job extracts catalog fields from 18,000 book descriptions" in texts
    assert briefing_warnings(QuestionDecomposition.model_validate(d), key_free(q)) == []


PARAGRAPH = (
    "A shop runs an assistant on its website. The first words must appear within two seconds. "
    "Replies must be plain text under 150 words. The catalog changes once a day. The budget is fixed."
)
STEM = (
    "The bill rose sharply. A redesign put the exact timestamp above the catalog summary. "
    "The breakpoint is at the end of the system prompt. Usage data shows almost no cache reads. "
    "Which change cuts the cost?"
)


def _quoted(text, evidence):
    return {**_fact(text), "source_status": "explicit", "evidence": evidence}


def scenario_question():
    """The shape of `...ebf59c`: the paragraph's side conditions outnumber the places, and
    the fact that decides the question is a current state of the stem."""
    q = question(
        kind="developer",
        prompt={
            "question": f"SCENARIO: {PARAGRAPH} QUESTION: {STEM}",
            "answers": ["Move it down.", "Keep entries longer."],
            "feedbacks": ["yes", "no"],
            "explanation": "x",
        },
    )
    d = decomposition_reply()
    d["context"]["description"] = "A web shop assistant."
    d["context"]["current_state"] = [
        _quoted("Shop assistant answers on the website", "runs an assistant on its website"),
        _quoted(
            "Redesign put the exact timestamp above the catalog summary",
            "A redesign put the exact timestamp above the catalog summary",
        ),
        _quoted(
            "Breakpoint sits after the whole system prompt",
            "The breakpoint is at the end of the system prompt",
        ),
    ]
    d["problem"]["symptoms"] = [
        _quoted("Almost no cache reads", "almost no cache reads"),
        _quoted("Monthly bill rose sharply", "The bill rose sharply"),
    ]
    d["context"]["desired_state"] = [_fact("Lower spending")]
    d["conditions"] = [
        _condition(
            "c1",
            "First words appear within two seconds",
            evidence="The first words must appear within two seconds",
        ),
        _condition(
            "c2",
            "Replies stay plain text under 150 words",
            evidence="Replies must be plain text under 150 words",
        ),
        _condition("c3", "Catalog changes once a day", evidence="The catalog changes once a day"),
        _condition("c4", "Budget is fixed", evidence="The budget is fixed"),
    ]
    return d, q


def test_what_the_question_says_comes_before_the_conditions_of_its_paragraph():
    d, q = scenario_question()
    texts = [p.text for p in parts(d, q)]
    assert len(texts) == MAX_PARTS
    assert "Redesign put the exact timestamp above the catalog summary" in texts
    assert "Breakpoint sits after the whole system prompt" in texts
    assert "Monthly bill rose sharply" in texts
    # The paragraph's conditions fill what is left, in their order.
    assert "First words appear within two seconds" in texts
    assert "Budget is fixed" not in texts
    # A paragraph condition that found no place is no warning: most do not matter here.
    assert briefing_warnings(QuestionDecomposition.model_validate(d), key_free(q)) == []


def test_a_condition_of_the_question_itself_comes_before_its_current_states():
    d, q = scenario_question()
    d["context"]["current_state"] += [
        _quoted(f"Stem fact {w} holds", "Usage data shows") for w in ("alpha", "beta", "gamma", "delta")
    ]
    d["conditions"].append(_condition("c5", "Usage data covers the redesign", evidence="Usage data shows"))
    texts = [p.text for p in parts(d, q)]
    assert "Usage data covers the redesign" in texts
    assert "First words appear within two seconds" not in texts


def test_a_problem_that_copies_a_current_state_keeps_that_state():
    d = truncated_decomposition()
    d["conditions"] = []
    logs = _fact("Logs show a newer model than the day before.")
    d["context"]["current_state"] += [
        _fact("Nightly builds take hours."),
        _fact("Teams merge on Fridays."),
        logs,
    ]
    d["problem"]["symptoms"].append(_fact("Logs show a newer model than the day before"))
    texts = [p.text for p in parts(d, TRUNCATED)]
    assert logs["text"] in texts
    assert texts.count("Logs show a newer model than the day before") == 0


def test_a_condition_that_gives_an_answer_away_is_still_dropped():
    d = truncated_decomposition()
    d["entities"].append(
        {
            "id": "e3",
            "name": "structured error",
            "type": "artifact",
            "aliases": [],
            "description": "",
            "source_status": "inferred",
            "evidence": "",
        }
    )
    d["conditions"].append(_condition("c2", "A structured error goes back to the model."))
    texts = [p.text for p in parts(d, TRUNCATED)]
    assert "A structured error goes back to the model." not in texts


def test_a_number_is_named_next_to_a_hyphen_but_not_inside_another_number():
    assert names_value("a 300-ticket regression set", "300")
    assert names_value("a 2,000-line settings file", "2,000")
    assert names_value("due 2026-07-01", "07")
    assert not names_value("3000 rows", "300") and not names_value("300.5 ms", "300")
    assert not names_value("in 12% of runs", "12")
    # A name still may not touch a hyphen.
    assert not names_value("--max-turns", "max")


def test_stated_values_are_names_identifiers_and_numbers_not_code():
    q = question(
        prompt={
            "question": 'Set "paths: [" and --max-turns in settings.json for 12% of "Big Runs".',
            "answers": ["a", "b"],
            "feedbacks": ["", ""],
            "explanation": "",
        }
    )
    assert stated_values(q) == ["big runs", "--max-turns", "settings.json", "12%"]


def _with_paragraph(**kw):
    """A question with a scenario paragraph no chapter claims."""
    return question(
        prompt={
            "question": "SCENARIO: A shop handles 400,000 chats a month. "
            "QUESTION: Two runs differ and temperature 0 gives 400 errors. Which change?",
            "answers": ["a", "b"],
            "feedbacks": ["", ""],
            "explanation": "",
        },
        **kw,
    )


def test_a_developer_paragraph_is_shared_background_its_values_not_required():
    # The developer packs give one paragraph to about seven questions, and have no
    # chapters: only the stem's values are required, as for a chapter's paragraph.
    developer = _with_paragraph(kind="developer")
    assert stated_values(developer) == ["0", "400"]
    view = key_free(developer)
    # The prompts read `shared`, which stays the chapter's: their messages do not change.
    assert (view.shared, view.shared_paragraph) == (False, True)


def test_an_unclaimed_architect_paragraph_still_counts():
    # An architect paragraph no chapter claims is the question's own context.
    assert stated_values(_with_paragraph(kind="architect")) == ["400,000", "0", "400"]
    assert key_free(in_chapter()).shared_paragraph is True


# --- the step -------------------------------------------------------------------------


def test_the_step_is_required_and_comes_right_after_the_decomposition_and_background():
    assert "briefing" not in OPTIONAL_STAGES
    # The background (`background.py`) and the analogy (`analogy.py`, with its payoff)
    # go into the briefing, so they come between. The visual entities (`entities.py`)
    # come first, right after the decomposition.
    assert STAGES["full"].index("background") == STAGES["full"].index("entities") + 1
    assert STAGES["full"].index("briefing") == STAGES["full"].index("analogy_payoff") + 1
    assert STAGES["decompose"][:7] == (
        "decompose",
        "entities",
        "background",
        "background_check",
        "analogy",
        "analogy_payoff",
        "briefing",
    )
    assert STAGES["briefing"] == ("briefing", "compose")
    assert batch._NEEDS["briefing"] == "decompose"
    assert "briefing" in DRY_STAGES


async def done():
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "full")
    return q, mongo, job


async def test_a_full_job_stores_the_briefing_and_composes_it():
    q, mongo, job = await done()
    assert job.failed == 0
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["briefing_input_key"] and record["parts"][-1]["role"] == "ask"
    assert await is_current("briefing", Stores.from_db(db), q)
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert [p.text for p in card.briefing] == [p["text"] for p in record["parts"][:-1]]


async def test_a_new_decomposition_clears_the_briefing_and_compose_needs_it():
    q, mongo, _ = await done()
    client = client_for(mongo, ScriptedIca())

    def record():
        return mongo.get_default_database()["question_decomposition"].docs[0]

    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    assert record()["parts"] == [] and record()["briefing_input_key"] is None
    assert "briefing" in missing(q, None, None, record())


async def test_a_rule_change_outdates_every_briefing_and_the_backfill_asks_nothing(monkeypatch):
    q, mongo, _ = await done()
    db = mongo.get_default_database()
    stores = Stores.from_db(db)
    assert await is_current("briefing", stores, q)
    monkeypatch.setattr(briefing, "CODE_VERSION", "test")
    assert not await is_current("briefing", stores, q)
    ica = ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"]], "briefing", only_missing=True)
    assert ica.calls == [] and job.failed == 0
    assert await is_current("briefing", stores, q)
    assert await is_current("compose", stores, q)


async def test_the_route_builds_the_briefing_of_one_question_without_a_model():
    q, mongo, _ = await done()
    ica = ScriptedIca()
    got = client_for(mongo, ica).post(f"/examination/{q['_id']}/briefing")
    assert got.status_code == 200 and ica.calls == []
    assert got.json()["parts"][-1]["role"] == "ask"


async def test_the_route_needs_a_decomposition():
    q = question()
    got = client_for(FakeMongo([q]), ScriptedIca()).post(f"/examination/{q['_id']}/briefing")
    assert got.status_code == 404 and got.json()["code"] == "missing_input"


async def test_the_backfill_route_starts_a_briefing_job():
    _, mongo, _ = await done()
    db = mongo.get_default_database()
    for record in db["question_decomposition"].docs:
        record.update(parts=[], briefing_input_key=None)
    got = client_for(mongo, ScriptedIca()).post("/examination/briefing/backfill")
    assert got.status_code == 202 and got.json()["total"] == 1
    assert db["question_decomposition"].docs[0]["parts"]


async def test_a_dry_run_builds_the_briefing_and_writes_nothing():
    q, mongo, _ = await done()
    db = mongo.get_default_database()
    stored = db["question_decomposition"].docs[0]
    result = Draft.from_records(q, stored)
    result.parts = []
    steps = [s async for s in run_dry(ScriptedIca(), q, result, None, ["briefing"], MODEL)]
    assert steps[0]["status"] == "ok"
    assert [p.model_dump() for p in result.parts] == stored["parts"]


def test_a_task_goal_and_an_answer_count_are_not_briefing_facts():
    for text in (
        "Choose a change to the evaluation",
        "A routing implementation is chosen",
        "Two actions chosen for the team to take",
        "Platform team takes the right action for this setup",
        "The change is applied in the most appropriate way",
        "Decide what the team should do first",
        "Identify the two findings the review should flag",
        "Identify which two statements about the retry loop are accurate",
        "Determine where the fault lies and the correct diagnosis",
        "Identify the command she should run",
        "Change to make to the eval setup is chosen",
        "A task decomposition strategy chosen for this work",
        "Two controls are chosen to implement",
    ):
        assert briefing.is_task_goal(text), text
    for text in (
        "Every file mentioning the study is identified before citing it",
        "Every response conforms to the schema",
        "Support tickets are routed within five minutes",
        # A state the scenario wants, though it says "selected" or "identify".
        "A cheaper model is selected for simple requests",
        "Identify fraudulent claims within 2 seconds",
        "Determine the refund amount within one minute",
        "The selected region is used for every request",
    ):
        assert not briefing.is_task_goal(text), text
    assert briefing.is_answer_count("Exactly two practices must be selected")
    assert not briefing.is_answer_count("Each order must be charged exactly once")
    assert not briefing.is_answer_count("Parser accepts exactly one review-findings tool call per run")
