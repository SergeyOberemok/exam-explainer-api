"""The explainer of a question (`pipeline/explainer.py`): its gate, its record, its job,
and which game models carry it."""

import copy
import json

import pytest

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.types import ChatReply
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.step import StepCall
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.pipeline.steps import explainer
from claude_exam.api.pipeline.stores import Stores
from test_jobs import FakeMongo

DOC = {
    "_id": "6b1e884307f8c470f7a60001",
    "kind": "developer",
    "correct_response": ["b"],
    "prompt": {
        "question": (
            "SCENARIO: Three teams share a booking assistant that resends the whole history on each turn. "
            "QUESTION: Input cost grows with every turn. What should the team do?"
        ),
        "answers": [
            "Drop the oldest turns from each request",
            "Cache the repeated prefix of each request",
            "Lower max_tokens",
        ],
        "feedbacks": ["Loses information.", "Right.", "Only limits the reply."],
        "explanation": "A cache read costs 10% of the input price.",
    },
}
TAGS = {"tempting": [2], "distractors": [{"misconception": "Old turns never matter."}, None, None]}
CASE = {
    "text_hash": text_hash(DOC),
    "cause": "The start of each request is processed again.",
    "fixed": "The start is read from the cache.",
    "if_wrong": [
        {"index": 0, "then": "The assistant forgets."},
        {"index": 2, "then": "Replies are cut short."},
    ],
}
REPLY = {
    "fact": "The API can store the start of a request and read it again at a lower price.",
    "tests": ["Does the repeated history cost less?", "Can the assistant still read every turn?"],
    "options": [
        {
            "answer": "A",
            "results": [
                {"passes": True, "result": "Fewer tokens sent"},
                {"passes": False, "result": "First turns are gone"},
            ],
        },
        {
            "answer": "B",
            "results": [
                {"passes": True, "result": "Read from the cache"},
                {"passes": True, "result": "Nothing is removed"},
            ],
        },
        {
            "answer": "C",
            "results": [
                {"passes": False, "result": "Only the reply is shorter"},
                {"passes": True, "result": "Nothing is removed"},
            ],
        },
    ],
    "trap": {
        "answer": "A",
        "shared": "Both make requests cheaper.",
        "difference": "Only caching keeps every turn.",
    },
    "terms": [{"term": "max_tokens", "meaning": "The upper limit for the length of the reply."}],
    "ignore": ["Three teams share the assistant."],
    "rule": "When requests repeat the same long start, cache that start.",
}


def errors(change=None, **changes) -> str:
    reply = {**copy.deepcopy(REPLY), **changes}
    if change:
        change(reply)
    return "\n".join(explainer.explainer_errors(DOC, TAGS, reply))


def test_a_good_explainer_passes_and_the_fact_terms_and_ignore_may_be_empty():
    assert errors() == ""
    assert errors(fact="", terms=[], ignore=[]) == ""


def _result(option, test, passes):
    def change(reply):
        reply["options"][option]["results"][test]["passes"] = passes

    return change


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_result(1, 0, False), "the correct answer B fails test 1"),
        (_result(0, 1, True), "the wrong answer A passes every test"),
        (lambda r: r["options"].pop(), "one item per answer"),
        (lambda r: r["options"][0]["results"].pop(), "one result per test (2), got 1"),
        (lambda r: r.update(tests=[]), "1 to 4 tests"),
        (lambda r: r.update(tests=["It costs less", REPLY["tests"][1]]), "must be a yes/no question"),
        (
            lambda r: r.update(tests=["How much does the history cost?", REPLY["tests"][1]]),
            "must be a yes/no question",
        ),
        (lambda r: r["options"][2]["results"][1].update(result="Not needed here"), "is no pass"),
        (lambda r: r["options"][2]["results"][1].update(result="Works, but replies are cut"), "is no pass"),
        (
            lambda r: r["trap"].update(difference="The regex features in B are not supported here."),
            "by letter",
        ),
        (lambda r: r["trap"].update(difference="A commits the file to the repository."), "by letter"),
        (lambda r: r.update(rule='When a start repeats, cache the \\"same\\" start.'), "backslash"),
        (lambda r: r.update(rule="word " * 60), "at most 30"),
        (lambda r: r.update(rule=""), "rule is empty"),
        (lambda r: r.update(fact="ignored duplicate"), "fact is no full sentence"),
        (lambda r: r.update(rule="When a start repeats, do what option B does."), "by letter"),
        (lambda r: r.update(rule="When a start repeats, save 90% by caching it."), "number"),
        (lambda r: r.update(terms=[{"term": "webhook", "meaning": "A call back."}]), "neither the question"),
        (lambda r: r["trap"].update(answer="B"), "TRAP CANDIDATES (A, C)"),
    ],
)
def test_the_gate_names_what_is_wrong(change, expected):
    assert expected in errors(change)


def test_a_test_every_answer_passes_is_refused():
    def change(reply):
        reply["tests"].append("Does the assistant still reply?")
        for option in reply["options"]:
            option["results"].append({"passes": True, "result": "It replies"})

    assert "test 3" in errors(change) and "passed by every answer" in errors(change)


def test_two_tests_with_the_same_verdicts_are_one():
    def change(reply):
        reply["tests"].append("Does it keep all of the history?")
        for option in reply["options"]:
            option["results"].append(copy.deepcopy(option["results"][1]))

    assert "test 3 gives the same verdicts as test 2" in errors(change)


def test_there_is_nothing_to_ignore_without_a_scenario():
    doc = copy.deepcopy(DOC)
    doc["prompt"]["question"] = "Input cost grows. What should the three teams do about each turn?"
    assert "ignore must be []" in "\n".join(explainer.explainer_errors(doc, TAGS, REPLY))
    assert explainer.explainer_errors(doc, TAGS, {**REPLY, "ignore": []}) == []


def test_a_count_the_source_writes_as_a_word_is_no_invented_number():
    assert errors(rule="When 3 teams repeat the same start, cache it.") == ""
    assert "number" in errors(rule="When 4 teams repeat the same start, cache it.")


def test_the_nearest_wording_is_a_trap_candidate_the_tags_do_not_name():
    # C is tagged; A differs from the correct answer in a few words only.
    assert explainer.trap_candidates(DOC, TAGS) == [0, 2]
    assert explainer.trap_candidates(DOC, None) == [0]


def test_the_prompt_carries_the_key_the_case_and_the_misconceptions():
    system, user = explainer.messages(DOC, TAGS, CASE)
    assert "{{" not in system
    assert "[CORRECT]" in user and "after C: Replies are cut short." in user
    assert "A: Old turns never matter." in user and user.endswith("TRAP CANDIDATES: A, C")
    with pytest.raises(NotProcessable):
        explainer.messages({**DOC, "correct_response": []}, TAGS, CASE)


def test_the_key_needs_a_case_written_for_this_text():
    key = explainer.input_key(DOC, TAGS, CASE)
    assert key and key != explainer.input_key(DOC, TAGS, {**CASE, "cause": "Something else."})
    assert explainer.input_key(DOC, TAGS, None) is None
    assert explainer.input_key(DOC, TAGS, {**CASE, "text_hash": "old"}) is None


class _Llm:
    def __init__(self):
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return ChatReply(
            text=json.dumps(REPLY),
            model_id="m",
            finish_reason="stop",
            stopped_early=False,
            total_tokens=5,
        )


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_step_stores_a_current_record_and_refuses_without_a_case():
    assert STAGES["explainer"] == ("explainer", "compose") and "explainer" not in STAGES["full"]
    stores = Stores.from_db(FakeMongo([DOC]).get_default_database())
    call = StepCall(_Llm(), stores, DOC, "claude-sonnet-5-5")
    with pytest.raises(MissingInput):
        await STEPS["explainer"].run(call)
    await stores.case.upsert(str(DOC["_id"]), CASE)
    await stores.objectives.upsert(str(DOC["_id"]), TAGS)
    stored = await STEPS["explainer"].run(call)
    assert [o.index for o in stored.options] == [0, 1, 2] and stored.trap.index == 0
    assert await is_current("explainer", stores, DOC)


def test_only_a_scored_answer_result_carries_the_explainer():
    """It holds the answer key: of all the game's models only the key and the answer
    result have it, and the card (sent before answering) does not."""
    from pydantic import BaseModel

    from claude_exam.api.game import schemas as game

    models = [m for m in vars(game).values() if isinstance(m, type) and issubclass(m, BaseModel)]
    assert {m.__name__ for m in models if "explainer" in m.model_fields} == {
        "GameCardKey",
        "GameCardAnswerResult",
    }
