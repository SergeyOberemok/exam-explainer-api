"""The explainer of a question (`pipeline/explainer.py`): its gate, its record, its job,
and which game models carry it."""

import copy
import json
from datetime import date

import pytest

from claude_exam.api.catalogs import feature_facts
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.errors import ReplyRejected
from claude_exam.api.llm.types import ChatReply
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.schemas.explainer import ExplainerReply, GradeReply
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.step import StepCall
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.pipeline.steps import explainer, grade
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
    "problem": "Three teams have a chat assistant whose long talks cost more and more. The "
    "goal: pay less, while it still knows the whole talk.",
    "fact": "The app sends all messages again each time.\n"
    "- Caching: an unchanged opening is stored and read back at a lower price.\n"
    "- max_tokens: limits only the reply.",
    "analogy": "You tell a friend the whole story again before every new sentence.",
    "tests": ["Does the repeated history cost less?", "Can the assistant still read every turn?"],
    "options": [
        {
            "answer": "A",
            "results": [
                {"passes": True, "result": "Fewer tokens sent"},
                {"passes": False, "result": "First turns are gone"},
            ],
            "why": "Each call gets smaller, but the assistant forgets what was said first.",
        },
        {
            "answer": "B",
            "results": [
                {"passes": True, "result": "Read from the cache"},
                {"passes": True, "result": "Nothing is removed"},
            ],
            "why": "The part that stays the same is stored and read back at a lower price.",
        },
        {
            "answer": "C",
            "results": [
                {"passes": False, "result": "Only the reply is shorter"},
                {"passes": True, "result": "Nothing is removed"},
            ],
            "why": "Replies get shorter, while the part that grows is what the app sends.",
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


def test_a_good_explainer_passes_and_the_terms_and_ignore_may_be_empty():
    assert errors() == ""
    assert errors(terms=[], ignore=[]) == ""
    assert "fact is empty" in errors(fact="") and "problem is empty" in errors(problem="")


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"problem": "Three teams share a booking assistant that resends the whole history on each turn."},
            "problem copies the question or an answer",
        ),
        ({"fact": "Three teams have a chat assistant whose long talks cost more."}, "fact repeats problem"),
        ({"fact": "The team should store the unchanged opening and read it back."}, "fact advises"),
        (
            {"problem": "Storing the unchanged opening is the best option for a long talk."},
            "advises or judges",
        ),
        (
            {"fact": "Setting a temperature is not supported together with a stored opening."},
            "name the models",
        ),
        ({"problem": "word " * 80}, "at most 40"),
        ({"fact": "word " * 130}, "at most 75"),
        ({"analogy": "word " * 50}, "at most 30"),
        ({"analogy": ""}, "analogy is empty"),
        ({"fact": "The app sends all messages again. Caching stores an opening."}, "fact is no list"),
        ({"fact": "All is sent.\n- Caching: stored.\n- Limit: shorter.\nMore text."}, "each line starts"),
        ({"fact": "All is sent.\n- `cache`: stored.\n- Limit: shorter replies."}, "code marks"),
        ({"analogy": "A clerk reads max_tokens aloud before every new sentence."}, "technical name"),
        ({"analogy": "You retell the whole story, so you have to write it down once."}, "shows a way out"),
    ],
)
def test_the_texts_read_before_answering_explain_and_do_not_repeat_or_judge(changes, expected):
    assert expected in errors(**changes)


def test_naming_what_a_setting_does_is_no_copy_and_a_need_no_advice():
    doc = copy.deepcopy(DOC)
    doc["prompt"]["answers"][2] = "Add user-invocable: false so the skill is hidden from the command menu"
    named = "Two can start a skill.\n- user-invocable: false: hides the skill from the command menu, not "
    named += "from Claude.\n- CLAUDE.md: notes Claude reads."
    told = {**REPLY, "fact": named, "problem": "Only a developer should start the release of this team."}
    assert explainer.reading_errors(doc, ExplainerReply.model_validate(told)) == []


def test_the_documentation_facts_of_what_a_question_names_are_in_its_prompt_and_key(monkeypatch):
    doc = copy.deepcopy(DOC)
    doc["prompt"]["answers"][2] = "Add context: fork to the skill"
    assert "context: fork in a skill's frontmatter runs" not in explainer.messages(DOC, TAGS, CASE)[1]
    assert "context: fork in a skill's frontmatter runs" in explainer.messages(doc, TAGS, CASE)[1]
    texts = grade.Texts("P", "F", "A", ("W",) * 3)
    assert "context: fork in a skill's frontmatter runs" in grade.messages(doc, texts)[1]
    case = {**CASE, "text_hash": text_hash(doc)}
    before = explainer.input_key(doc, TAGS, case), explainer.input_key(DOC, TAGS, CASE)
    changed = [
        f._replace(facts=("New.",)) if "context: fork" in f.names else f for f in feature_facts.features()
    ]
    monkeypatch.setattr(feature_facts, "features", lambda: tuple(changed))
    assert explainer.input_key(doc, TAGS, case) != before[0]
    assert explainer.input_key(DOC, TAGS, CASE) == before[1]


def test_a_documentation_fact_has_a_page_and_is_found_by_whole_names():
    stored = json.loads(feature_facts._FILE.read_text(encoding="utf-8"))
    assert date.fromisoformat(stored["checked"])
    names = [n for f in feature_facts.features() for n in f.names]
    assert len(names) == len(set(names))
    for feature in feature_facts.features():
        assert feature.facts and feature.source.startswith(
            (
                "https://code.claude.com/docs/en/",
                "https://platform.claude.com/docs/en/",
                "https://www.anthropic.com/engineering/",
                "https://www.anthropic.com/news/contextual-retrieval",
                "https://modelcontextprotocol.io/specification/",
                "https://modelcontextprotocol.io/docs/",
            )
        )
    assert feature_facts.facts_for("A skillful team reviews its hooked rugs.") == []
    assert feature_facts.facts_for("See pos/CLAUDE.md.") == feature_facts.facts_for("`CLAUDE.md`")
    assert feature_facts.facts_for("$ARGUMENTS")


def test_a_why_says_more_than_its_answer():
    def change(reply):
        reply["options"][1]["why"] = "It will cache the repeated prefix of each request."

    assert "options B why only repeats the answer" in errors(change)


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
        (lambda r: r.update(rule="word " * 80), "at most 50"),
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


def test_each_question_is_offered_its_own_settings_for_the_comparison():
    offered = [explainer.settings_for({"_id": n}) for n in range(200)]
    assert offered == [explainer.settings_for({"_id": n}) for n in range(200)]
    assert all(len(set(o)) == explainer.SETTINGS_OFFERED for o in offered)
    assert {s for o in offered for s in o} == set(explainer.SETTINGS)
    listed = "SETTINGS FOR THE ANALOGY: " + "; ".join(explainer.settings_for(DOC))
    assert listed in explainer.messages(DOC, TAGS, CASE)[1]


def test_the_prompt_carries_the_key_the_case_and_the_misconceptions():
    system, user = explainer.messages(DOC, TAGS, CASE)
    assert "{{" not in system
    assert "[CORRECT]" in user and "after C: Replies are cut short." in user
    assert "A: Old turns never matter." in user and user.endswith("TRAP CANDIDATES: A, C")
    assert "CHECKED BACKGROUND" not in user
    assert "- A cache expires." in explainer.messages(DOC, TAGS, CASE, ["A cache expires."])[1]
    with pytest.raises(NotProcessable):
        explainer.messages({**DOC, "correct_response": []}, TAGS, CASE)


def test_the_key_needs_a_case_written_for_this_text():
    key = explainer.input_key(DOC, TAGS, CASE)
    assert key and key != explainer.input_key(DOC, TAGS, {**CASE, "cause": "Something else."})
    assert key != explainer.input_key(DOC, TAGS, CASE, ["A cache expires."])
    assert explainer.input_key(DOC, TAGS, None) is None
    assert explainer.input_key(DOC, TAGS, {**CASE, "text_hash": "old"}) is None


def graded(**failed) -> dict:
    """A grader's reply in which only the checks named in `failed` fail."""
    return {
        "verdicts": [
            {"check": c, "passes": c not in failed, "reason": failed.get(c, "")} for c in grade.CHECKS
        ]
    }


class _Llm:
    """Answers the writer with `REPLY` and the grader with `grades`, the last one again
    when they run out."""

    def __init__(self, *grades):
        self.requests = []
        self.grades = list(grades) or [graded()]

    def asked(self, schema):
        return [r for r in self.requests if r.schema is schema]

    async def complete(self, request):
        self.requests.append(request)
        reply = REPLY
        if request.schema is GradeReply:
            reply = self.grades[min(len(self.asked(GradeReply)), len(self.grades)) - 1]
        return ChatReply(
            text=json.dumps(reply),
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
    call = await _ready(_Llm())
    stores = call.stores
    stored = await STEPS["explainer"].run(call)
    assert [o.index for o in stored.options] == [0, 1, 2] and stored.trap.index == 0
    assert await is_current("explainer", stores, DOC)
    assert stored.options[1].why and stored.problem == REPLY["problem"]
    assert stored.grade.passed and await is_current("grade", stores, DOC)


async def _ready(llm) -> StepCall:
    """A call for the question with its case and tags stored."""
    stores = Stores.from_db(FakeMongo([DOC]).get_default_database())
    await stores.case.upsert(str(DOC["_id"]), CASE)
    await stores.objectives.upsert(str(DOC["_id"]), TAGS)
    return StepCall(llm, stores, DOC, "claude-sonnet-5-5")


@pytest.mark.anyio
async def test_a_failed_grade_sends_the_text_back_once_with_the_reasons():
    call = await _ready(_Llm(graded(need_why="'read it back' gives no reason"), graded()))
    stored = await STEPS["explainer"].run(call)
    assert stored.grade.passed
    first, second = call.llm.asked(ExplainerReply)
    assert "gives no reason" in second.user and "gives no reason" not in first.user


@pytest.mark.anyio
async def test_a_weak_text_is_stored_as_not_passed():
    call = await _ready(_Llm(graded(need_why="no reason", fair="one side"), graded(need_why="no reason")))
    stored = await STEPS["explainer"].run(call)
    assert not stored.grade.passed and grade.faults(stored.grade) == ["need_why: no reason"]
    assert len(call.llm.asked(ExplainerReply)) == 1 + explainer.MAX_REWRITES


@pytest.mark.anyio
@pytest.mark.parametrize("check", sorted(grade.BLOCKING))
async def test_a_false_or_revealing_text_is_never_stored(check):
    call = await _ready(_Llm())
    await STEPS["explainer"].run(call)
    before = await call.stores.explainer.get(call.question_id)
    bad = call._replace(llm=_Llm(graded(**{check: "it is not so"})))
    with pytest.raises(ReplyRejected) as failed:
        await STEPS["explainer"].run(bad)
    assert "it is not so" in failed.value.detail and not failed.value.retryable
    assert await call.stores.explainer.get(call.question_id) == before
    # An acceptable first text is kept when the rewrite turns out worse.
    mixed = call._replace(llm=_Llm(graded(fair="one side"), graded(**{check: "it is not so"})))
    stored = await STEPS["explainer"].run(mixed)
    assert grade.faults(stored.grade) == ["fair: one side"]


@pytest.mark.anyio
async def test_the_grade_step_judges_a_stored_text_again_and_rewrites_nothing():
    call = await _ready(_Llm())
    with pytest.raises(MissingInput):
        await STEPS["grade"].run(call)
    written = await STEPS["explainer"].run(call)
    assert written.analogy == REPLY["analogy"]
    # One from before the analogy was a field of its own is written again, not graded.
    old = {**await call.stores.explainer.get(call.question_id), "analogy": ""}
    assert grade.input_key(DOC, old) is None
    again = call._replace(llm=_Llm(graded(problem_plain="jargon")))
    stored = await STEPS["grade"].run(again)
    assert stored.problem == written.problem and not stored.grade.passed
    assert again.llm.asked(ExplainerReply) == []


def test_a_grade_has_one_verdict_per_check_and_a_reason_for_each_failure():
    assert grade.grade_errors(graded()) == []
    assert "one verdict per check" in grade.grade_errors({"verdicts": graded()["verdicts"][1:]})[0]
    assert grade.grade_errors(graded(fair="")) == ["fair fails without a reason"]
    system, user = grade.messages(DOC, grade.Texts("P-TEXT", "F-TEXT", "A-TEXT", ("W-A", "W-B", "W-C")))
    assert "{{" not in system and "[CORRECT]" in user and "B. W-B" in user
    assert "ANALOGY:\nA-TEXT" in user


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
