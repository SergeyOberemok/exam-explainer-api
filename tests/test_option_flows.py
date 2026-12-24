"""The steps of each answer (`option_flows.py`): key-free diagrams shown before
answering, gated to describe the steps and never judge them; how they are stored,
cleared, composed and served."""

import copy
import json

import pytest

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import OptionFlows, QuestionDecomposition
from claude_exam.api.core.errors import ApiError
from claude_exam.api.game.schemas import GameCard
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.steps import option_flows
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.switches import OPTIONAL_STAGES
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    _edge,
    _node,
    client_for,
    decomposition_with_plan_mode,
    in_chapter,
    option_flows_reply,
    question,
    reply,
    run_job,
)

pytestmark = pytest.mark.anyio

# Answer B is "plan mode", an entity only it names; answer A is "acceptEdits mode".
DOC = question()
DECOMPOSITION = QuestionDecomposition.model_validate(decomposition_with_plan_mode())


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


def errors(parsed, doc=DOC) -> str:
    return "\n".join(option_flows.option_flows_errors(doc, DECOMPOSITION, parsed))


def relabelled(option=0, node=1, label="The team sets the mode"):
    parsed = option_flows_reply()
    parsed["options"][option]["nodes"][node]["label"] = label
    return parsed


def longer(parsed, option, extra):
    """`option`'s diagram with `extra` more process nodes before its end node."""
    o = parsed["options"][option]
    end = o["nodes"].pop()
    o["edges"].pop()
    last = o["nodes"][-1]["id"]
    for k in range(extra):
        node_id = f"x{k}"
        o["nodes"].append(_node(node_id, "process", f"The team checks step {chr(97 + k)}"))
        o["edges"].append(_edge(last, node_id))
        last = node_id
    o["nodes"].append(end)
    o["edges"].append(_edge(last, end["id"]))
    return parsed


def test_good_answer_steps_pass():
    assert errors(option_flows_reply()) == ""


@pytest.mark.parametrize(
    ("parsed", "fault"),
    [
        ({"options": option_flows_reply()["options"][:1]}, "one item per answer"),
        (relabelled(label="The team sets the mode correctly"), "judges or tells an outcome"),
        (relabelled(node=2, label="Problem solved"), "judges or tells an outcome"),
        (relabelled(node=2, label="This is the best mode"), "judges or tells an outcome"),
        (relabelled(label="The team fixes the edits"), "judges or tells an outcome"),
        (relabelled(label="Unlike option B, edits land"), "answer letter"),
        (relabelled(label="The team waits 45 minutes"), "numbers are not in the question"),
    ],
)
def test_the_gate_names_what_is_wrong(parsed, fault):
    assert fault in errors(parsed)


def test_the_graph_follows_the_flow_checklist():
    parsed = option_flows_reply()
    parsed["options"][0]["edges"].pop()  # n2 becomes a dead end, n3 unreachable
    found = errors(parsed)
    assert "answer A:" in found and "dead end" in found and "not reachable" in found
    question_node = option_flows_reply()
    question_node["options"][1]["nodes"][1]["is_question"] = True
    assert "no question node" in errors(question_node)
    added = option_flows_reply()
    added["options"][0]["edges"][0]["added"] = True
    assert "set every added to false" in errors(added)


def with_check(parsed, option, label="Edit allowed?"):
    """`option`'s diagram as a 4-node check: start, a decision, two ends."""
    o = parsed["options"][option]
    o["nodes"] = [
        _node("n1", "start", "The team starts"),
        _node("n2", "decision", label),
        _node("n3", "end", "Edit applied"),
        _node("n4", "end", "Edit skipped"),
    ]
    o["edges"] = [
        _edge("n1", "n2"),
        _edge("n2", "n3", type="yes"),
        _edge("n2", "n4", type="no"),
    ]
    return parsed


def test_a_decision_is_the_answers_own_check():
    parsed = with_check(with_check(option_flows_reply(), 0), 1, "Plan approved?")
    # No explicit decomposition condition needed, unlike the pre-answer flow.
    assert errors(parsed) == ""


def test_no_single_answer_is_the_only_one_with_a_decision():
    # Equal sizes, so only the lone check is at fault.
    lone = with_check(longer(option_flows_reply(), 1, 1), 0)
    assert "answer A has the only diagram with a decision" in errors(lone)
    # The same rule for every answer: it never needs to know which one is correct.
    other = with_check(longer(option_flows_reply(), 0, 1), 1, "Plan approved?")
    assert "answer B has the only diagram with a decision" in errors(other)


def test_every_answer_is_drawn_at_the_same_level_of_detail():
    too_small = option_flows_reply()
    o = too_small["options"][0]
    o["nodes"] = [_node("n1", "start", "The team starts"), _node("n3", "end", "Mode set")]
    o["edges"] = [_edge("n1", "n3")]
    assert "3 to 7 nodes, got 2" in errors(too_small)
    assert "same level of detail" in errors(longer(option_flows_reply(), 1, 3))
    assert errors(longer(longer(option_flows_reply(), 0, 2), 1, 2)) == ""
    assert "3 to 7 nodes, got 8" in errors(longer(longer(option_flows_reply(), 0, 5), 1, 5))


def test_no_single_answer_is_drawn_longer_than_all_the_others():
    found = errors(longer(option_flows_reply(), 1, 1))
    assert "answer B has the only longest diagram (4 nodes)" in found
    # The same rule for every answer: it never needs to know which one is correct.
    assert "answer A has the only longest" in errors(longer(option_flows_reply(), 0, 1))


def test_a_diagram_quotes_no_number_of_another_answer():
    doc = copy.deepcopy(DOC)
    doc["prompt"]["answers"] = ["Hand off below a confidence of 6", "Hand off below a confidence of 8"]
    assert "numbers are not in the question" in errors(relabelled(option=0, label="Confidence below 8"), doc)
    assert errors(relabelled(option=0, label="Confidence below 6"), doc) == ""


def test_a_verdict_word_the_question_uses_may_be_used():
    doc = copy.deepcopy(DOC)
    doc["prompt"]["question"] = "Which mode is used when a test fails?"
    assert errors(relabelled(label="The test fails"), doc) == ""
    # Its own answer's words too, not another answer's.
    doc = copy.deepcopy(DOC)
    doc["prompt"]["answers"] = ["acceptEdits mode", "plan mode, the best one"]
    assert errors(relabelled(option=1, label="The team picks the best one"), doc) == ""
    assert "judges" in errors(relabelled(option=0, label="The team picks the best one"), doc)


@pytest.mark.parametrize(
    "text",
    [
        "A workshop has a thick, fixed checklist for one kind of job.",
        "A clerk fills out one fixed order form.",
        "The old form has a fixed prep-time box.",
        "A taster marks each dish pass or fail from a checklist.",
        "A pass/fail check runs nightly.",
    ],
)
def test_fixed_before_a_noun_and_a_pass_or_fail_grade_are_not_verdicts(text):
    assert option_flows.verdict_words(text, "") == []


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("The bug is fixed now.", "fixed"),
        ("They fixed it overnight.", "fixed"),
        ("The fix works.", "fix"),
        ("This fixes the leak.", "fixes"),
        ("Some cooks fail every time.", "fail"),
        ("The job failed.", "failed"),
    ],
)
def test_fixed_as_a_verb_and_fail_alone_still_judge(text, word):
    assert option_flows.verdict_words(text, "") == [word]
    # A question that uses the word lets the text use it, "fix" in any form.
    allowed = "the team fixed it, and some runs fail"
    assert option_flows.verdict_words(text, allowed) == []


def test_an_answer_is_drawn_from_its_own_text_only():
    found = errors(relabelled(option=0, label="The team switches to plan mode"))
    assert "answer A" in found and "only another answer mentions" in found
    # Answer B may name what it proposes.
    assert errors(relabelled(option=1, label="The team switches to plan mode")) == ""


def test_an_answer_may_not_point_at_another_answers_entity_by_id():
    # The label passes, but the id would put answer B's part on card A.
    parsed = option_flows_reply()
    parsed["options"][0]["nodes"][1]["entity_ids"] = ["e3"]
    found = errors(parsed)
    assert "answer A node n2 lists entity e3 ('plan mode')" in found
    # Answer B may list its own entity.
    parsed = option_flows_reply()
    parsed["options"][1]["nodes"][1]["entity_ids"] = ["e3"]
    assert errors(parsed) == ""


def test_an_answer_may_not_repeat_another_answers_text():
    doc = copy.deepcopy(DOC)
    doc["prompt"]["answers"] = ["Review every diff by hand", "Run the linter on each pull request"]
    found = errors(relabelled(option=0, label="run the linter on each pull request"), doc)
    assert "repeats what another answer proposes" in found


def test_what_means_nothing_here_is_repaired_in_code():
    parsed = option_flows_reply()
    parsed["options"][0]["nodes"][0]["icon"] = "not-an-icon"
    parsed["options"][1]["nodes"][1]["is_question"] = True
    parsed["options"][1]["edges"][0]["added"] = True
    fixed = option_flows._repaired({"options": json.dumps(parsed["options"])})
    assert fixed["options"][0]["nodes"][0]["icon"] == ""
    assert errors(fixed) == ""


def test_the_warning_says_when_the_correct_answer_stands_out():
    plain = OptionFlows.model_validate(option_flows_reply())
    assert option_flows.option_flows_warnings(plain, [1]) == []
    longest = OptionFlows.model_validate(longer(option_flows_reply(), 1, 2))
    assert "longest" in option_flows.option_flows_warnings(longest, [1])[0]
    assert option_flows.option_flows_warnings(longest, [0]) == []


def test_the_messages_name_no_verdict_and_every_answer():
    system, user = option_flows.messages(key_free(DOC), DECOMPOSITION)
    assert "A. acceptEdits mode" in user and "B. plan mode" in user
    assert "[CORRECT]" not in user and "no feedback" not in user
    assert "never whether that solves the problem" in system


def test_the_step_is_optional_and_reads_the_decomposition_only():
    assert "option_flows" in OPTIONAL_STAGES
    assert STAGES["full"].index("option_flows") == STAGES["full"].index("flow") + 1
    assert STAGES["option_flows"] == ("option_flows", "compose")
    assert batch._NEEDS["option_flows"] == "decompose"


async def done(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(**ica), [q["_id"]], "full")
    return q, mongo, job


async def test_a_full_job_stores_the_steps_and_composes_them_into_the_tools():
    q, mongo, job = await done()
    assert job.failed == 0
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["option_flows_input_key"] and len(record["option_flows"]["options"]) == 2
    assert await is_current("option_flows", Stores.from_db(db), q)
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    steps = card.tools[1].steps
    assert steps.primary == "process_flow" and steps.trigger == "The team starts"
    assert [n.label for n in steps.nodes][-1] == "Mode set for the session"
    # Nothing of the key reaches the public card.
    public = json.dumps(db["game_question"].docs[0]["public"])
    assert "Plan mode blocks edits." not in public and "[CORRECT]" not in public


async def test_a_question_without_answer_steps_is_still_composed():
    _, mongo, job = await done(option_flows=[ApiError("x")])
    assert job.stages_failed == {"option_flows": 1}
    card = GameCard.model_validate(mongo.get_default_database()["game_question"].docs[0]["public"])
    assert all(t.steps.nodes == [] and t.steps.edges == [] for t in card.tools)


async def test_a_rejected_reply_is_sent_back_and_repaired():
    bad = relabelled(label="The team fixes everything")
    _, mongo, job = await done(option_flows=[reply(bad)])
    assert job.failed == 0
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert record["option_flows"]["options"][0]["nodes"][1]["label"] == "The team sets the mode"
    assert record["option_flows_ica"]["attempts"] == 2


async def test_only_a_new_decomposition_clears_the_steps():
    q, mongo, _ = await done()
    client = client_for(mongo, ScriptedIca())

    def record():
        return mongo.get_default_database()["question_decomposition"].docs[0]

    assert client.post(f"/examination/{q['_id']}/flow").status_code == 200
    assert record()["option_flows"] is not None
    assert client.post(f"/examination/{q['_id']}/decompose").status_code == 200
    assert record()["option_flows"] is None and record()["option_flows_input_key"] is None


async def test_the_route_draws_the_steps_of_one_question():
    q, mongo, _ = await done()
    ica = ScriptedIca()
    client = client_for(mongo, ica)
    got = client.post(f"/examination/{q['_id']}/option-flows")
    assert got.status_code == 200 and ica.calls == ["option_flows"]
    assert len(got.json()["option_flows"]["options"]) == 2


async def test_the_route_needs_a_decomposition():
    q = question()
    client = client_for(FakeMongo([q]), ScriptedIca())
    got = client.post(f"/examination/{q['_id']}/option-flows")
    assert got.status_code == 404 and got.json()["code"] == "missing_input"


async def test_the_backfill_asks_nothing_else_and_composes():
    q, mongo, _ = await done()
    db = mongo.get_default_database()
    for record in db["question_decomposition"].docs:
        record.update(option_flows=None, option_flows_ica=None, option_flows_input_key=None)
    ica = ScriptedIca()
    job = await run_job(mongo, ica, [q["_id"]], "option_flows", only_missing=True)
    assert ica.calls == ["option_flows"] and job.failed == 0
    card = GameCard.model_validate(db["game_question"].docs[0]["public"])
    assert card.tools[0].steps.nodes


async def test_options_sent_as_a_string_are_decoded():
    """A model asked to repair its reply tends to encode the list: the content is fine."""
    sent = option_flows_reply()
    encoded = reply({"options": json.dumps(sent["options"])})
    _, mongo, job = await done(option_flows=[encoded])
    assert job.failed == 0
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert len(record["option_flows"]["options"]) == 2 and record["option_flows_ica"]["attempts"] == 1
