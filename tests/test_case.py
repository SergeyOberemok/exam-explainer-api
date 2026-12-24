"""The case of a question (`pipeline/case.py`): its gate, its record and its job."""

import copy

import pytest

from claude_exam.api.llm.types import ChatReply
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.stages import STAGES, is_current
from claude_exam.api.pipeline.step import StepCall
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.pipeline.steps import case
from claude_exam.api.pipeline.stores import Stores
from test_jobs import Coll, FakeMongo  # noqa: F401  (the shared in-memory database)

DOC = {
    "_id": "6b1e884307f8c470f7a60001",
    "kind": "developer",
    "correct_response": ["b"],
    "prompt": {
        "question": (
            "SCENARIO: Northgate Travel's booking assistant resends the whole history on each turn. "
            "Conversations run 30 turns. QUESTION: Input cost grows with every turn. What should the team do?"
        ),
        "answers": ["Drop the oldest turns", "Cache the repeated prefix", "Lower max_tokens"],
        "feedbacks": ["", "", ""],
        "explanation": "A cache read costs 10% of the input price.",
    },
}
REPLY = {
    "starts_from": "An assistant already resends the whole conversation on each turn.",
    "symptom": "Input cost grows with every turn of a conversation.",
    "cause": "The unchanged start of each request is processed again at full price.",
    "fixed": "The repeated start of the conversation is read from the prompt cache.",
    "leaves_open": "After a longer pause the cached start has expired and is paid for again.",
    "if_wrong": [
        {"answer": "A", "then": "The assistant forgets what the user said at the start."},
        {"answer": "C", "then": "Replies are cut short while the input cost stays the same."},
    ],
}


def errors(**changes) -> str:
    return "\n".join(case.case_errors(DOC, {**copy.deepcopy(REPLY), **changes}))


def test_a_good_case_passes_and_nothing_may_follow_from_a_fix():
    assert errors() == ""
    assert errors(leaves_open="") == ""


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"symptom": "Costs grow."}, "write one full sentence"),
        ({"cause": "word " * 40}, "at most 32"),
        ({"fixed": "The team does what answer B says about the prefix."}, "by letter"),
        ({"fixed": "The start of the conversation is read at 90% less than before."}, "number"),
        ({"symptom": "Northgate sees its input cost grow with every turn."}, "own setting (Northgate)"),
        ({"if_wrong": REPLY["if_wrong"][:1]}, "exactly one item"),
        (
            {"if_wrong": [*REPLY["if_wrong"], {"answer": "B", "then": "The cost drops on each turn."}]},
            "exactly one item",
        ),
        ({"leaves_open": REPLY["symptom"]}, "must differ"),
    ],
)
def test_the_gate_names_what_is_wrong(changes, expected):
    assert expected in errors(**changes)


def test_a_number_of_the_explanation_is_not_invented():
    assert errors(fixed="The repeated start is read at 10% of the input price.") == ""


@pytest.mark.parametrize(
    ("paragraph", "names"),
    [
        ("Swiftway Travel's booking assistant helps customers.", ["Swiftway"]),
        ("Threadwell, a community forum platform, uses Claude to classify posts.", ["Threadwell"]),
        ("The data engineering team at Rowan Analytics uses Claude Code to write jobs.", ["Rowan"]),
        ("Claude Code runs in a pipeline.", []),
    ],
)
def test_setting_names(paragraph, names):
    doc = {"prompt": {"question": f"SCENARIO: {paragraph} QUESTION: What now?"}}
    assert case.setting_names(doc) == names


def test_the_prompt_lists_the_wrong_answers_and_a_question_without_a_key_is_refused():
    _system, user = case.messages(DOC)
    assert user.endswith("A, C") and "[CORRECT]" in user
    broken = {**DOC, "correct_response": []}
    with pytest.raises(NotProcessable):
        case.messages(broken)
    assert case.input_key(broken) is None


class Llm:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), 0

    async def complete(self, request):
        import json

        self.asked += 1
        return ChatReply(
            text=json.dumps(self.replies.pop(0)),
            model_id="m",
            finish_reason="stop",
            stopped_early=False,
            total_tokens=5,
        )


@pytest.mark.anyio
async def test_the_step_repairs_stores_by_index_and_is_then_current():
    db = FakeMongo([copy.deepcopy(DOC)]).get_default_database()
    stores = Stores.from_db(db)
    assert not await is_current("case", stores, DOC)
    llm = Llm({**REPLY, "if_wrong": []}, REPLY)
    stored = await STEPS["case"].run(StepCall(llm, stores, DOC, "claude-sonnet-5-5"))
    assert llm.asked == 2 and stored.ica.attempts == 2
    assert [w.index for w in stored.if_wrong] == [0, 2]
    assert await is_current("case", stores, DOC)
    edited = copy.deepcopy(DOC)
    edited["prompt"]["explanation"] = "Another reason."
    assert not await is_current("case", stores, edited)


def test_the_case_is_a_mode_of_its_own_and_not_in_the_game_document():
    assert STAGES["case"] == ("case",)
    assert all("case" not in stages for mode, stages in STAGES.items() if mode != "case")
