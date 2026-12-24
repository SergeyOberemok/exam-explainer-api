"""Multi-select questions ("Select TWO") in the steps that see the key: the resolution
(every correct answer, together covering the requirements), the play-out (no strategy
hands over a correct answer other than its own) and the soft leak check. A
single-answer question's messages carry nothing of it, so their input keys are as they
were."""

import copy

from test_contract import MULTI
from test_jobs import (
    TAGGABLE,
    decomposition_reply,
    flow_reply,
    in_chapter,
    playout_reply,
    resolution_reply,
)

from claude_exam.api.pipeline import playout, resolve
from claude_exam.api.pipeline.leaks import points_at_correct
from claude_exam.api.schemas.decomposition import (
    DecisionFlow,
    OptionPlayout,
    Playout,
    QuestionDecomposition,
    Resolution,
)

PLACE = {"scenario": "support", "stage": "build"}
SECRET_STORE = "Keep the key in a secret store"


def decomposition(n=4) -> QuestionDecomposition:
    reply = decomposition_reply(n)
    if n == 4:
        reply["answer_options"][2]["mechanism"] = SECRET_STORE
    return QuestionDecomposition.model_validate(reply)


def drawn() -> DecisionFlow:
    return DecisionFlow.model_validate(copy.deepcopy(flow_reply()))


def test_a_multi_select_question_is_resolved_with_both_correct_answers():
    system, user = resolve.resolve_messages(MULTI, decomposition(), drawn(), PLACE)
    assert "MULTI-SELECT" in system and "2 correct answers (A, C)" in system
    assert user.count("[CORRECT]") == 2
    assert resolve.resolution_errors(MULTI, decomposition(), resolution_reply(4, (0, 2))) == []


def test_the_correct_answers_together_support_every_requirement():
    parsed = resolution_reply(4, (0, 2))
    parsed["answer_requirements"] = ["No edit before review", "Keys stay secret"]
    parsed["options"][0]["supported_requirements"] = ["No edit before review"]
    parsed["options"][2]["supported_requirements"] = ["Keys stay secret"]
    assert resolve.resolution_errors(MULTI, decomposition(), parsed) == []
    parsed["options"][2]["supported_requirements"] = ["No edit before review"]
    errors = resolve.resolution_errors(MULTI, decomposition(), parsed)
    assert any("together support every" in e and "Keys stay secret" in e for e in errors)
    parsed["options"][2]["supported_requirements"] = []
    errors = resolve.resolution_errors(MULTI, decomposition(), parsed)
    assert any("option C is one of the correct answers" in e for e in errors)


def test_verdicts_must_name_both_correct_answers():
    errors = resolve.resolution_errors(MULTI, decomposition(), resolution_reply(4, (0,)))
    assert any("option(s) C" in e for e in errors)


def test_single_answer_messages_carry_nothing_of_multi_select():
    q = in_chapter(section=TAGGABLE)
    d = QuestionDecomposition.model_validate(decomposition_reply())
    resolved = "\n".join(resolve.resolve_messages(q, d, drawn(), PLACE))
    assert "MULTI-SELECT" not in resolved
    resolution = Resolution.model_validate(resolution_reply())
    played = "\n".join(playout.playout_messages(q, d, resolution, PLACE))
    assert "MULTI-SELECT" not in played


def test_a_multi_select_question_is_played_out():
    resolution = Resolution.model_validate(resolution_reply(4, (0, 2)))
    system, _ = playout.playout_messages(MULTI, decomposition(), resolution, PLACE)
    assert "MULTI-SELECT" in system
    assert playout.playout_errors(MULTI, decomposition(), playout_reply(4), PLACE) == []


def _option(index: int, finding: str) -> OptionPlayout:
    option = copy.deepcopy(playout_reply(4)["options"][index])
    option["finding"] = finding
    return OptionPlayout.model_validate(option)


def test_no_strategy_hands_over_another_correct_answer():
    line = f"{SECRET_STORE} next time."
    # The other correct strategy may not name it: the player is still looking for it.
    errors = playout.spoiler_errors(MULTI, decomposition(), _option(0, line), [0, 2])
    assert errors and "still looking for the other correct answer" in errors[0]
    # Nor may a wrong one.
    assert playout.spoiler_errors(MULTI, decomposition(), _option(1, line), [0, 2])
    # Its own strategy may.
    assert playout.spoiler_errors(MULTI, decomposition(), _option(2, line), [0, 2]) == []


def test_the_soft_check_looks_at_every_correct_answer():
    texts = ["Store every secret in the store, never in logs"]
    found = points_at_correct(texts, MULTI, [0, 2])
    assert "a correct answer C" in found
    assert points_at_correct(["Nothing related at all"], MULTI, [0, 2]) == ""
    warnings = playout.playout_warnings(
        MULTI,
        Playout.model_validate(
            {
                "options": [
                    {**playout_reply(4)["options"][i], "finding": texts[0] if i == 0 else "Logs show it."}
                    for i in range(4)
                ]
            }
        ),
    )
    assert any("play-out of A" in w for w in warnings)
