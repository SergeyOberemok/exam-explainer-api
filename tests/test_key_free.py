"""No answer key in pre-answer content: every step whose output a player sees before
answering (the decomposition, the flow, the answer steps, the background,
the analogy, the beat) builds its messages from
`KeyFreeQuestion`, which has no field
for the key, the feedback or the explanation. Sentinel strings in those fields must
never reach such a prompt; the steps that may see the key (objectives, the
analogy's payoff) do get them."""

from dataclasses import fields

from claude_exam.api.pipeline import (
    analogy,
    analogy_payoff,
    background,
    decompose,
    flow,
    frame,
    objectives,
    option_flows,
)
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, key_free
from claude_exam.api.schemas.decomposition import (
    Analogy,
    QuestionDecomposition,
)
from test_jobs import decomposition_reply

FEEDBACK = "SENTINEL-FEEDBACK"
EXPLANATION = "SENTINEL-EXPLANATION"
DOC = {
    "_id": "6ae4891ec11925a6a80c076b",
    "section": "Domain 3: Claude Code Configuration & Workflows",
    "correct_response": ["b"],
    "prompt": {
        "question": "SCENARIO: You are building a customer support resolution agent. "
        "QUESTION: Which mode reads files but never edits them?",
        "answers": ["acceptEdits mode", "plan mode"],
        "feedbacks": [f"{FEEDBACK} A", f"{FEEDBACK} B"],
        "explanation": EXPLANATION,
    },
}


def leaks(*messages: str) -> list[str]:
    text = "\n".join(messages)
    return [s for s in (FEEDBACK, EXPLANATION, "[CORRECT]", "CORRECT ANSWER") if s in text]


def test_the_view_has_no_field_for_the_key():
    names = {f.name for f in fields(KeyFreeQuestion)}
    assert not names & {"correct_response", "correct", "feedbacks", "explanation", "prompt"}
    q = key_free(DOC)
    assert q.stem == "Which mode reads files but never edits them?" and q.shared
    assert q.answers == ("acceptEdits mode", "plan mode")


def test_no_pre_answer_prompt_carries_the_key():
    q = key_free(DOC)
    d = QuestionDecomposition.model_validate(decomposition_reply())
    assert leaks(*decompose.messages(q)) == []
    assert leaks(*flow.flow_messages(q, d)) == []
    assert leaks(*frame.messages(q)) == []
    assert leaks(*option_flows.messages(q, d)) == []
    assert leaks(*background.messages(q, d)) == []
    assert leaks(*analogy.messages(q, d)) == []
    # Built from the view: the same messages whatever the record it came from holds.
    assert option_flows.input_key(DOC, d) == option_flows.input_key({**DOC, "correct_response": ["a"]}, d)


def test_the_steps_shown_after_answering_do_read_the_key():
    assert EXPLANATION in "\n".join(objectives.messages(DOC))
    d = QuestionDecomposition.model_validate(decomposition_reply())
    told = Analogy(setup="A cook keeps a card.", mapping=[{"element": "card", "entity_id": "e1"}])
    assert EXPLANATION in "\n".join(analogy_payoff.messages(DOC, d, told))
