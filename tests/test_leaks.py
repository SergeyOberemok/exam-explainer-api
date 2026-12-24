"""One leak rule for every text shown before answering (`leaks.py`): the gates of the
decomposition, the flow and the beat, and the semantic parts."""

import pytest

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.leaks import AnswerOnly, answer_only, leak, leak_errors
from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.steps.decompose import decomposition_errors
from claude_exam.api.pipeline.steps.flow import flow_errors
from claude_exam.api.pipeline.steps.frame import beat_errors, frame_item
from claude_exam.api.pipeline.steps.frame import input_key as frame_key
from test_jobs import (
    ScriptedIca,
    decomposition_reply,
    decomposition_with_plan_mode,
    flow_reply,
    question,
    reply,
)

pytestmark = pytest.mark.anyio
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


LONG = "Route uncovered findings to a human reviewer"


def long_question():
    """A question with a long answer (tested by its text) and the stem's own words."""
    q = question()
    q["prompt"] = {
        **q["prompt"],
        "question": "The review agent posts findings the guidelines do not cover. What now?",
        "answers": ["Lower temperature", LONG],
    }
    return q


def plan_mode():
    return QuestionDecomposition.model_validate(decomposition_with_plan_mode())


# --- the rule ---------------------------------------------------------------------


def test_a_text_leaks_when_it_names_an_answer_only_entity_or_repeats_an_answer():
    q = question()
    terms = answer_only(q, plan_mode())
    # "plan mode" is named only by answer B; "Agent" no text names (the model's word).
    assert {e.name for e in terms.entities} == {"Agent", "Ambiguity", "plan mode"}
    assert [e.name for e in terms.proposed] == ["plan mode"]
    assert (
        leak("The team switches to Plan Mode.", terms)
        == "names 'plan mode', which only an answer option mentions"
    )

    long = long_question()
    terms = answer_only(long)
    assert leak(f"Omar says: {LONG.lower()}.", terms) == "repeats answer B"
    # Short answers are words, not leaks; without a decomposition no entity is known.
    assert terms.answers[0] == "" and leak("Lower temperature", terms) == ""
    assert leak("The guidelines are silent.", terms) == ""


def test_an_answer_the_scenario_already_says_is_no_leak():
    q = long_question()
    q["prompt"]["question"] = f"Kim proposes: {LONG}. Is that enough?"
    assert answer_only(q).answers[1] == ""


def test_leak_errors_name_the_text_and_the_reason():
    terms = AnswerOnly(answers=("", LONG.lower()))
    assert leak_errors([("node n2", LONG), ("node n3", "fine")], terms, "show the scenario") == [
        "node n2 repeats answer B: show the scenario"
    ]


# --- the gates --------------------------------------------------------------------


def test_the_decomposition_gate_rejects_a_scenario_fact_that_repeats_an_answer():
    q = long_question()
    d = decomposition_reply()
    assert decomposition_errors(q, d) == []
    d["context"]["current_state"][0]["text"] = f"They {LONG.lower()} already."
    assert any("repeats answer B" in e for e in decomposition_errors(q, d))


def test_the_flow_gate_rejects_a_label_that_repeats_an_answer():
    q = long_question()
    d = QuestionDecomposition.model_validate(decomposition_reply())
    f = flow_reply()
    assert flow_errors(q, d, f) == []
    f["nodes"][1]["label"] = LONG
    assert any(e.startswith("node n2 repeats answer B") for e in flow_errors(q, d, f))


def test_the_beat_gate():
    q = key_free(question())
    assert beat_errors(q, {"beat": "Edits land before anyone reads them."}, plan_mode()) == []
    assert beat_errors(q, {"beat": ""}) == ['"beat" must be one sentence']
    assert "longer than" in beat_errors(q, {"beat": " ".join(["word"] * 30)})[0]
    assert "names 'plan mode'" in beat_errors(q, {"beat": "Kim wants plan mode."}, plan_mode())[0]
    # Without a decomposition only the answers' texts are known.
    assert beat_errors(q, {"beat": "Kim wants plan mode."}) == []
    # A beat keeps the question's scope: it says "all" where the question does not.
    assert "the beat says all" in beat_errors(q, {"beat": "All edits land before anyone reads them."})[0]


def test_the_models_own_word_is_no_leak_in_texts_written_from_the_question():
    # "Agent" is an entity no text names (the model's word, not an answer's): the beat,
    # written from the raw question, may use it.
    d = QuestionDecomposition.model_validate(decomposition_reply())
    q = question()
    assert beat_errors(key_free(q), {"beat": "The agent edits too much."}, d) == []


async def test_a_leaking_beat_is_sent_back_and_repaired():
    ica = ScriptedIca(
        frame=[reply({"stage": "build", "scenario": "support", "beat": "Kim wants plan mode."})]
    )
    framed, meta = await frame_item(ica, question(), MODEL, decomposition=plan_mode())
    assert "plan mode" not in framed["beat"] and ica.calls == ["frame", "frame"]
    assert meta.attempts == 2


# --- what the leak gate read is in the input keys ------------------------------------


def test_the_frame_key_covers_the_answer_only_entities_its_gate_tested():
    q, d = question(), plan_mode()
    assert frame_key(q) != frame_key(q, d)
    # A decomposition whose entities no answer names leaves the key as it was.
    plain = d.model_copy(deep=True)
    plain.entities = [e for e in plain.entities if e.name != "plan mode"]
    assert answer_only(q, plain).narrow().entities == ()
    assert frame_key(q) == frame_key(q, plain)


def test_the_seed_loader_refuses_a_beat_that_names_what_only_an_answer_proposes():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "load_story_seed.py"
    spec = importlib.util.spec_from_file_location("load_story_seed", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    q = question()
    q["prompt"]["question"] = (
        "SCENARIO: You are integrating Claude Code into your Continuous Integration pipeline. "
        "QUESTION: Which mode?"
    )
    item = {
        "hash": text_hash(q),
        "scenario": "pipeline",
        "stage": "design",
        "beat": "The team wants plan mode for every run.",
        "win": "Runs stay safe.",
        "fail": "Runs still edit files.",
    }
    record = {"question_id": str(q["_id"]), "text_hash": text_hash(q), "semantic": plan_mode().model_dump()}
    updates, problems = loader.seed_updates([item], [q], {str(q["_id"]): record})
    assert updates == [] and "names 'plan mode'" in problems[0]

    # Without the entity the beat loads.
    updates, problems = loader.seed_updates([{**item, "beat": "Runs keep editing files."}], [q])
    assert problems == [] and updates[0][1]["beat"] == "Runs keep editing files."


def test_a_name_counts_from_the_start_of_a_word():
    from types import SimpleNamespace

    from claude_exam.api.content.leaks import names_entity

    named = [SimpleNamespace(name="Top P", aliases=["hook"])]
    assert names_entity("Some replies stop partway.", named) == ""
    assert (
        names_entity("Set top P lower.", named) == "Top P" and names_entity("Two hooks run.", named) == "hook"
    )
