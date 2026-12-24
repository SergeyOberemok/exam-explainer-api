"""The decomposition and flow steps: their gates, the
game text, the entities derived from a decomposition, structured outputs with their
fallback, and the jobs and routes over them."""

import pytest

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import DecisionFlow, QuestionDecomposition
from claude_exam.api.content.source import scenario_view
from claude_exam.api.core.errors import ApiError
from claude_exam.api.core.text import normalize
from claude_exam.api.llm import ask
from claude_exam.api.llm.ask import ask_json
from claude_exam.api.llm.errors import LlmUnavailable
from claude_exam.api.llm.providers.ica.service import strict_schema
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.flowchart import mermaid
from claude_exam.api.pipeline.stages import is_current
from claude_exam.api.pipeline.steps import decompose
from claude_exam.api.pipeline.steps.decompose import decomposition_errors
from claude_exam.api.pipeline.steps.entities import derive_entities
from claude_exam.api.pipeline.steps.flow import (
    flow_errors,
    leak_warning,
    prune_after_question,
    the_ask,
    with_question_label,
)
from claude_exam.api.pipeline.stores import Stores
from fakes import OverIca
from test_jobs import (
    FakeMongo,
    ScriptedIca,
    _edge,
    _node,
    client_for,
    decomposition_reply,
    flow_reply,
    question,
    reply,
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


def review_question(**kw):
    """A question with a scenario, a number and four answers (correct: B). The number
    ("12%") is a value the question states, so a decomposition must carry it in a fact
    (`explicit` does, in its context)."""
    return question(
        correct_response=["b"],
        prompt={
            "question": (
                "Your review agent posts findings on pull requests. In 12% of reviews "
                "the team guidelines are silent, yet the agent posts a definitive "
                "finding that developers contest. Which design routes such cases?"
            ),
            "answers": [
                "Have the agent report a confidence score.",
                "Route findings the guidelines do not cover to a human reviewer.",
                "Add more examples to the `review` prompt.",
                "Run the review twice.",
            ],
            "feedbacks": ["Incorrect. a", "Correct. b", "Incorrect. c", "Incorrect. d"],
            "explanation": "Missing guidance needs human judgment.",
        },
        **kw,
    )


def explicit(**kw):
    d = decomposition_reply(4)
    d["entities"][0].update(
        name="Review Agent", source_status="explicit", evidence="your review agent posts findings"
    )
    d["context"]["description"] = (
        "A review agent posts findings; in 12% of reviews the guidelines are silent."
    )
    d.update(kw)
    return d


# --- the decomposition gate -----------------------------------------------------------


def test_a_good_decomposition_passes_and_explicit_items_need_verbatim_evidence():
    q = review_question()
    assert decomposition_errors(q, explicit()) == []

    # Quotes, backticks, case and spacing do not count; the words do.
    assert normalize('The  "Review" `Agent`.') == "the review agent"
    paraphrase = explicit()
    paraphrase["entities"][0]["evidence"] = "the agent that reviews code"
    assert any("word for word" in e for e in decomposition_errors(q, paraphrase))
    empty = explicit()
    empty["problem"]["symptoms"][0].update(source_status="explicit", evidence="")
    assert any("symptoms[0]" in e for e in decomposition_errors(q, empty))


def test_decomposition_ids_references_options_and_numbers_are_checked():
    q = review_question()
    d = explicit()
    d["entities"][1]["id"] = "e1"
    d["events"] = [
        {
            "id": "ev1",
            "name": "Post finding",
            "actor_id": "e9",
            "target_id": None,
            "input_ids": [],
            "output_ids": [],
            "sequence": 1,
            "source_status": "inferred",
            "evidence": "",
        }
    ]
    d["answer_options"] = d["answer_options"][:3]
    d["question_summary"] = "In 15% of reviews the agent is wrong."
    errors = " | ".join(decomposition_errors(q, d))
    assert "'e1' is used twice" in errors
    assert "event ev1 refers to ids that do not exist: e9" in errors
    assert "one item per answer" in errors
    assert "15" in errors and "12" not in errors.split("numbers")[-1]

    # A reply of the wrong shape is reported, not raised.
    assert decomposition_errors(q, {"entities": "none"})


def test_every_value_the_question_states_is_named_by_a_fact_the_briefing_may_show():
    q = review_question()
    q["prompt"]["question"] = q["prompt"]["question"].replace(
        "Which design", 'Each response has "stop_reason" set to max_tokens. Which design'
    )
    d = explicit()
    errors = " | ".join(decomposition_errors(q, d))
    assert "'stop_reason', 'max_tokens'" in errors and "'12%'" not in errors

    # An entity's name or alias is not shown as a sentence, nor is an inferred condition.
    d["entities"][0]["aliases"] = ["stop_reason", "max_tokens"]
    d["conditions"] = [
        {
            "id": "c1",
            "description": "Calls end with stop_reason max_tokens",
            "condition_type": "state",
            "evaluation": "true_false",
            "source_status": "inferred",
            "evidence": "",
        }
    ]
    assert any("stop_reason" in e for e in decomposition_errors(q, d))

    # A current state, symptom or explicit condition that names them does.
    d["conditions"][0].update(source_status="explicit", evidence='has "stop_reason" set to max_tokens')
    assert decomposition_errors(q, d) == []
    d["conditions"] = []
    d["problem"]["symptoms"].append(
        {"text": "Responses end with stop_reason max_tokens", "source_status": "inferred", "evidence": ""}
    )
    assert decomposition_errors(q, d) == []


async def test_a_reply_without_a_stated_value_is_repaired_with_the_value_named():
    q = review_question()
    first = explicit()
    first["context"]["description"] = "A review agent posts findings on pull requests."
    mongo, ica = FakeMongo([q]), ScriptedIca(decompose=[reply(first), reply(explicit())])
    await run_job(mongo, ica, [q["_id"]], "decompose")
    assert ica.calls[:2] == ["decompose", "decompose"]
    assert "'12%'" in ica.prompts[1] and "no scenario fact names it" in ica.prompts[1]
    record = mongo.get_default_database()["question_decomposition"].docs[0]
    assert "12%" in record["semantic"]["context"]["description"]


# --- the flow gates -------------------------------------------------------------------


def decomposition(q):
    return QuestionDecomposition.model_validate(explicit())


def test_a_nodes_icon_must_be_a_catalog_key_and_the_game_never_serves_another():
    from claude_exam.api.catalogs.icons import ICON_KEYS
    from claude_exam.api.game.document import game_flow

    q = review_question()
    d = decomposition(q)
    key = sorted(ICON_KEYS)[0]

    ok = flow_reply()
    ok["nodes"][0]["icon"] = key
    assert flow_errors(q, d, ok) == []

    bad = flow_reply()
    bad["nodes"][1]["icon"] = "not-a-key"
    assert any("not one of the ICON KEYS" in e for e in flow_errors(q, d, bad))

    # A stored key can outlive its catalog entry.
    served = game_flow(bad).nodes
    assert [n.icon for n in served] == ["", "", ""]
    assert [n.icon for n in game_flow(ok).nodes] == [key, "", ""]


def test_a_pre_answer_flow_ends_at_the_question_node_and_adds_nothing():
    q = review_question()
    d = decomposition(q)
    assert flow_errors(q, d, flow_reply()) == []

    opened = flow_reply()
    opened["nodes"].append(_node("n4", "end", "Finding posted"))
    opened["edges"].append(_edge("n3", "n4"))
    assert any("must have no outgoing edges" in e for e in flow_errors(q, d, opened))

    hinted = flow_reply()
    hinted["nodes"][1]["added"] = True
    assert any("adds nothing" in e for e in flow_errors(q, d, hinted))

    none = flow_reply()
    none["nodes"][2]["is_question"] = False
    assert any("is_question true" in e for e in flow_errors(q, d, none))


def test_what_comes_after_the_question_node_is_cut_before_the_gate():
    q = review_question()
    d = decomposition(q)
    opened = flow_reply()
    opened["nodes"] += [_node("n4", "process", "Route to a human"), _node("n5", "end", "Reviewed")]
    opened["edges"] += [_edge("n3", "n4"), _edge("n4", "n5")]
    pruned = prune_after_question(opened)
    assert [n["id"] for n in pruned["nodes"]] == ["n1", "n2", "n3"]
    assert flow_errors(q, d, pruned) == []
    # A node without any edge is debris and goes; an unreachable piece that has edges is
    # kept, so the gate still sees the broken flow.
    debris = flow_reply()
    debris["nodes"].append(_node("n9", "end", "Orphan"))
    assert [n["id"] for n in prune_after_question(debris)["nodes"]] == ["n1", "n2", "n3"]
    broken = flow_reply()
    broken["nodes"] += [_node("n8", "process", "Lost"), _node("n9", "end", "Orphan")]
    broken["edges"].append(_edge("n8", "n9"))
    assert prune_after_question(broken) is broken
    assert any("not reachable" in e for e in flow_errors(q, d, broken))


def test_the_flow_shows_no_entity_only_an_answer_names():
    q = review_question()
    d = explicit()
    d["entities"][1].update(
        name="Human Reviewer", type="actor", source_status="explicit", evidence="a human reviewer"
    )
    decomposition_ = QuestionDecomposition.model_validate(d)
    # The model never gets it: the view keeps the scenario's entities only.
    view = scenario_view(decomposition_, q)
    assert [e.name for e in view.entities] == ["Review Agent"] and view.answer_options == []

    leaky = flow_reply()
    leaky["nodes"][1].update(label="Human reviewer judges the finding", entity_ids=["e2"])
    errors = " | ".join(flow_errors(q, decomposition_, leaky))
    assert "names 'Human Reviewer', which only an answer option mentions" in errors
    assert "entities that do not exist: e2" in errors

    asking = flow_reply()
    asking["nodes"][1].update(type="output", label="Do the guidelines cover it?")
    assert any("only a decision node asks" in e for e in flow_errors(q, decomposition_, asking))


def test_scenario_facts_may_not_quote_an_answer_option():
    q = review_question()
    d = explicit()
    d["conditions"] = [
        {
            "id": "c1",
            "description": "Uncovered cases go to a human",
            "condition_type": "policy",
            "evaluation": "true_false",
            "source_status": "explicit",
            "evidence": "Route findings the guidelines do not cover to a human reviewer",
        }
    ]
    d["entities"][1].update(
        type="actor", name="Human Reviewer", source_status="explicit", evidence="a human reviewer"
    )
    errors = decomposition_errors(q, d)
    assert len(errors) == 1 and "condition c1 quotes an answer option" in errors[0]


def test_the_question_node_says_what_the_question_asks():
    q = review_question()
    assert the_ask(q) == "Which design routes such cases?"
    named = question(
        prompt={
            **question()["prompt"],
            "question": "It fails. Which line of .claude/rules/a.md applies? Pick one.",
        }
    )
    assert the_ask(named) == "Which line of .claude/rules/a.md applies?"
    hinted = flow_reply()
    hinted["nodes"][2]["label"] = "Is it caused by the guidelines?"
    flow = with_question_label(DecisionFlow.model_validate(hinted), q)
    assert flow.nodes[2].label == "Which design routes such cases?"


def test_flow_graph_rules():
    q = review_question()
    d = decomposition(q)
    bad = flow_reply()
    bad["nodes"] += [
        _node("n4", "decision", "Guidelines cover it?"),
        _node("n5", "process", "Post the finding"),
        _node("n6", "output", "Orphan"),
        _node("n7", "process", "Check 40 rules", entity_ids=["e7"], condition_id="c9"),
    ]
    bad["edges"] += [_edge("n2", "n4"), _edge("n4", "n5", type="custom"), _edge("n2", "n8")]
    errors = " | ".join(flow_errors(q, d, bad))
    assert "decision n4 needs two or more outgoing branches" in errors
    assert "branch n4->n5 needs a label" in errors
    assert "n5 is a dead end" in errors
    assert "not reachable from the start: n6, n7" in errors
    assert "edge n2->n8 uses nodes that do not exist: n8" in errors
    assert "entities that do not exist: e7" in errors and "condition that does not exist: c9" in errors
    assert "40" in errors

    loop = flow_reply()
    loop["nodes"].append(_node("n4", "process", "Retry"))
    loop["edges"] += [_edge("n2", "n4"), _edge("n4", "n2")]
    assert flow_errors(q, d, loop) == []  # a loop with an exit is fine

    two = flow_reply()
    two["nodes"].append(_node("n0", "start", "Another start"))
    two["edges"].append(_edge("n0", "n2"))
    assert any("exactly one start" in e for e in flow_errors(q, d, two))


def test_leak_warning_and_mermaid():
    q = review_question()
    flow = DecisionFlow.model_validate(flow_reply())
    assert leak_warning(q, flow) == ""
    leaky = flow_reply()
    leaky["nodes"][1]["label"] = "Route findings guidelines cover to human reviewer"
    assert "correct answer B" in leak_warning(q, DecisionFlow.model_validate(leaky))

    text = mermaid(flow, ["Confidence score", "Route to a human"])
    assert text.startswith("flowchart TD") and 'n3{"Which mode?"}' in text
    assert 'n3 -.-> opt1["B. Route to a human"]' in text


# --- structured outputs ---------------------------------------------------------------


def test_strict_schema_closes_every_object_and_requires_every_field():
    schema = strict_schema(QuestionDecomposition)
    entity = schema["$defs"]["DecompEntity"]
    assert entity["additionalProperties"] is False
    assert set(entity["required"]) == set(entity["properties"])
    assert "default" not in str(schema)


async def test_ask_json_sends_the_schema_and_falls_back_when_it_is_refused():
    ica = ScriptedIca()
    await ask_json(
        ica, MODEL, "x", system="question decomposition engine", what="d", schema=QuestionDecomposition
    )
    assert ica.formats == ["json_schema"]

    class Refusing(ScriptedIca):
        async def chat_model(self, *args, response_format=None, **kwargs):
            if response_format:
                self.formats.append("refused")
                raise LlmUnavailable("ICA returned 400: unsupported response_format")
            return await super().chat_model(*args, **kwargs)

    refusing = Refusing()
    for _ in range(2):
        parsed, _meta = await ask_json(
            refusing,
            MODEL,
            "x",
            system="question decomposition engine",
            what="d",
            schema=QuestionDecomposition,
        )
    # Refused once, then remembered: the second call goes straight to json_object.
    assert refusing.formats == ["refused", "json_object", "json_object"]
    assert parsed["question_summary"]


async def test_a_tool_calls_reply_to_a_schema_is_asked_again_without_it_for_that_call_only():
    class Garbling(ScriptedIca):
        async def chat_model(self, *args, response_format=None, **kwargs):
            if response_format:
                self.formats.append("garbled")
                return {
                    "choices": [
                        {
                            "message": {"content": '{"a": "<parameter name=\\"x\\">'},
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            return await super().chat_model(*args, **kwargs)

    ica = Garbling()
    for _ in range(2):
        parsed, meta = await ask_json(
            ica, MODEL, "x", system="question decomposition engine", what="d", schema=QuestionDecomposition
        )
        assert parsed["question_summary"] and meta.finish_reason == "stop"
    # Not remembered: the next call tries the schema again.
    assert ica.formats == ["garbled", "json_object", "garbled", "json_object"]


def test_an_odd_reply_shape_is_not_taken_for_a_tool_calls_reply():
    from claude_exam.api.llm.providers.ica.service import _garbled

    assert _garbled({"choices": [{"finish_reason": "tool_calls"}]})
    for data in ({}, {"choices": None}, {"choices": []}, {"choices": [None]}, {"choices": "x"}):
        assert not _garbled(data)


async def test_a_refused_schema_is_remembered_per_step_not_per_model():
    from claude_exam.api.pipeline.steps.frame import FrameReply

    class Refusing(ScriptedIca):
        async def chat_model(self, *args, response_format=None, **kwargs):
            if response_format and response_format["json_schema"]["name"] == "FrameReply":
                self.formats.append("refused")
                raise LlmUnavailable("ICA returned 400: unsupported response_format")
            return await super().chat_model(*args, response_format=response_format, **kwargs)

    ica = Refusing()
    await ask_json(ica, MODEL, "x", system="You frame one multiple-choice", what="b", schema=FrameReply)
    await ask_json(
        ica, MODEL, "x", system="question decomposition engine", what="d", schema=QuestionDecomposition
    )
    assert ica.formats == ["refused", "json_object", "json_schema"]


# --- derived entities (the briefing is `test_briefing.py`) ----------------------------


def test_derived_entities_keep_refs_drop_concepts_and_follow_the_answer_options():
    q = review_question()
    d = explicit()
    d["entities"][0]["aliases"] = ["agent"]
    d["entities"].append(
        {
            "id": "e3",
            "name": "Human Reviewer",
            "type": "actor",
            "aliases": [],
            "description": "Judges",
            "source_status": "inferred",
            "evidence": "",
        }
    )
    d["answer_options"][1]["entity_ids"] = ["e3"]
    entities = derive_entities(QuestionDecomposition.model_validate(d), key_free(q))
    assert [(e.name, e.ref) for e in entities.question] == [("Review Agent", "e1")]
    assert [e.name for e in entities.answers[1].entities] == ["Human Reviewer"]
    # The concept ("Ambiguity") is never drawn, and answers only get what they mention.
    assert all(e.name != "Ambiguity" for a in entities.answers for e in a.entities)
    assert entities.answers[3].entities == []


# --- jobs and routes ------------------------------------------------------------------


async def test_decompose_job_stores_the_flow_and_resumes():
    q = review_question()
    mongo, ica = FakeMongo([q]), ScriptedIca(flow=[ApiError("x")])
    job = await run_job(mongo, ica, [q["_id"]], "decompose")
    assert ica.calls == [
        "decompose",
        "background",
        "analogy",
        "frame",
        "flow",
        "option_flows",
    ] and job.stages_failed == {"flow": 1}
    db = mongo.get_default_database()
    record = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
    assert record["semantic"]["question_intent"]["question_task"] and record["flow"] is None

    ica.calls.clear()
    again = await run_job(mongo, ica, [q["_id"]], "decompose", only_missing=True)
    assert ica.calls == ["flow"] and again.succeeded == 1
    record = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
    assert record["flow"]["nodes"][-1]["is_question"] is True
    # Every new step asked for a strict json_schema reply.
    assert set(ica.formats[-1:]) == {"json_schema"}

    # No model of this job saw the key.
    seen = {}

    class Spy(ScriptedIca):
        async def chat_model(self, model_id, prompt, system=None, **kwargs):
            system = system or ""
            kind = (
                "decompose"
                if "decomposition engine" in system
                else "flow"
                if "draw the flow" in system
                else "steps"
                if "draw the steps of each answer" in system
                else "icons"
                if "icon catalog" in system
                else "background"
                if "background knowledge" in system
                else "analogy"
                if "everyday analogy" in system
                else "frame"
                if "You frame one" in system
                else "other"
            )
            seen.setdefault(kind, prompt)
            return await super().chat_model(model_id, prompt, system=system, **kwargs)

    await run_job(FakeMongo([q]), Spy(), [q["_id"]], "decompose")
    pre_answer = (
        seen["decompose"]
        + seen["flow"]
        + seen["steps"]
        + seen["background"]
        + seen["analogy"]
        + seen["frame"]
    )
    assert "[CORRECT]" not in pre_answer and "Correct. b" not in pre_answer
    assert "other" not in seen or "[CORRECT]" not in seen["other"]


async def test_a_new_decomposition_replaces_its_parts_and_clears_what_was_built_on_it(monkeypatch):
    q = question()
    mongo, ica = FakeMongo([q]), ScriptedIca()
    await run_job(mongo, ica, [q["_id"]], "full")
    db = mongo.get_default_database()
    record = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
    assert record["parts"] and record["flow"]

    # The decomposition prompt changed (nothing bumped): it is written again, with its
    # parts and entities, and its rewrite clears the icons and the flow.
    monkeypatch.setattr(decompose, "_SYSTEM_MESSAGE", decompose._SYSTEM_MESSAGE + "\nNew rule.")
    other = decomposition_reply()
    other["context"]["description"] = "Another reading."
    ica.queues["decompose"].append(reply(other))
    ica.calls.clear()
    await run_job(mongo, ica, [q["_id"]], "full", only_missing=True)
    assert ica.calls == [
        "decompose",
        "background",
        "analogy",
        "flow",
        "option_flows",
    ]
    record = await db["question_decomposition"].find_one({"question_id": str(q["_id"])})
    assert record["parts"][0]["text"] == "Another reading."


def test_single_question_routes():
    q = review_question()
    mongo, ica = FakeMongo([q]), ScriptedIca()
    client = client_for(mongo, ica)
    qid = str(q["_id"])
    assert client.get(f"/examination/{qid}/decomposition").status_code == 404
    assert client.post(f"/examination/{qid}/flow").status_code == 404
    assert client.post(f"/examination/{qid}/decompose").status_code == 200
    assert client.post(f"/examination/{qid}/flow").status_code == 200
    assert client.get(f"/examination/{qid}/decomposition").json()["flow"]["nodes"]
    assert ica.calls == ["decompose", "flow"]


# --- review fixes: leaks, transform before repair, outdated records ---------------------


def human_reviewer(d):
    """`d` with an entity only answer B names (the human reviewer)."""
    d["entities"][1].update(
        name="Human Reviewer", type="actor", source_status="explicit", evidence="a human reviewer"
    )
    return d


def test_scenario_facts_may_not_name_what_only_an_answer_proposes_even_when_inferred():
    q = review_question()
    d = human_reviewer(explicit())
    d["context"]["desired_state"] = [
        {"text": "A human reviewer judges uncovered cases", "source_status": "inferred", "evidence": ""}
    ]
    errors = decomposition_errors(q, d)
    assert len(errors) == 1 and "desired_state[0] names 'Human Reviewer'" in errors[0]
    # An entity no text names (the model's own word) is no answer's proposal.
    assert decomposition_errors(q, explicit()) == []


def test_a_leaking_inferred_fact_is_dropped_before_the_gate_and_an_explicit_one_is_refused():
    import copy

    q = review_question()
    d = human_reviewer(explicit())
    kept = {"text": "Uncovered cases are handled", "source_status": "inferred", "evidence": ""}
    d["context"]["desired_state"] = [
        {"text": "A human reviewer judges uncovered cases", "source_status": "inferred", "evidence": ""},
        kept,
    ]
    repaired = decompose.drop_leaking_inferred(q, copy.deepcopy(d))
    assert repaired["context"]["desired_state"] == [kept]
    assert decomposition_errors(q, repaired) == []
    # A reply with nothing to drop comes back as it was.
    clean = human_reviewer(explicit())
    assert decompose.drop_leaking_inferred(q, copy.deepcopy(clean)) == clean
    # An explicit fact that leaks is not dropped: the gate still names it.
    d["context"]["desired_state"][0]["source_status"] = "explicit"
    assert decompose.drop_leaking_inferred(q, copy.deepcopy(d))["context"]["desired_state"][0][
        "text"
    ].startswith("A human")


def test_the_view_drops_open_questions_that_name_an_answer_only_entity():
    q = review_question()
    d = human_reviewer(explicit())
    d["ambiguities_and_unknowns"] = ["Whether a human reviewer is available", "Who owns guidelines"]
    d["question_intent"]["success_criteria"] = ["Human reviewer sees uncovered cases"]
    view = scenario_view(QuestionDecomposition.model_validate(d), q)
    assert view.ambiguities_and_unknowns == ["Who owns guidelines"]
    assert view.question_intent.success_criteria == []


def test_the_flow_trigger_and_edge_labels_may_not_name_an_answer_only_entity():
    q = review_question()
    d = QuestionDecomposition.model_validate(human_reviewer(explicit()))
    leaky = flow_reply()
    leaky["trigger"] = "Human reviewer gets a case"
    leaky["edges"][0]["label"] = "to the human reviewer"
    errors = " | ".join(flow_errors(q, d, leaky))
    assert "the trigger names 'Human Reviewer'" in errors and "edge n1->n2 names" in errors


async def test_the_repair_note_shows_the_reply_as_the_code_repaired_it():
    import json

    replies = [{"keep": 1, "cut": 2}, {"keep": 2, "cut": 3}]
    prompts = []

    class Ica(OverIca):
        async def chat_model(self, model, prompt, **kw):
            prompts.append(prompt)
            body = json.dumps(replies[len(prompts) - 1])
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    parsed, _ = await ask.ask_validated(
        Ica(),
        MODEL,
        "go",
        system="s",
        what="x",
        validate=lambda p: [] if p["keep"] == 2 else ["keep must be 2"],
        transform=lambda p: {k: v for k, v in p.items() if k != "cut"},
    )
    assert parsed == {"keep": 2}
    assert '"keep": 1' in prompts[1] and '"cut"' not in prompts[1]


async def test_a_reply_that_is_no_json_is_sent_back_with_what_is_wrong():
    from claude_exam.api.llm.errors import LlmBadReply

    broken = '{"why": "the tool says "Inventory lookup" and no more"}'
    prompts = []

    class Ica(OverIca):
        async def chat_model(self, model, prompt, **kw):
            prompts.append(prompt)
            body = '{"why": "fine"}' if "NOT VALID JSON" in prompt and not self.stubborn else broken
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    def call(stubborn):
        ica = Ica()
        ica.stubborn = stubborn
        return ask.ask_validated(
            ica, MODEL, "go", system="s", what="x", validate=lambda p: [], max_attempts=2
        )

    parsed, meta = await call(False)
    assert parsed == {"why": "fine"} and meta.attempts == 2
    assert prompts[0] == "go" and broken in prompts[1]
    with pytest.raises(LlmBadReply) as failed:
        await call(True)
    assert failed.value.reply == broken and len(prompts) == 4


async def test_a_changed_flow_prompt_outdates_it_and_an_old_record_shape_still_reads(monkeypatch):
    q = review_question()
    mongo, ica = FakeMongo([q]), ScriptedIca()
    await run_job(mongo, ica, [q["_id"]], "decompose")
    store = mongo.get_default_database()["question_decomposition"]
    record = store.docs[0]
    assert record["parts"] and record["input_key"]
    stores = Stores.from_db(mongo.get_default_database())
    assert await is_current("flow", stores, q)
    from claude_exam.api.pipeline.steps import flow

    monkeypatch.setattr(flow, "_FLOW_SYSTEM", flow._FLOW_SYSTEM + "\nNew rule.")
    assert not await is_current("flow", stores, q)

    # A flow of an older shape (edges once said from/to) reads as none, not as a 500.
    record["flow"] = {"edges": [{"from": "n1", "to": "n2"}]}
    client = client_for(mongo, ica)
    got = client.get(f"/examination/{q['_id']}/decomposition")
    assert got.status_code == 200 and got.json()["flow"] is None
    record["semantic"] = {"entities": "old"}
    assert client.get(f"/examination/{q['_id']}/decomposition").status_code == 404


def test_single_question_routes_answer_404_for_an_unknown_question():
    client = client_for(FakeMongo([]), ScriptedIca())
    for step in ("decompose", "flow"):
        assert client.post(f"/examination/{'0' * 24}/{step}").status_code == 404


def test_an_unknown_flow_icon_is_blanked_instead_of_refusing_the_reply():
    from claude_exam.api.pipeline.flowchart import blank_unknown_icons

    flow = {
        "nodes": [
            {"id": "n1", "icon": "architecture_diagram"},
            {"id": "n2", "icon": "tool"},
            {"id": "n3", "icon": ""},
        ]
    }
    assert [n["icon"] for n in blank_unknown_icons(flow)["nodes"]] == ["", "tool", ""]
    nested = {"flow": {"nodes": [{"id": "n1", "icon": "made-up"}]}}
    assert blank_unknown_icons(nested)["flow"]["nodes"][0]["icon"] == ""
    assert blank_unknown_icons({"nodes": "oops"}) == {"nodes": "oops"}
