"""The pre-answer decision flow of a question (a model call, key-free): stage 2 of
`docs/question_decomposition_decision_flow_spec.md`, before answering.

The flow is built from the decomposition only. It shows the situation as nodes and
edges (what happens, where it goes wrong, the conditions that branch it) and ends in
exactly ONE decision node marked `is_question`: the question itself. That node has no
outgoing edges; the game hangs the answer cards on it. So the flow cannot point at an
answer, and the model that drew it never saw the key.

Its reply and the answer steps' (`option_flows.py`) must pass
`graph_errors` (the spec's flow checklist as code): one start, edges between existing
nodes, every node reachable, every decision with two or more labelled branches, every
path ending in an end node (or the question node), ids that resolve into the
decomposition, short labels and no invented numbers. A failing reply is sent back with
its faults. Stored on the question's `question_decomposition` record. Helpers the
other steps share (`system_message`, `key_block`, `decomposed_record`,
`conditional_set`) live here.
"""

import json
import logging

from claude_exam.api.content.leaks import answer_only, leak_errors, points_at_correct
from claude_exam.api.content.question_view import KeyFreeQuestion, key_free, the_ask
from claude_exam.api.content.schemas import (
    DecisionFlow,
    DecompositionRecord,
    QuestionDecomposition,
)
from claude_exam.api.content.source import question_block, scenario_view, source_text
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decomposed import decomposed_record, store_result
from claude_exam.api.pipeline.draft import DryCall, need
from claude_exam.api.pipeline.flowchart import (
    MAX_LABEL_WORDS,
    MAX_NODES,
    blank_unknown_icons,
    graph_errors,
    icon_keys,
)
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step import Step, model_step, on_decomposition, on_record
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.questions.domain import correct_indices

logger = logging.getLogger(__name__)


_FLOW_RULES = """\
FLOW RULES
- Node types: start (entry point), process (an action), decision (a question or test \
with branches), input (information a step needs), output (a result), human_review \
(human judgment or approval), end (a terminal state).
- Exactly one start node. Start with the event that initiates the scenario.
- Include only the steps needed to understand the question (at most {{MAX_NODES}} \
nodes). Labels are short (at most {{MAX_LABEL_WORDS}} words), concrete, in plain words.
- Conditions go in decision nodes, phrased as a question or test, never in process \
nodes. A decision has two or more outgoing edges, each with a type (yes, no, unknown, \
approved, rejected, custom, next) and a label that states the condition of that \
branch. Give a decision the id of the condition it tests (condition_id) when the \
decomposition has one, else "".
- Include an unknown or escalation branch when uncertainty matters. Do not equate \
uncertainty with a negative result. Keep automated actions apart from human judgment; \
never imply a human approved something the scenario does not say.
- Every branch reaches a meaningful end node (or the question node, see below). No \
dead ends, no edge to a node that does not exist.
- entity_ids name the decomposition entities a node shows. source_status: "explicit" \
when the question states the step, "inferred" when it only connects the scenario.
- Do not add facts, numbers, thresholds or actors the question does not give.
- icon is the key of the ICON KEYS entry that best shows what the step is or does \
(what runs, is read or is produced); "" only when none fits.
- Edges go from "source" to "target" (node ids n1, n2, ...).

VISUALIZATION - choose the primary view that matches the question's reasoning:
decision_flow (branching, routing, choosing an action), process_flow (ordered steps \
without meaningful branches), sequence_diagram (messages between participants), \
architecture_diagram (components and responsibilities), cause_effect_diagram (why a \
problem occurs), comparison_matrix (weighing alternatives), entity_relationship_diagram, \
timeline. The nodes and edges are drawn in that view: a question without branching \
gets a straight process or cause-and-effect chain, not invented decisions.\
"""

_FLOW_SYSTEM = """\
You draw the flow of one multiple-choice question of an exam about Claude Code, the \
Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent design. \
A learner sees it BEFORE answering, next to the question, to grasp the situation.

You get the question's decomposition (entities, events, problem, conditions, goals) \
and the question. You are not told which answer is correct, and the flow must not hint \
at any answer.

WHAT THE FLOW SHOWS
- The situation as it is now: what starts it, what happens, where it goes wrong \
(symptom, a cause only when the question states it, consequence) and the conditions \
the question states.
- Branch only on a condition the decomposition marks "explicit" (its id as \
condition_id). A cause, check or test the question leaves open is what the learner \
must work out: never draw it - let the flow reach the question node instead. Do not \
use what you know about these products to fill it in.
- Branch only where the system as it is now takes different paths. A condition the \
system now ignores (it treats both cases the same, which is often the problem) is not \
a decision: say it in a node label ("Every request handled alone, even when policy \
is unclear"). Telling such cases apart is usually what the answers propose.
- It ends in exactly ONE decision node with "is_question": true: the question the \
learner must answer, in the question's own words - never a guess or a test of a \
cause ("Is it caused by X?"). That node has NO outgoing edges - the answer \
options are attached to it later. Every other path ends in an end node.
- The question node comes where the situation goes wrong: the path through the \
symptom (or the consequence the question wants changed) leads into it. Never end that \
path in an end node and hang the question node on another branch, such as the one \
where everything already works.
- Do not draw any answer option, mechanism or fix. "added" is false everywhere.

{{RULES}}

{{OUTPUT}}\
"""


def system_message(template: str, model) -> str:
    """A system message with the flow rules and the exact shape of the reply."""
    output = (
        "OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every "
        "field present ([] for an empty list), no markdown fences, no prose:\n" + schema_skeleton(model)
    )
    return template.replace("{{RULES}}", _rules()).replace("{{OUTPUT}}", output)


def _rules() -> str:
    rules = _FLOW_RULES.replace("{{MAX_NODES}}", str(MAX_NODES)).replace(
        "{{MAX_LABEL_WORDS}}", str(MAX_LABEL_WORDS)
    )
    return f"{rules}\n\n{icon_keys()}"


def compact(model, **dump) -> str:
    return json.dumps(model.model_dump(**dump), ensure_ascii=False, separators=(",", ":"))


def flow_errors(doc: dict, decomposition: QuestionDecomposition, parsed: dict) -> list[str]:
    """The gate of a pre-answer flow. It is checked against the decomposition's
    `scenario_view` (what the model was given), and no label may name an entity only an
    answer option mentions."""
    flow, errors = parsed_model(DecisionFlow, parsed)
    if errors:
        return errors
    view = scenario_view(decomposition, doc)
    errors = graph_errors(flow, view, source_text(doc), pre_answer=True)
    texts = [
        ("the trigger", flow.trigger),
        *((f"node {n.id}", n.label) for n in flow.nodes),
        *((f"edge {e.source}->{e.target}", e.label) for e in flow.edges),
    ]
    errors += leak_errors(
        texts,
        answer_only(doc, decomposition),
        "the flow before answering shows the scenario, not what the answers propose",
    )
    return errors


def leak_warning(doc: dict, flow: DecisionFlow) -> str:
    """A soft check of a pre-answer flow (never rejects): `leaks.points_at_correct` over
    its node labels. "" when nothing stands out."""
    return points_at_correct([n.label for n in flow.nodes], doc, correct_indices(doc), what="the flow")


def prune_after_question(parsed: dict) -> dict:
    """A pre-answer reply without what comes after the question node: its outgoing
    edges, and the nodes only they lead to. The model tends to draw the ways out of the
    question, and those are the answers, which must not show before answering; cutting
    them in code is surer than asking again. A reply of the wrong shape, or without a
    question node, is returned as it is (the gate then names the fault)."""
    nodes, edges = parsed.get("nodes"), parsed.get("edges")
    if not (isinstance(nodes, list) and isinstance(edges, list)):
        return parsed
    if not all(isinstance(n, dict) for n in nodes) or not all(isinstance(e, dict) for e in edges):
        return parsed
    questions = {n.get("id") for n in nodes if n.get("is_question") is True}
    if not questions:
        return parsed
    kept_edges = [e for e in edges if e.get("source") not in questions]
    starts = [n.get("id") for n in nodes if n.get("type") == "start"]
    reached, todo = set(starts), list(starts)
    while todo:
        current = todo.pop()
        for edge in kept_edges:
            if edge.get("source") == current and edge.get("target") not in reached:
                reached.add(edge.get("target"))
                todo.append(edge.get("target"))
    # Only nodes the cut edges led to go; a node that was unreachable anyway stays, so
    # the gate still reports a broken flow.
    before = set(starts)
    todo = list(starts)
    while todo:
        current = todo.pop()
        for edge in edges:
            if edge.get("source") == current and edge.get("target") not in before:
                before.add(edge.get("target"))
                todo.append(edge.get("target"))
    cut = (before - reached) - questions
    # A node without any edge left (often an end the model kept for an answer branch) is
    # debris, not a broken flow; the start and the question node always stay.
    touched = {e.get(k) for e in kept_edges for k in ("source", "target")}
    cut |= {
        n.get("id")
        for n in nodes
        if n.get("id") not in touched and n.get("id") not in questions and n.get("type") != "start"
    }
    if len(kept_edges) == len(edges) and not cut:
        return parsed
    logger.info(
        "pruned %d edge(s) and %d node(s) after the question node", len(edges) - len(kept_edges), len(cut)
    )
    return {
        **parsed,
        "nodes": [n for n in nodes if n.get("id") not in cut],
        "edges": [e for e in kept_edges if e.get("source") not in cut and e.get("target") not in cut],
    }


# A sentence ends at ".", "?" or "!" followed by space and a capital (or a quote), so a
# file name such as ".claude/rules/" inside a sentence does not end it.
def with_question_label(flow: DecisionFlow, doc: dict) -> DecisionFlow:
    """The flow with its question node labelled with the question's own ask, word for
    word. The model's label for it tends to be a hypothesis ("Is the failure caused by
    the max_tokens stop?") that points at an answer; the original words cannot."""
    ask = the_ask(doc)
    if ask:
        for node in flow.nodes:
            if node.is_question:
                node.label = ask
    return flow


# Bump when the gates, `prune_after_question` or `with_question_label` change what is
# stored from the same reply (the prompts are in the input keys, `step_key.py`).
FLOW_CODE_VERSION = "3"


def flow_messages(q: KeyFreeQuestion, decomposition: QuestionDecomposition) -> tuple[str, str]:
    """The (system, user) messages that draw the pre-answer flow of a question."""
    user = f"{question_block(q)}\n\nDECOMPOSITION:\n{compact(scenario_view(decomposition, q))}"
    return system_message(_FLOW_SYSTEM, DecisionFlow), user


def flow_input_key(doc: dict, decomposition: QuestionDecomposition) -> str:
    """The input key of the pre-answer flow drawn from `decomposition` (`step_key.py`)."""
    return step_key(FLOW_CODE_VERSION, *flow_messages(key_free(doc), decomposition))


async def flow_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[DecisionFlow, CallMeta]:
    """The pre-answer flow of one question. The model reads the scenario and the stem
    and the decomposition's `scenario_view`: never the key, the answers, or what only
    they mention."""
    drawn, meta = await ask_step(
        llm,
        doc,
        flow_messages(key_free(doc), decomposition),
        DecisionFlow,
        model_id,
        max_tokens,
        what="flow",
        errors=lambda parsed: flow_errors(doc, decomposition, parsed),
        transform=lambda parsed: prune_after_question(blank_unknown_icons(parsed)),
    )
    flow = with_question_label(drawn, doc)
    warning = leak_warning(doc, flow)
    if warning:
        logger.info("flow of %s: %s", doc.get("_id"), warning)
    return flow, meta


async def flow_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the pre-answer flow of a decomposed question. 404 when the question has no current decomposition."""
    record, decomposition = await decomposed_record(store, doc)
    flow, meta = await flow_item(llm, doc, decomposition, model_id, max_tokens)
    return await store_result(
        store,
        record,
        "flow",
        flow,
        meta,
        flow_input_key(doc, decomposition),
        what="the flow was written",
    )


async def _dry(c: DryCall):
    r = c.result
    need(r.decomposition, "a decomposition")
    r.flow, meta = await flow_item(c.llm, c.doc, r.decomposition, c.model)
    warning = leak_warning(c.doc, r.flow)
    if warning:
        c.warnings.append(warning)
    return meta


STEP = Step(
    "flow",
    "decomposition",
    "flow_input_key",
    result=on_record("flow"),
    expected=on_decomposition(lambda doc, r, found: flow_input_key(doc, found)),
    run=model_step(flow_and_store),
    needs="decompose",
    dry=_dry,
)
