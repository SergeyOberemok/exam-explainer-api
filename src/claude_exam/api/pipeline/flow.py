"""Decision flow and resolution of a question (two model calls): stage 2 of
`docs/question_decomposition_decision_flow_spec.md`, split by what the player may see.

- `flow` (before answering, key-free): built from the decomposition only. It shows the
  situation as nodes and edges (what happens, where it goes wrong, the conditions that
  branch it) and ends in exactly ONE decision node marked `is_question`: the question
  itself. That node has no outgoing edges; the game hangs the answer cards on it. So the
  flow cannot point at an answer, and the model that drew it never saw the key.
- `resolve` (after answering, sees the key, the feedback and the explanation): what a
  right answer has to do (`answer_requirements`), the flow again with the correct
  mechanism in place of the question node (its nodes and edges marked `added`), and
  each option's verdict, the requirements it meets and its gaps (a comparison matrix).
  This is part of the answer key: the game keeps it in the round entry and sends it only
  in the answer result.

Both replies must pass `graph_errors` (the spec's flow checklist as code): one start,
edges between existing nodes, every node reachable, every decision with two or more
labelled branches, every path ending in an end node (or the question node), ids that
resolve into the decomposition, short labels and no invented numbers. A failing reply is
sent back with its faults. Stored on the question's `question_decomposition` record.
"""

import json
import logging
from collections import defaultdict

from pydantic import ValidationError

from claude_exam.api.game.domain import correct_indices, has_valid_key
from claude_exam.api.icon_catalog import ICON_KEYS, ICONS
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decompose import (
    NO_PLAYOUT,
    has_flow,
    invented_numbers,
    read_decomposition,
    scenario_view,
    source_parts,
)
from claude_exam.api.pipeline.errors import MissingInput, NotProcessable
from claude_exam.api.pipeline.leaks import answer_only, leak_errors, points_at_correct
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, key_free, the_ask
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.story import people
from claude_exam.api.questions.normalization import clean_plain
from claude_exam.api.scenario_catalog import BY_KEY, COMPANY, COMPANY_INTRO, STAGES
from claude_exam.api.schemas.decomposition import (
    DecisionFlow,
    DecompositionRecord,
    QuestionDecomposition,
    Resolution,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
MAX_NODES = 14
# The prompt asks for labels of at most MAX_LABEL_WORDS words; the gate allows a few
# more, because a model cannot count words exactly and an 11-word label is no fault
# worth three replies.
MAX_LABEL_WORDS = 10
LABEL_WORD_LIMIT = 14
# Edge types that name their own branch; a `custom` or `next` branch of a decision
# needs a label.
_SELF_LABELLED = frozenset({"yes", "no", "unknown", "approved", "rejected"})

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

_RESOLVE_SYSTEM = """\
You explain the resolution of one multiple-choice question of an exam about Claude \
Code, the Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent \
design. A learner sees it AFTER answering.

You get the question, its answers with the correct one marked, the per-answer feedback \
and the official explanation (the source of truth: do not invent technical facts), the \
question's decomposition and the flow the learner saw before answering, without the \
node where the learner had to choose (the nodes that led to it are named).

WRITE
1. answer_requirements: what any correct answer must achieve, as short phrases taken \
from the goals and the explanation (2 to 5). Each is a need of the situation, not a \
rule written to rule out one option (never "X only after Y" or "no Z before W" about \
how another approach may be used), and it describes a mechanism as the explanation \
does (a prompt instruction or a few-shot example guides the model; it is not \
"deterministic").
2. flow: the flow the learner saw, continued. Keep its nodes and edges with the same \
ids, and from the nodes the learner chose after, add the steps the CORRECT answer's \
mechanism adds, marked "added": true (nodes and the edges that touch them), leading to \
end nodes with the outcome the explanation gives. New node ids continue the numbering. \
No node has "is_question": true. Keep it small: add only what shows how the correct \
mechanism fixes the problem. The fix replaces what it changes: when it gives a \
decision new branches, that decision keeps none of its old ones (mark every branch it \
still has "added": true), and the old path that no longer happens (for example a \
finding posted anyway, then contested) is left out - never draw the problem and its \
fix as two branches of the same decision. Keep the start and the nodes the learner \
chose after.
   When the correct mechanism is iterative (it investigates, observes and plans the \
next step from what it found, repeats until done, runs a loop), draw the loop as a real \
edge: after the step that acts, a decision such as "Gaps or new findings remain?" \
whose "yes" branch goes BACK to the step that investigates or plans (an edge to an \
earlier node) and whose "no" branch leads to the end node. Label both branches; give \
no number or threshold the question does not. Do not describe a loop only in a label \
or in the reason. When the mechanism is not iterative, draw no loop.
3. options: one per answer, same order (A is index 0): verdict ("correct" for the \
correct answer only), the requirements it supports (copied word for word from \
answer_requirements; the correct answer supports all of them), its gaps (why it falls \
short; [] for the correct one), one sentence of reason, and:
   - supported requirements: judge every option against the SAME requirements, by \
the mechanism the option actually proposes, not by the words it uses. An option \
supports a requirement only when its own mechanism achieves it; one whose mechanism \
goes against a requirement (for example it splits the work before investigating, \
while the requirement is to discover the work first) does not support it, even if \
the option sounds close. When unsure, leave it out and say why in gaps.
   - consequence: ONE line of the game's story (at most {{CONSEQUENCE_WORDS}} words, \
present tense, no letter or option number) telling what happens in the STORY below \
when the team does what this option proposes: the correct one solves the problem, a \
wrong one fails the way its gaps say. Show the effect, do not explain the rule. Name \
no person unless the STORY lists people; say the team or a role instead.
   - impact: "success" for the correct answer; "partial" for a wrong answer that would \
partly work (it meets some requirements, the situation improves but the problem stays); \
"failure" for one that does not help or makes it worse.
4. rule: one line a learner can take to similar questions.

{{RULES}}

{{OUTPUT}}\
"""


# Appended to the resolution's system message of a multi-select question only (so a
# single-answer question's messages, and its input key, stay as they were).
MULTI_RESOLVE_NOTE = """

MULTI-SELECT: this question has {{COUNT}} correct answers ({{LETTERS}}), and the fix is \
their COMBINATION. Wherever the rules above say "the correct answer", read "each correct \
answer", with these changes:
- flow: add the steps of EVERY correct mechanism, so the continued flow shows how they \
work together.
- options: every correct answer has verdict "correct" and impact "success". Each one \
supports the requirements its own mechanism achieves (at least one); together the \
correct answers support every requirement. A correct answer's gaps name what it leaves \
to the other correct answer(s), without naming them.
- consequence of a correct answer: what it brings to the combined fix in the STORY.
- rule: one line covering why the combination is needed.\
"""


def multi_note(template: str, correct: list[int]) -> str:
    """A multi-select note with the number and letters of the correct answers."""
    return template.replace("{{COUNT}}", str(len(correct))).replace(
        "{{LETTERS}}", ", ".join(chr(65 + i) for i in correct)
    )


def _system(template: str, model) -> str:
    """A system message with the flow rules and the exact shape of the reply."""
    output = (
        "OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every "
        "field present ([] for an empty list), no markdown fences, no prose:\n"
        + schema_skeleton(model)
    )
    return template.replace("{{RULES}}", _rules()).replace("{{OUTPUT}}", output)


def _rules() -> str:
    rules = _FLOW_RULES.replace("{{MAX_NODES}}", str(MAX_NODES)).replace(
        "{{MAX_LABEL_WORDS}}", str(MAX_LABEL_WORDS)
    )
    return f"{rules}\n\n{icon_keys()}"


def icon_keys() -> str:
    """The icon catalog as a prompt block: the keys a node's `icon` may take."""
    catalog = "\n".join(f"- {icon.key}: {icon.meaning}" for icon in ICONS)
    return f"ICON KEYS (the only values icon may have):\n{catalog}"


def compact(model, **dump) -> str:
    return json.dumps(model.model_dump(**dump), ensure_ascii=False, separators=(",", ":"))


def _question_block(q: KeyFreeQuestion) -> str:
    """The scenario and the question, as the flow's model reads them: no answers, no key."""
    parts = []
    if q.paragraph:
        parts.append(f"SCENARIO (background):\n{q.paragraph}")
    parts.append(f"QUESTION:\n{q.stem}")
    return "\n\n".join(parts)


def key_block(doc: dict) -> str:
    """The question with its answers, key, feedback and explanation: the resolution's."""
    _paragraph, _stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    feedbacks = [clean_plain(f) for f in (doc.get("prompt") or {}).get("feedbacks", [])]
    lines = "\n".join(
        f"  {chr(65 + i)}. {a}{'  [CORRECT]' if i in correct else ''}"
        + (f"\n     feedback: {feedbacks[i]}" if i < len(feedbacks) else "")
        for i, a in enumerate(answers)
    )
    explanation = clean_plain((doc.get("prompt") or {}).get("explanation", ""))
    return "\n\n".join(
        [_question_block(key_free(doc)), f"ANSWERS:\n{lines}", f"OFFICIAL EXPLANATION:\n{explanation}"]
    )


def graph_errors(
    flow: DecisionFlow,
    decomposition: QuestionDecomposition,
    source: str,
    *,
    pre_answer: bool,
    option: bool = False,
) -> list[str]:
    """The flow checklist of the spec as sentences the model can act on (empty when the
    flow passes). `pre_answer` adds the question-node rule and forbids `added`; without
    it the question node must be gone and something must be `added`. `option` (the
    steps of one answer, `option_flows.py`) has neither a question node nor anything
    `added`, and its decisions are the answer's own checks (no explicit-condition
    rule); `pre_answer` is then ignored."""
    errors: list[str] = []
    nodes = {}
    for node in flow.nodes:
        if node.id in nodes:
            errors.append(f"node id {node.id!r} is used twice")
        nodes[node.id] = node
    if not nodes:
        return ["the flow has no nodes"]
    if len(nodes) > MAX_NODES:
        errors.append(f"at most {MAX_NODES} nodes, got {len(nodes)}")

    out: dict[str, list] = defaultdict(list)
    incoming: dict[str, list] = defaultdict(list)
    for edge in flow.edges:
        missing = [n for n in (edge.source, edge.target) if n not in nodes]
        if missing:
            errors.append(
                f"edge {edge.source}->{edge.target} uses nodes that do not exist: "
                f"{', '.join(missing)}"
            )
            continue
        out[edge.source].append(edge)
        incoming[edge.target].append(edge)

    starts = [n for n in nodes.values() if n.type == "start"]
    if len(starts) != 1:
        errors.append(f"the flow needs exactly one start node, got {len(starts)}")
    questions = [n for n in nodes.values() if n.is_question]
    if option:
        if questions:
            errors.append("the steps of an answer have no question node: set every is_question to false")
        if any(n.added for n in nodes.values()) or any(e.added for e in flow.edges):
            errors.append("the steps of an answer add nothing to another flow: set every added to false")
    elif pre_answer:
        if len(questions) != 1 or questions[0].type != "decision":
            errors.append(
                "the flow needs exactly one decision node with is_question true (the "
                "question itself)"
            )
        for q in questions:
            if out[q.id]:
                errors.append(
                    f"the question node {q.id} must have no outgoing edges: the answers "
                    "are attached to it later"
                )
        if any(n.added for n in nodes.values()) or any(e.added for e in flow.edges):
            errors.append("the flow before answering adds nothing: set every added to false")
    else:
        if questions:
            errors.append(
                "the resolved flow replaces the question node: no node may have "
                "is_question true"
            )
        if not any(n.added for n in nodes.values()):
            errors.append("mark the nodes the correct answer's mechanism adds with added true")

    terminal = {n.id for n in nodes.values() if n.type == "end" or n.is_question}
    if not terminal:
        errors.append("the flow needs at least one end node")
    entity_ids = {e.id for e in decomposition.entities}
    condition_ids = {c.id for c in decomposition.conditions}
    explicit_conditions = {
        c.id for c in decomposition.conditions if c.source_status == "explicit"
    }
    for node in nodes.values():
        words = len(node.label.split())
        if not node.label.strip():
            errors.append(f"node {node.id} needs a label")
        # The question node gets the question's own words (`with_question_label`).
        elif words > LABEL_WORD_LIMIT and not node.is_question:
            errors.append(f"node {node.id} label has {words} words; at most {MAX_LABEL_WORDS}")
        if node.type != "decision" and node.label.strip().endswith("?"):
            errors.append(
                f"node {node.id} asks a question but is a {node.type} node: only a "
                "decision node asks (and before answering, only one the question states)"
            )
        if node.icon and node.icon not in ICON_KEYS:
            errors.append(f"node {node.id} icon \"{node.icon}\" is not one of the ICON KEYS")
        unknown = [i for i in node.entity_ids if i not in entity_ids]
        if unknown:
            errors.append(f"node {node.id} refers to entities that do not exist: {', '.join(unknown)}")
        if node.condition_id and node.condition_id not in condition_ids:
            errors.append(f"node {node.id} refers to a condition that does not exist: {node.condition_id}")
        if node.type == "end" and out[node.id]:
            errors.append(f"end node {node.id} must have no outgoing edges")
        if node.id not in terminal and not out[node.id]:
            errors.append(f"node {node.id} is a dead end: give it an outgoing edge or make it an end node")
        if node.type == "decision" and not node.is_question:
            branches = out[node.id]
            if len(branches) < 2:
                errors.append(f"decision {node.id} needs two or more outgoing branches")
            # Before answering, a branch rests only on what the question states: a test
            # of a cause it leaves open is the answer, worked out by the model.
            if pre_answer and not option and node.condition_id not in explicit_conditions:
                errors.append(
                    f"decision {node.id} must test a condition the decomposition marks "
                    "explicit (its condition_id); the question does not state this one, "
                    "so leave the decision out and let the flow reach the question node"
                )
            for edge in branches:
                if edge.type not in _SELF_LABELLED and not edge.label.strip():
                    errors.append(
                        f"branch {edge.source}->{edge.target} needs a label stating its condition"
                    )

    if len(starts) == 1:
        reached, todo = {starts[0].id}, [starts[0].id]
        while todo:
            for edge in out[todo.pop()]:
                if edge.target not in reached:
                    reached.add(edge.target)
                    todo.append(edge.target)
        unreachable = [n for n in nodes if n not in reached]
        if unreachable:
            errors.append(f"nodes not reachable from the start: {', '.join(unreachable)}")
    # Every node must be able to reach a terminal (catches cycles without an exit).
    finishing, todo = set(terminal), list(terminal)
    while todo:
        for edge in incoming[todo.pop()]:
            if edge.source not in finishing:
                finishing.add(edge.source)
                todo.append(edge.source)
    stuck = [n for n in nodes if n not in finishing]
    if stuck and terminal:
        errors.append(f"no path to an end node from: {', '.join(stuck)}")

    numbers = invented_numbers(
        source,
        [flow.trigger, *(n.label for n in nodes.values()), *(e.label for e in flow.edges)],
    )
    if numbers:
        errors.append(f"these numbers are not in the question; remove them: {', '.join(numbers)}")
    return errors


def parsed_model(model, parsed: dict) -> tuple[object | None, list[str]]:
    try:
        return model.model_validate(parsed), []
    except ValidationError as exc:
        return None, [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8]
        ]


def _source(doc: dict) -> str:
    paragraph, stem, answers = source_parts(doc)
    return "\n".join([paragraph, stem, *answers])


def flow_errors(doc: dict, decomposition: QuestionDecomposition, parsed: dict) -> list[str]:
    """The gate of a pre-answer flow. It is checked against the decomposition's
    `scenario_view` (what the model was given), and no label may name an entity only an
    answer option mentions."""
    flow, errors = parsed_model(DecisionFlow, parsed)
    if errors:
        return errors
    view = scenario_view(decomposition, doc)
    errors = graph_errors(flow, view, _source(doc), pre_answer=True)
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


def resolution_errors(
    doc: dict,
    decomposition: QuestionDecomposition,
    parsed: dict,
    before: DecisionFlow | None = None,
) -> list[str]:
    """The gate of a resolution. With `before` (the pre-answer flow it continues) it
    also checks `replaced_errors`."""
    resolution, errors = parsed_model(Resolution, parsed)
    if errors:
        return errors
    if before is not None:
        errors += replaced_errors(before, resolution.flow)
    source = "\n".join(
        [
            _source(doc),
            clean_plain((doc.get("prompt") or {}).get("explanation", "")),
            *(clean_plain(f) for f in (doc.get("prompt") or {}).get("feedbacks", [])),
        ]
    )
    errors += graph_errors(resolution.flow, decomposition, source, pre_answer=False)
    n_answers = len((doc.get("prompt") or {}).get("answers", []))
    if sorted(o.index for o in resolution.options) != list(range(n_answers)):
        errors.append(f"options must have one item per answer, with index 0 to {n_answers - 1}")
    correct = set(correct_indices(doc))
    wrong = [
        chr(65 + o.index)
        for o in resolution.options
        if (o.verdict == "correct") != (o.index in correct)
    ]
    if wrong:
        errors.append(
            f"the verdict of option(s) {', '.join(wrong)} does not match the correct answer"
        )
    for o in resolution.options:
        letter = chr(65 + o.index)
        if (o.impact == "success") != (o.verdict == "correct"):
            errors.append(
                f"option {letter}: impact must be \"success\" exactly for the correct answer"
                " (a wrong one is \"partial\" or \"failure\")"
            )
        words = len(o.consequence.split())
        if not words:
            errors.append(f"option {letter}: consequence must be one line of the story")
        elif words > CONSEQUENCE_WORDS_ALLOWED:
            errors.append(
                f"option {letter}: consequence has {words} words, at most {MAX_CONSEQUENCE_WORDS}"
            )
    if not resolution.answer_requirements:
        errors.append("answer_requirements must list what a correct answer has to achieve")
    requirements = set(resolution.answer_requirements)
    for o in resolution.options:
        letter = chr(65 + o.index)
        unknown = [r for r in o.supported_requirements if r not in requirements]
        if unknown:
            errors.append(
                f"option {letter}: supported_requirements must be copied word for word "
                f"from answer_requirements; not found: {'; '.join(unknown)}"
            )
        if o.verdict == "correct" and len(correct) == 1:
            missing = [r for r in resolution.answer_requirements if r not in o.supported_requirements]
            if missing:
                errors.append(
                    f"option {letter} is correct, so it supports every answer requirement; "
                    f"missing: {'; '.join(missing)}"
                )
        elif o.verdict == "correct" and not o.supported_requirements:
            errors.append(
                f"option {letter} is one of the correct answers, so it supports at least "
                "one answer requirement"
            )
    if len(correct) > 1:
        together = {
            r for o in resolution.options if o.index in correct for r in o.supported_requirements
        }
        missing = [r for r in resolution.answer_requirements if r not in together]
        if missing:
            errors.append(
                "the correct answers together support every answer requirement; "
                f"none of them supports: {'; '.join(missing)}"
            )
    if not resolution.rule.strip():
        errors.append("rule must be one line a learner can take to similar questions")
    return errors


def leak_warning(doc: dict, flow: DecisionFlow) -> str:
    """A soft check of a pre-answer flow (never rejects): `leaks.points_at_correct` over
    its node labels. "" when nothing stands out."""
    return points_at_correct(
        [n.label for n in flow.nodes], doc, correct_indices(doc), what="the flow"
    )


def blank_unknown_icons(parsed: dict) -> dict:
    """A reply (a flow, or a resolution holding one under "flow") whose node icons that
    are not ICON KEYS are set to "": an icon is optional ("" when none fits), so a
    made-up key (such as a view name) is no reason to ask again, and three such replies
    would fail the step. A reply of the wrong shape is returned as it is."""
    graph = parsed.get("flow") if isinstance(parsed.get("flow"), dict) else parsed
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if isinstance(nodes, list):
        for node in nodes:
            if isinstance(node, dict) and isinstance(node.get("icon"), str) and node["icon"] and node["icon"] not in ICON_KEYS:
                logger.info("dropped unknown flow icon %r of node %s", node["icon"], node.get("id"))
                node["icon"] = ""
    return parsed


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
        if n.get("id") not in touched
        and n.get("id") not in questions
        and n.get("type") != "start"
    }
    if len(kept_edges) == len(edges) and not cut:
        return parsed
    logger.info("pruned %d edge(s) and %d node(s) after the question node",
                len(edges) - len(kept_edges), len(cut))
    return {
        **parsed,
        "nodes": [n for n in nodes if n.get("id") not in cut],
        "edges": [e for e in kept_edges if e.get("source") not in cut and e.get("target") not in cut],
    }


def replaced_errors(before: DecisionFlow, after: DecisionFlow) -> list[str]:
    """What a resolved flow must do with the pre-answer flow it continues: keep the
    start and the nodes the learner chose after, and replace, not double, a decision
    the correct mechanism changes (a pre-answer decision that gets added branches keeps
    no branch of its own; the old path would otherwise sit next to its fix). A decision
    the learner chose after that gets only one added branch, and whose other branches
    each go straight to an end node (a case outside the question, such as "not routine:
    not this scenario"), is continued, not changed: that branch takes the place of its
    edge to the question node, and the dead ends stay as the learner saw them (dropping
    them would leave a decision of one branch). An old branch that leads through any
    step, the problem path, is still refused."""
    errors = []
    questions = {n.id for n in before.nodes if n.is_question}
    kept = {n.id for n in after.nodes}
    needed = [n.id for n in before.nodes if n.type == "start"]
    chose_after = {e.source for e in before.edges if e.target in questions}
    needed += [e.source for e in before.edges if e.target in questions]
    missing = [i for i in dict.fromkeys(needed) if i not in kept]
    if missing:
        errors.append(
            f"keep the start and the nodes the learner chose after: {', '.join(missing)}"
        )
    decisions = {n.id for n in before.nodes if n.type == "decision" and not n.is_question}
    ends = {n.id for n in after.nodes if n.type == "end" and not n.added}
    for node_id in sorted(decisions & kept):
        branches = [e for e in after.edges if e.source == node_id]
        old = [e for e in branches if not e.added]
        added = [e for e in branches if e.added]
        if node_id in chose_after and len(added) == 1 and all(e.target in ends for e in old):
            continue
        if old and added:
            errors.append(
                f"decision {node_id} gets new branches from the correct answer, so it "
                f"keeps none of its old ones: remove {', '.join(f'{e.source}->{e.target}' for e in old)} "
                "(or mark a branch it still has as added) and leave out the path only "
                "the old branch led to"
            )
    return errors


def prune_replaced(parsed: dict) -> dict:
    """A resolution reply without the pre-answer nodes its flow no longer reaches (the
    path the correct mechanism replaced, once the model removed the branch into it), so
    the model need not delete each of them. Added nodes always stay, so a fix that is
    not connected is still reported by the gate. A reply of the wrong shape is returned
    as it is."""
    flow = parsed.get("flow")
    if not isinstance(flow, dict):
        return parsed
    nodes, edges = flow.get("nodes"), flow.get("edges")
    if not (isinstance(nodes, list) and isinstance(edges, list)):
        return parsed
    if not all(isinstance(n, dict) for n in nodes) or not all(isinstance(e, dict) for e in edges):
        return parsed
    starts = [n.get("id") for n in nodes if n.get("type") == "start"]
    if len(starts) != 1:
        return parsed
    reached, todo = set(starts), list(starts)
    while todo:
        current = todo.pop()
        for edge in edges:
            if edge.get("source") == current and edge.get("target") not in reached:
                reached.add(edge.get("target"))
                todo.append(edge.get("target"))
    cut = {n.get("id") for n in nodes if n.get("id") not in reached and n.get("added") is not True}
    if not cut:
        return parsed
    logger.info("pruned %d replaced node(s) from the resolution", len(cut))
    return {
        **parsed,
        "flow": {
            **flow,
            "nodes": [n for n in nodes if n.get("id") not in cut],
            "edges": [e for e in edges if e.get("source") not in cut and e.get("target") not in cut],
        },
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
RESOLVE_CODE_VERSION = "5"
# A consequence is one line of the story, like the story's own lines (`story.py`). The
# prompt asks for at most MAX_CONSEQUENCE_WORDS (a change to it outdates every
# resolution); the gate allows CONSEQUENCE_WORDS_ALLOWED, since a model asked for 25
# writes up to the line and now and then a word past it.
MAX_CONSEQUENCE_WORDS = 25
CONSEQUENCE_WORDS_ALLOWED = 30


def story_block(place: dict | None) -> str:
    """Where the question sits in the game's story (what `game.domain.story_of`
    returned): the company, the chapter with its people and the stage, so a
    consequence reads as a moment of that story."""
    place = place or {}
    lines = [f"STORY: {COMPANY}. {COMPANY_INTRO}"]
    scenario = BY_KEY.get(place.get("scenario") or "")
    if scenario is not None:
        lines.append(f'Chapter "{scenario.title}": {scenario.intro}')
        if scenario.cast:
            lines.append(f"People: {people(scenario)}")
    stage = next((s for s in STAGES if s.key == place.get("stage")), None)
    if stage is not None:
        lines.append(f"Stage {stage.title}: {stage.description}")
    return "\n".join(lines)


def flow_messages(q: KeyFreeQuestion, decomposition: QuestionDecomposition) -> tuple[str, str]:
    """The (system, user) messages that draw the pre-answer flow of a question."""
    user = (
        f"{_question_block(q)}\n\n"
        f"DECOMPOSITION:\n{compact(scenario_view(decomposition, q))}"
    )
    return _system(_FLOW_SYSTEM, DecisionFlow), user


def flow_input_key(doc: dict, decomposition: QuestionDecomposition) -> str:
    """The input key of the pre-answer flow drawn from `decomposition` (`step_key.py`)."""
    return step_key(FLOW_CODE_VERSION, *flow_messages(key_free(doc), decomposition))


def resolve_messages(
    doc: dict, decomposition: QuestionDecomposition, flow: DecisionFlow, place: dict | None
) -> tuple[str, str]:
    """The (system, user) messages that resolve `doc` after `flow`, with the story the
    consequences are set in (`place`, what `game.domain.story_of` returned; None or
    empty without a chapter); 422 unless its key is playable (one correct answer, or
    several on a multi-select question; a job does not retry it). A multi-select
    question gets `MULTI_RESOLVE_NOTE` appended; a single-answer question's messages
    are the same as before multi-select existed, so their input keys did not change."""
    # Not just `has_valid_key`: a single-answer question is resolved whatever its
    # number of answers, as before multi-select (the game serves at most
    # GAME_MAX_ANSWERS), so no stored resolution became unprocessable.
    if len(correct_indices(doc)) != 1 and not has_valid_key(doc):
        raise NotProcessable(
            "the resolution needs exactly one correct answer, or several on a multi-select question"
        )
    questions = {n.id for n in flow.nodes if n.is_question}
    before = flow.model_copy(deep=True)
    before.nodes = [n for n in before.nodes if n.id not in questions]
    before.edges = [e for e in before.edges if e.target not in questions and e.source not in questions]
    chose_after = [e.source for e in flow.edges if e.target in questions]
    user = (
        f"{key_block(doc)}\n\n"
        f"DECOMPOSITION:\n{compact(decomposition)}\n\n"
        f"FLOW BEFORE ANSWERING (without the question node):\n{compact(before)}\n\n"
        f"THE LEARNER CHOSE AN ANSWER AFTER: {', '.join(chose_after) or '(the start)'}\n\n"
        f"{story_block(place)}"
    )
    system = _system(_RESOLVE_SYSTEM, Resolution).replace(
        "{{CONSEQUENCE_WORDS}}", str(MAX_CONSEQUENCE_WORDS)
    )
    correct = correct_indices(doc)
    if len(correct) > 1:
        system += multi_note(MULTI_RESOLVE_NOTE, correct)
    return system, user


def resolve_input_key(
    doc: dict, decomposition: QuestionDecomposition, flow: DecisionFlow, place: dict | None
) -> str | None:
    """The input key of the resolution that continues `flow` (`step_key.py`)."""
    return key_or_none(
        lambda: step_key(
            RESOLVE_CODE_VERSION, *resolve_messages(doc, decomposition, flow, place)
        )
    )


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
    system, user = flow_messages(key_free(doc), decomposition)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="flow",
        validate=lambda parsed: flow_errors(doc, decomposition, parsed),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=DecisionFlow,
        label=doc.get("_id"),
        transform=lambda parsed: prune_after_question(blank_unknown_icons(parsed)),
    )
    flow = with_question_label(DecisionFlow.model_validate(parsed), doc)
    warning = leak_warning(doc, flow)
    if warning:
        logger.info("flow of %s: %s", doc.get("_id"), warning)
    return flow, meta


async def resolve_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    flow: DecisionFlow,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    place: dict | None,
) -> tuple[Resolution, CallMeta]:
    """The resolution of one question: needs a playable key (`has_valid_key`; 422
    otherwise, which a job does not retry). `place` sets its consequences in the story."""
    system, user = resolve_messages(doc, decomposition, flow, place)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="resolution",
        validate=lambda parsed: resolution_errors(doc, decomposition, parsed, before=flow),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=Resolution,
        label=doc.get("_id"),
        transform=lambda parsed: prune_replaced(blank_unknown_icons(parsed)),
    )
    return Resolution.model_validate(parsed), meta


async def _record(
    store: DecompositionRepository, doc: dict
) -> tuple[dict, QuestionDecomposition]:
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    return record, decomposition


async def _conditional_set(
    store: DecompositionRepository, record: dict, fields: dict
) -> DecompositionRecord:
    # Conditional on the record not having been rewritten meanwhile: the flow references
    # the ids of the decomposition that was sent.
    stored = await store.set_if_unchanged(
        record, fields, conflict="decomposition changed while the flow was written; retry"
    )
    return DecompositionRecord(**stored)


async def flow_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the pre-answer flow of a decomposed question; its resolution goes with
    the old flow. 404 when the question has no current decomposition."""
    record, decomposition = await _record(store, doc)
    flow, meta = await flow_item(llm, doc, decomposition, model_id, max_tokens)
    return await _conditional_set(
        store,
        record,
        {
            "flow": flow.model_dump(),
            "flow_ica": meta.model_dump(),
            "flow_input_key": flow_input_key(doc, decomposition),
            "resolution": None,
            "resolution_ica": None,
            "resolution_input_key": None,
            **NO_PLAYOUT,
        },
    )


async def resolve_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    place: dict | None,
) -> DecompositionRecord:
    """Write the resolution of a question that has a current flow (404 otherwise).
    `place` is where the story puts the question (`game.domain.story_of`)."""
    record, decomposition = await _record(store, doc)
    if not has_flow(record):
        raise MissingInput("question has no current flow")
    flow = DecisionFlow.model_validate(record["flow"])
    resolution, meta = await resolve_item(
        llm, doc, decomposition, flow, model_id, max_tokens, place=place
    )
    return await _conditional_set(
        store,
        record,
        {
            "resolution": resolution.model_dump(),
            "resolution_ica": meta.model_dump(),
            "resolution_input_key": resolve_input_key(doc, decomposition, flow, place),
            **NO_PLAYOUT,
        },
    )


def mermaid(flow: DecisionFlow, answers: list[str] | None = None) -> str:
    """The flow as a Mermaid `flowchart TD`, for reading it in any Mermaid viewer.
    With `answers` the question node gets one dotted edge per answer."""
    shapes = {
        "start": ("([", "])"),
        "end": ("([", "])"),
        "decision": ("{", "}"),
        "input": ("[/", "/]"),
        "output": ("[/", "/]"),
        "human_review": ("[[", "]]"),
        "process": ("[", "]"),
    }

    def text(label: str) -> str:
        return '"' + label.replace('"', "'") + '"'

    lines = ["flowchart TD"]
    for node in flow.nodes:
        left, right = shapes[node.type]
        lines.append(f"  {node.id}{left}{text(node.label)}{right}")
    for edge in flow.edges:
        arrow = "==>" if edge.added else "-->"
        label = edge.label or (edge.type if edge.type != "next" else "")
        lines.append(f"  {edge.source} {arrow}{'|' + text(label) + '|' if label else ''} {edge.target}")
    for node in flow.nodes:
        if node.is_question and answers:
            for i, answer in enumerate(answers):
                short = " ".join(answer.split()[:8]) + ("..." if len(answer.split()) > 8 else "")
                lines.append(f"  {node.id} -.-> opt{i}[{text(chr(65 + i) + '. ' + short)}]")
    added = [n.id for n in flow.nodes if n.added]
    if added:
        lines.append("  classDef added stroke-width:3px")
        lines.append(f"  class {','.join(added)} added")
    return "\n".join(lines)
