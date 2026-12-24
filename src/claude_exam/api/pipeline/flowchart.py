"""A flow of nodes and edges, whichever step drew it (`steps/flow.py`, `steps/option_flows.py`):
its checklist, its icons and its Mermaid form."""

import logging
from collections import defaultdict

from claude_exam.api.catalogs.icons import ICON_KEYS, PICKABLE
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.schemas import DecisionFlow, OptionFlow, QuestionDecomposition, Visualization

logger = logging.getLogger(__name__)

MAX_NODES = 14

# The prompt asks for labels of at most MAX_LABEL_WORDS words; the gate allows a few
# more, because a model cannot count words exactly and an 11-word label is no fault
# worth three replies.
MAX_LABEL_WORDS = 10

LABEL_WORD_LIMIT = 14

# Edge types that name their own branch; a `custom` or `next` branch of a decision
# needs a label.
_SELF_LABELLED = frozenset({"yes", "no", "unknown", "approved", "rejected"})


def icon_keys() -> str:
    """The icon catalog as a prompt block: the keys a node's `icon` may take (the
    pickable ones: a registry-only key is never offered, so adding one keeps the input
    keys of every step whose prompt holds this block)."""
    catalog = "\n".join(f"- {icon.key}: {icon.meaning}" for icon in PICKABLE)
    return f"ICON KEYS (the only values icon may have):\n{catalog}"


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
                f"edge {edge.source}->{edge.target} uses nodes that do not exist: {', '.join(missing)}"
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
                "the flow needs exactly one decision node with is_question true (the question itself)"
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
            errors.append("the resolved flow replaces the question node: no node may have is_question true")
        if not any(n.added for n in nodes.values()):
            errors.append("mark the nodes the correct answer's mechanism adds with added true")

    terminal = {n.id for n in nodes.values() if n.type == "end" or n.is_question}
    if not terminal:
        errors.append("the flow needs at least one end node")
    entity_ids = {e.id for e in decomposition.entities}
    condition_ids = {c.id for c in decomposition.conditions}
    explicit_conditions = {c.id for c in decomposition.conditions if c.source_status == "explicit"}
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
            errors.append(f'node {node.id} icon "{node.icon}" is not one of the ICON KEYS')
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
                    errors.append(f"branch {edge.source}->{edge.target} needs a label stating its condition")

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


def blank_unknown_icons(parsed: dict) -> dict:
    """A reply (a flow, or an object holding one under "flow") whose node icons that
    are not ICON KEYS are set to "": an icon is optional ("" when none fits), so a
    made-up key (such as a view name) is no reason to ask again, and three such replies
    would fail the step. A reply of the wrong shape is returned as it is."""
    graph = parsed.get("flow") if isinstance(parsed.get("flow"), dict) else parsed
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if isinstance(nodes, list):
        for node in nodes:
            if (
                isinstance(node, dict)
                and isinstance(node.get("icon"), str)
                and node["icon"]
                and node["icon"] not in ICON_KEYS
            ):
                logger.info("dropped unknown flow icon %r of node %s", node["icon"], node.get("id"))
                node["icon"] = ""
    return parsed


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


def as_flow(option: OptionFlow) -> DecisionFlow:
    """One answer's steps as a `DecisionFlow` (what `flow.graph_errors`, `flow.mermaid`
    and the game's `game_flow` read): a `decision_flow` view when it branches, else a
    `process_flow`."""
    branches = any(n.type == "decision" for n in option.nodes)
    return DecisionFlow(
        visualization=Visualization(
            primary="decision_flow" if branches else "process_flow",
            secondary=[],
            reason="",
        ),
        trigger=option.trigger,
        nodes=option.nodes,
        edges=option.edges,
    )
