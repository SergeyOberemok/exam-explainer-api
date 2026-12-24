"""A flow of nodes and edges, whichever step drew it (`steps/flow.py`, `steps/option_flows.py`):
its checklist, its icons and its Mermaid form."""

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable

from claude_exam.api.catalogs.icons import ICON_KEYS, PICKABLE
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.schemas import (
    DecisionFlow,
    FlowEdge,
    FlowNode,
    OptionFlow,
    QuestionDecomposition,
    Visualization,
)
from claude_exam.api.questions.domain import letter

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


class _Graph:
    """A flow's nodes by id, with the edges between them; `errors` names what does not fit
    together (an id used twice, an edge to nowhere)."""

    def __init__(self, flow: DecisionFlow) -> None:
        self.errors: list[str] = []
        self.nodes: dict[str, FlowNode] = {}
        for node in flow.nodes:
            if node.id in self.nodes:
                self.errors.append(f"node id {node.id!r} is used twice")
            self.nodes[node.id] = node
        if len(self.nodes) > MAX_NODES:
            self.errors.append(f"at most {MAX_NODES} nodes, got {len(self.nodes)}")
        self.out: dict[str, list[FlowEdge]] = defaultdict(list)
        self.incoming: dict[str, list[FlowEdge]] = defaultdict(list)
        for edge in flow.edges:
            missing = [n for n in (edge.source, edge.target) if n not in self.nodes]
            if missing:
                self.errors.append(
                    f"edge {edge.source}->{edge.target} uses nodes that do not exist: {', '.join(missing)}"
                )
                continue
            self.out[edge.source].append(edge)
            self.incoming[edge.target].append(edge)
        self.starts = [n for n in self.nodes.values() if n.type == "start"]
        self.questions = [n for n in self.nodes.values() if n.is_question]
        # Where a path may stop.
        self.terminal = {n.id for n in self.nodes.values() if n.type == "end" or n.is_question}


def closure(first: Iterable[str], following: Callable[[str], Iterable[str]]) -> set[str]:
    """Every node reached from `first` by `following`, `first` included."""
    reached = set(first)
    todo = list(reached)
    while todo:
        for node in following(todo.pop()):
            if node not in reached:
                reached.add(node)
                todo.append(node)
    return reached


def _question_errors(flow: DecisionFlow, graph: _Graph, option: bool) -> list[str]:
    """The question node: exactly one before answering, none in the steps of an answer."""
    errors: list[str] = []
    if option:
        if graph.questions:
            errors.append("the steps of an answer have no question node: set every is_question to false")
    else:
        if len(graph.questions) != 1 or graph.questions[0].type != "decision":
            errors.append(
                "the flow needs exactly one decision node with is_question true (the question itself)"
            )
        errors += [
            f"the question node {q.id} must have no outgoing edges: the answers are attached to it later"
            for q in graph.questions
            if graph.out[q.id]
        ]
    if any(n.added for n in graph.nodes.values()) or any(e.added for e in flow.edges):
        errors.append(
            "the steps of an answer add nothing to another flow: set every added to false"
            if option
            else "the flow before answering adds nothing: set every added to false"
        )
    return errors


def _branch_errors(node: FlowNode, branches: list[FlowEdge], explicit: set[str] | None) -> list[str]:
    """A decision's branches. `explicit`: the conditions the question states (None: any
    condition may be tested)."""
    errors: list[str] = []
    if len(branches) < 2:
        errors.append(f"decision {node.id} needs two or more outgoing branches")
    # Before answering, a branch rests only on what the question states: a test
    # of a cause it leaves open is the answer, worked out by the model.
    if explicit is not None and node.condition_id not in explicit:
        errors.append(
            f"decision {node.id} must test a condition the decomposition marks "
            "explicit (its condition_id); the question does not state this one, "
            "so leave the decision out and let the flow reach the question node"
        )
    errors += [
        f"branch {edge.source}->{edge.target} needs a label stating its condition"
        for edge in branches
        if edge.type not in _SELF_LABELLED and not edge.label.strip()
    ]
    return errors


def _node_errors(graph: _Graph, decomposition: QuestionDecomposition, option: bool) -> list[str]:
    """Each node: its label, icon, references and edges."""
    errors: list[str] = []
    entity_ids = {e.id for e in decomposition.entities}
    condition_ids = {c.id for c in decomposition.conditions}
    explicit = {c.id for c in decomposition.conditions if c.source_status == "explicit"}
    for node in graph.nodes.values():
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
        if node.type == "end" and graph.out[node.id]:
            errors.append(f"end node {node.id} must have no outgoing edges")
        if node.id not in graph.terminal and not graph.out[node.id]:
            errors.append(f"node {node.id} is a dead end: give it an outgoing edge or make it an end node")
        if node.type == "decision" and not node.is_question:
            errors += _branch_errors(node, graph.out[node.id], None if option else explicit)
    return errors


def _path_errors(graph: _Graph) -> list[str]:
    """Whether every node lies on a path from the start to where a path may stop."""
    errors: list[str] = []
    if len(graph.starts) == 1:
        reached = closure([graph.starts[0].id], lambda n: (e.target for e in graph.out[n]))
        unreachable = [n for n in graph.nodes if n not in reached]
        if unreachable:
            errors.append(f"nodes not reachable from the start: {', '.join(unreachable)}")
    # Catches cycles without an exit.
    finishing = closure(graph.terminal, lambda n: (e.source for e in graph.incoming[n]))
    stuck = [n for n in graph.nodes if n not in finishing]
    if stuck and graph.terminal:
        errors.append(f"no path to an end node from: {', '.join(stuck)}")
    return errors


def graph_errors(
    flow: DecisionFlow, decomposition: QuestionDecomposition, source: str, *, option: bool = False
) -> list[str]:
    """The flow checklist of the spec as sentences the model can act on (empty when the
    flow passes). The flow before answering ends in one question node and branches only on
    conditions the question states; the steps of one answer (`option`) have no question
    node, and their decisions are the answer's own checks. Nothing is `added` in either."""
    graph = _Graph(flow)
    if not graph.nodes:
        return ["the flow has no nodes"]
    errors = list(graph.errors)
    if len(graph.starts) != 1:
        errors.append(f"the flow needs exactly one start node, got {len(graph.starts)}")
    errors += _question_errors(flow, graph, option)
    if not graph.terminal:
        errors.append("the flow needs at least one end node")
    errors += _node_errors(graph, decomposition, option)
    errors += _path_errors(graph)
    numbers = invented_numbers(
        source,
        [flow.trigger, *(n.label for n in graph.nodes.values()), *(e.label for e in flow.edges)],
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
                lines.append(f"  {node.id} -.-> opt{i}[{text(letter(i) + '. ' + short)}]")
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
