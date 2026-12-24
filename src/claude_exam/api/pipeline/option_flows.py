"""The steps of each answer, drawn as a small flow (one model call, key-free).

Next to the pre-answer flow (the situation, `flow.py`) and the review (the fix,
after answering), the game shows on each answer card what that answer would have the
team do: its steps as nodes and edges, from the first action to what the steps
produce. The player reads them BEFORE answering, so they must describe, never judge:

- the model gets the key-free question (`question_view.key_free`: scenario, stem,
  answers as neutral candidates) and the decomposition's entities and unjudged
  `answer_options`; never the key, the feedback or the explanation;
- one call draws every answer, so the level of detail stays the same across them;
- the gate (`option_flows_errors`) refuses, as sentences the model can act on:
  - a graph that breaks the flow checklist (`flow.graph_errors` in its `option` mode:
    one start, edges that resolve, everything reachable, every path to an end node,
    decisions with labelled branches, short labels, catalog icons, no question node,
    nothing `added`), or a number that the scenario, the stem and its own answer do not
    give (so no diagram quotes another answer's threshold);
  - a diagram outside `MIN_NODES`..`MAX_NODES`, diagrams whose sizes differ by more
    than `MAX_SPREAD`, or one diagram longer than all the others (a detailed correct
    answer next to thin wrong ones would point at it; the rule is the same for every
    answer, so the gate never needs the key);
  - one diagram that is the only one with a decision (a lone check singles an answer
    out the same way; none, or two or more, are fine);
  - a verdict or outcome word (`VERDICT_WORDS`: correct, best, fixes, solves, fails,
    reliable, ...) that the scenario, the stem and the answer itself do not use;
  - a diagram that names a part only another answer names, or repeats another
    answer's text (diagrams do not compare);
  - an answer letter.
  Before the gate, `_repaired` clears `is_question` / `added` and unknown icons in
  code (they mean nothing here; asking again for them only costs a reply).
- `option_flows_warnings` is the soft check (dry run, report): the caller passes the
  correct indices, and it says when a correct answer's diagram stands out by its size or
  its decisions.

It reads the decomposition only, so only writing a decomposition clears it
(`decompose.NO_OPTION_FLOWS`); stored on the `question_decomposition` record. It is
optional for the game (`hold.OPTIONAL_STAGES`): compose puts it into
`public.tools[i].steps` when there.
"""

import json
import logging
import re

from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decompose import read_decomposition, source_parts
from claude_exam.api.pipeline.errors import MissingInput
from claude_exam.api.pipeline.flow import (
    blank_unknown_icons,
    graph_errors,
    icon_keys,
    parsed_model,
)
from claude_exam.api.pipeline.leaks import (
    MIN_ANSWER_CHARS,
    answer_only_entities,
    names_entity,
    names_in,
)
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, key_free
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.schemas.decomposition import (
    DecisionFlow,
    DecompositionRecord,
    OptionFlow,
    OptionFlows,
    QuestionDecomposition,
    Visualization,
)
from claude_exam.api.text import normalize

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply (the
# prompt is in the input key, `step_key.py`).
CODE_VERSION = "2"
MAX_ATTEMPTS = 3
MIN_NODES = 3
MAX_NODES = 7
# The largest diagram of a question has at most this many nodes more than its smallest.
MAX_SPREAD = 2
# The prompt asks for less than the gate allows (`flow.LABEL_WORD_LIMIT`).
PROMPT_LABEL_WORDS = 8

# Words that judge a strategy or tell its outcome. A diagram may use one only when the
# scenario, the stem or its own answer does ("a fallback when the call fails").
VERDICT_WORDS: tuple[str, ...] = (
    r"correct(?:ly)?",
    r"incorrect(?:ly)?",
    r"wrong(?:ly)?",
    r"right answer",
    r"best",
    r"better",
    r"worse",
    r"optimal(?:ly)?",
    r"ideal(?:ly)?",
    r"recommended",
    r"preferred",
    # "fixed" only as a verb or predicate: see `_FIXED_VERDICT`.
    r"fix(?:es)?",
    r"solv(?:e|es|ed|ing)",
    r"solution",
    r"resolv(?:e|es|ed)",
    r"succe(?:ed|eds|eded|ss|ssful|ssfully)",
    r"fail(?:s|ed|ing|ure|ures)?",
    r"(?:in)?effective(?:ly)?",
    r"reliabl(?:e|y)",
    r"guarantee(?:s|d)?",
    r"problem solved",
)
_VERDICT = [re.compile(rf"\b{w}\b", re.IGNORECASE) for w in VERDICT_WORDS]
# "fixed" judges only as a verb or a predicate ("the bug is fixed", "they fixed it");
# before a noun it means unchanging ("a thick, fixed checklist", "one fixed order form").
_FIXED_VERDICT = re.compile(
    r"\b(?:is|are|was|were|be|been|being|get|gets|got|gotten|has|have|had|now|finally)"
    r"\s+(?:(?:\w+ly|now|already|been|then)\s+)?fixed\b"
    r"|\bfixed\s+(?:it|them|this|that|these|those|the|a|an|its|their|by|with|now)\b",
    re.IGNORECASE,
)
_FIXED = re.compile(r"\bfixed\b", re.IGNORECASE)
# What lets a text use "fix", "fixes" or "fixed": the scenario using any of them.
_FIX_ANY = re.compile(r"\bfix(?:es|ed)?\b", re.IGNORECASE)
# Each verdict pattern with what lets a text use it (the same pattern but for "fix").
_VERDICT_ALLOWED = [(p, _FIX_ANY if p.pattern == r"\bfix(?:es)?\b" else p) for p in _VERDICT]
# A grade named as such, not a verdict: "mark each dish pass or fail", "a pass/fail check".
_PASS_OR_FAIL = re.compile(
    r"\bpass(?:es|ed)?\s*(?:or|/|-|and)\s*fail(?:s|ed)?\b"
    r"|\bfail(?:s|ed)?\s*(?:or|/|-|and)\s*pass(?:es|ed)?\b",
    re.IGNORECASE,
)
# "Option B", "answer C": a diagram is about its own answer, never about another.
_LETTERS = re.compile(r"\b(?i:option|answer|choice|strategy)s? +[A-J]\b")

_SYSTEM = """\
You draw the steps of each answer of one multiple-choice question of an exam about \
Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and \
agent design. A learner sees these diagrams BEFORE answering, one on each answer card, \
to understand what each answer would have the team do. You are not told which answer is \
correct, and no diagram may hint at it.

You get the scenario and the question, the answers, what each answer proposes and the \
question's entities.

WHAT EACH DIAGRAM SHOWS
- Only the steps that applying THIS answer in this scenario takes, in order: the start \
node is where applying it begins, then what is done, read, produced or checked, then \
end node(s).
- An end node states what the steps produce or where they stop ("Plan ready for \
review"), never whether that solves the problem, how well it works, or what happens \
to the team afterwards.
- Describe, do not judge: no verdict, no comparison with other answers, no words such \
as correct, wrong, best, better, fixes, solves, succeeds, fails, effective, reliable, \
guaranteed.
- Draw each answer from its own text only: never name a tool, part or mechanism that \
only another answer mentions.
- Draw every answer at the same level of detail: {{MIN_NODES}} to {{MAX_NODES}} nodes \
each, no diagram more than {{MAX_SPREAD}} nodes longer than another, and no single \
diagram longer than all the others (the longest size is shared by at least two). A \
short answer gets its few steps spelled out; a long one is summarised.
- A decision node is a check the answer itself sets up, phrased as a question, with two \
or more branches; draw none the answer does not imply.
- Do not add facts, numbers, thresholds or actors the question does not give.

FLOW RULES
- Node types: start (where applying the answer begins), process (an action), decision \
(a check with branches), input (information a step needs), output (a result), \
human_review (human judgment or approval), end (where the steps stop).
- Exactly one start node per diagram; every node reachable from it; every path ends in \
an end node; no dead ends, no edge to a node that does not exist.
- Labels are short (at most {{LABEL_WORDS}} words), concrete, in plain words. Only a \
decision node ends with "?".
- Edges go from "source" to "target" (node ids n1, n2, ... in each diagram), each with \
a type (yes, no, unknown, approved, rejected, custom, next); a custom or next branch of \
a decision needs a label stating its condition.
- entity_ids name the entities (from ENTITIES) a node shows. condition_id is "". \
source_status: "explicit" when the answer states the step, "inferred" when it only \
connects the steps. is_question and added are always false.
- trigger: what starts applying this answer, in a few words.
- icon is the key of the ICON KEYS entry that best shows what the step is or does; "" \
only when none fits.
- Never refer to an answer by its letter.

{{ICONS}}

WRITE one item per answer, same order (A is index 0).

{{OUTPUT}}\
"""


def decode_options(parsed: dict) -> dict:
    """A reply whose "options" came as a JSON-encoded string, with the list decoded: a
    model asked to repair its reply tends to send it that way (seen with ICA), and the
    content is fine. Anything else is returned as it is (the gate names the fault)."""
    options = parsed.get("options")
    if not isinstance(options, str):
        return parsed
    try:
        decoded = json.loads(options)
    except ValueError:
        return parsed
    return {**parsed, "options": decoded} if isinstance(decoded, list) else parsed


def messages(q: KeyFreeQuestion, decomposition: QuestionDecomposition) -> tuple[str, str]:
    """The (system, user) messages that draw the steps of every answer of a question,
    from the key-free view and the decomposition (the same for every kind of question:
    the key never enters them)."""
    output = (
        "OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every "
        "field present ([] for an empty list), no markdown fences, no prose:\n" + schema_skeleton(OptionFlows)
    )
    system = (
        _SYSTEM.replace("{{MIN_NODES}}", str(MIN_NODES))
        .replace("{{MAX_NODES}}", str(MAX_NODES))
        .replace("{{MAX_SPREAD}}", str(MAX_SPREAD))
        .replace("{{LABEL_WORDS}}", str(PROMPT_LABEL_WORDS))
        .replace("{{ICONS}}", icon_keys())
        .replace("{{OUTPUT}}", output)
    )
    paragraph, stem, answers = source_parts(q)
    blocks = []
    if paragraph:
        blocks.append(f"SCENARIO (background):\n{paragraph}")
    blocks.append(f"QUESTION:\n{stem}")
    blocks.append("ANSWERS:\n" + "\n".join(f"  {chr(65 + i)}. {a}" for i, a in enumerate(answers)))
    proposals = "\n".join(
        f"  {chr(65 + o.index)}: {o.mechanism}"
        + (f" (entities: {', '.join(o.entity_ids)})" if o.entity_ids else "")
        for o in sorted(decomposition.answer_options, key=lambda o: o.index)
    )
    blocks.append(f"WHAT EACH ANSWER PROPOSES:\n{proposals}")
    entities = [
        {"id": e.id, "name": e.name, "type": e.type, "aliases": list(e.aliases)}
        for e in decomposition.entities
    ]
    blocks.append(f"ENTITIES:\n{json.dumps(entities, ensure_ascii=False, separators=(',', ':'))}")
    return system, "\n\n".join(blocks)


def input_key(doc: dict, decomposition: QuestionDecomposition) -> str:
    """The input key of the answer steps drawn from `decomposition` (`step_key.py`)."""
    return step_key(CODE_VERSION, *messages(key_free(doc), decomposition))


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


def _texts(option: OptionFlow) -> list[tuple[str, str]]:
    """Every text of one diagram a player reads, as (where, text)."""
    return [
        ("trigger", option.trigger),
        *((f"node {n.id}", n.label) for n in option.nodes),
        *((f"edge {e.source}->{e.target}", e.label) for e in option.edges),
    ]


def verdict_words(text: str, allowed: str) -> list[str]:
    """The verdict or outcome words of `text` that `allowed` does not use. "fixed"
    before a noun and "pass or fail" as a grade are not verdicts."""
    text = _PASS_OR_FAIL.sub(" ", text)
    found = []
    for pattern, allowed_by in _VERDICT_ALLOWED:
        match = pattern.search(text)
        if match and not allowed_by.search(allowed):
            found.append(match.group(0))
    match = _FIXED_VERDICT.search(text)
    if match and not _FIX_ANY.search(allowed):
        found.append(_FIXED.search(match.group(0)).group(0))
    return found


def cross_answer_errors(
    q: KeyFreeQuestion, decomposition: QuestionDecomposition, option: OptionFlow
) -> list[str]:
    """Why one answer's diagram draws on another answer ([] when it does not): it may
    not name an entity only other answers name, nor repeat another answer's text or what
    it proposes. What the scenario, the stem and its own answer name may be said."""
    answers = [normalize(a) for a in q.answers]
    if not 0 <= option.index < len(answers):
        return []
    own = answers[option.index]
    others = [i for i in range(len(answers)) if i != option.index]
    scenario = normalize(f"{q.paragraph}\n{q.stem}")
    entities = [
        e
        for e in answer_only_entities(decomposition, q)
        if any(names_in(e, answers[i]) for i in others) and not names_in(e, own)
    ]
    mechanisms = {o.index: normalize(o.mechanism) for o in decomposition.answer_options}
    phrases = [
        p
        for i in others
        for p in (answers[i], mechanisms.get(i, ""))
        if len(p) >= MIN_ANSWER_CHARS and p not in scenario and p not in own
    ]
    letter = chr(65 + option.index)
    errors = []
    for where, text in _texts(option):
        named = names_entity(text, entities)
        if named:
            reason = f"names {named!r}, which only another answer mentions"
        elif any(p in normalize(text) for p in phrases):
            reason = "repeats what another answer proposes"
        else:
            continue
        errors.append(f"answer {letter} {where} {reason}: draw each answer from its own text only")
    # A node's entity_ids reach the card too (its cast icons), so they follow the
    # same rule as the labels.
    foreign = {e.id: e.name for e in entities}
    for node in option.nodes:
        for entity_id in node.entity_ids:
            if entity_id in foreign:
                errors.append(
                    f"answer {letter} node {node.id} lists entity {entity_id} "
                    f"({foreign[entity_id]!r}), which only another answer mentions: "
                    "list only entities of the scenario, the stem or this answer"
                )
    return errors


def option_flows_errors(doc: dict, decomposition: QuestionDecomposition, parsed: dict) -> list[str]:
    """The gate of the answer steps, as sentences the model can act on (empty when they
    pass). See the module doc for the rules."""
    flows, errors = parsed_model(OptionFlows, parsed)
    if errors:
        return errors
    q = key_free(doc)
    count = len(q.answers)
    if sorted(o.index for o in flows.options) != list(range(count)):
        return [f"options must have one item per answer, with index 0 to {count - 1}"]
    paragraph, stem, answers = source_parts(q)
    for option in flows.options:
        letter = chr(65 + option.index)
        # Numbers only from the scenario, the stem and this answer.
        source = "\n".join([paragraph, stem, answers[option.index]])
        errors += [
            f"answer {letter}: {e}"
            for e in graph_errors(as_flow(option), decomposition, source, pre_answer=False, option=True)
        ]
        nodes = len(option.nodes)
        if not MIN_NODES <= nodes <= MAX_NODES:
            errors.append(f"answer {letter}: {MIN_NODES} to {MAX_NODES} nodes, got {nodes}")
        allowed = normalize(f"{paragraph}\n{stem}\n{answers[option.index]}")
        for where, text in _texts(option):
            judged = verdict_words(text, allowed)
            if judged:
                errors.append(
                    f"answer {letter} {where} judges or tells an outcome "
                    f"({', '.join(judged)}): describe the steps only"
                )
            if _LETTERS.search(text):
                errors.append(f"answer {letter} {where} refers to an answer letter: remove it")
        errors += cross_answer_errors(q, decomposition, option)
    sizes = [len(o.nodes) for o in flows.options]
    if sizes and max(sizes) - min(sizes) > MAX_SPREAD:
        errors.append(
            f"draw every answer at the same level of detail: the diagrams have "
            f"{min(sizes)} to {max(sizes)} nodes, at most {MAX_SPREAD} apart"
        )
    if len(sizes) > 1 and sizes.count(max(sizes)) == 1:
        longest = chr(65 + flows.options[sizes.index(max(sizes))].index)
        errors.append(
            f"answer {longest} has the only longest diagram ({max(sizes)} nodes): no single "
            "answer may be drawn in more detail than all the others; give at least one "
            "other answer as many nodes, or this one fewer"
        )
    branching = [o for o in flows.options if any(n.type == "decision" for n in o.nodes)]
    if len(flows.options) > 1 and len(branching) == 1:
        lone = chr(65 + branching[0].index)
        errors.append(
            f"answer {lone} has the only diagram with a decision: a check in one answer "
            "alone singles it out; give at least one other answer a check it implies, or "
            "draw this one without a decision"
        )
    return errors


def option_flows_warnings(flows: OptionFlows, correct: list[int]) -> list[str]:
    """A soft check (never rejects): whether the correct answers' diagrams stand out
    from the others by their size or by being the only ones that branch. The caller
    passes `correct`, so this module never reads the key."""
    by_index = {o.index: o for o in flows.options}
    right = [by_index[i] for i in correct if i in by_index]
    rest = [o for i, o in by_index.items() if i not in correct]
    if not right or not rest:
        return []
    warnings = []
    smallest = min(len(o.nodes) for o in right)
    largest = max(len(o.nodes) for o in rest)
    if smallest > largest:
        warnings.append(
            f"the correct answer's steps are the longest ({smallest} nodes or more, the "
            f"others at most {largest})"
        )

    def branches(option: OptionFlow) -> bool:
        return any(n.type == "decision" for n in option.nodes)

    if all(branches(o) for o in right) and not any(branches(o) for o in rest):
        warnings.append("only the correct answer's steps have a decision")
    return warnings


def _repaired(parsed: dict) -> dict:
    """A reply repaired in code, so the model is not asked again for what means nothing
    here: "options" sent as a JSON string decoded (`decode_options`), unknown
    icons blanked (`flow.blank_unknown_icons`), and `is_question` / `added` set to
    false (they belong to the pre-answer and resolved flows; models tend to mark a
    decision as the question)."""
    parsed = decode_options(parsed)
    options = parsed.get("options")
    if isinstance(options, list):
        for option in options:
            if not isinstance(option, dict):
                continue
            blank_unknown_icons(option)
            for key, flags in (("nodes", ("is_question", "added")), ("edges", ("added",))):
                for item in option.get(key) or []:
                    if isinstance(item, dict):
                        item.update({flag: False for flag in flags if item.get(flag) is True})
    return parsed


async def option_flows_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[OptionFlows, CallMeta]:
    """The steps of every answer of one question, drawn key-free."""
    system, user = messages(key_free(doc), decomposition)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="answer steps",
        validate=lambda parsed: option_flows_errors(doc, decomposition, parsed),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=OptionFlows,
        label=doc.get("_id"),
        transform=_repaired,
    )
    flows = OptionFlows.model_validate(parsed)
    flows.options.sort(key=lambda o: o.index)
    return flows, meta


def read_option_flows(record: dict | None, count: int) -> dict[int, OptionFlow]:
    """The stored answer steps by answer index, {} without ones that fit `count`
    answers."""
    try:
        flows = OptionFlows.model_validate((record or {})["option_flows"])
    except (ValueError, KeyError, TypeError):
        return {}
    options = {o.index: o for o in flows.options}
    return options if sorted(options) == list(range(count)) else {}


async def option_flows_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the answer steps of a decomposed question (404 without a current
    decomposition), conditional on the record not having been rewritten meanwhile."""
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    flows, meta = await option_flows_item(llm, doc, decomposition, model_id, max_tokens)
    stored = await store.set_if_unchanged(
        record,
        {
            "option_flows": flows.model_dump(),
            "option_flows_ica": meta.model_dump(),
            "option_flows_input_key": input_key(doc, decomposition),
        },
        conflict="decomposition changed while the answer steps were drawn; retry",
    )
    return DecompositionRecord(**stored)
