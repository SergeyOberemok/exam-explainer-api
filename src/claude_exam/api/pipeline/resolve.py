"""The resolution of a question (a model call that sees the key): stage 2 of
`docs/question_decomposition_decision_flow_spec.md`, after answering.

It continues the pre-answer flow (`flow.py`) with the correct mechanism in place of the
question node (its nodes and edges marked `added`), says what a right answer has to do
(`answer_requirements`), and gives each option its verdict, the requirements it meets,
its gaps and its consequence in the story (a comparison matrix), with a one-line
`rule`. This is part of the answer key: the game keeps it in the round entry and sends
it only in the answer result. The reply must pass `flow.graph_errors` and
`resolution_errors`; `prune_replaced` drops the pre-answer nodes the resolved flow no
longer reaches. Stored on the question's `question_decomposition` record; writing it
clears the play-out (`playout.py`), which continues it.
"""

import logging

from claude_exam.api.game.domain import correct_indices, has_valid_key
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decompose import (
    NO_HIGHLIGHTS,
    NO_PLAYOUT,
    has_flow,
)
from claude_exam.api.pipeline.errors import MissingInput, NotProcessable
from claude_exam.api.pipeline.flow import (
    MAX_ATTEMPTS,
    blank_unknown_icons,
    compact,
    conditional_set,
    decomposed_record,
    graph_errors,
    key_block,
    multi_note,
    parsed_model,
    source_text,
    story_block,
    system_message,
)
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.questions.normalization import clean_plain
from claude_exam.api.schemas.decomposition import (
    DecisionFlow,
    DecompositionRecord,
    QuestionDecomposition,
    Resolution,
)

logger = logging.getLogger(__name__)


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
            source_text(doc),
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


RESOLVE_CODE_VERSION = "5"


# A consequence is one line of the story, like the story's own lines (`story.py`). The
# prompt asks for at most MAX_CONSEQUENCE_WORDS (a change to it outdates every
# resolution); the gate allows CONSEQUENCE_WORDS_ALLOWED, since a model asked for 25
# writes up to the line and now and then a word past it.
MAX_CONSEQUENCE_WORDS = 25


CONSEQUENCE_WORDS_ALLOWED = 30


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
    system = system_message(_RESOLVE_SYSTEM, Resolution).replace(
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
    record, decomposition = await decomposed_record(store, doc)
    if not has_flow(record):
        raise MissingInput("question has no current flow")
    flow = DecisionFlow.model_validate(record["flow"])
    resolution, meta = await resolve_item(
        llm, doc, decomposition, flow, model_id, max_tokens, place=place
    )
    return await conditional_set(
        store,
        record,
        {
            "resolution": resolution.model_dump(),
            "resolution_ica": meta.model_dump(),
            "resolution_input_key": resolve_input_key(doc, decomposition, flow, place),
            **NO_PLAYOUT,
            **NO_HIGHLIGHTS,
        },
    )
