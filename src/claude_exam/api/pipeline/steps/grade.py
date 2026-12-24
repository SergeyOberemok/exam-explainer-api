"""The grader of an explainer (one model call, sees the key): is what `explainer.py` wrote
true, clear and fair to read before answering?

The explainer's own gate checks what code can see (lengths, repeats of words, letters,
invented numbers, the table). It can't tell a true claim from a false one, a reason from a
restatement, or a hint from a give-away; until 2026-12-24 only the background facts were
judged, and only for truth (`background_check.py`, whose rules are `TRUE_RULES` here). A
second, separate call judges the texts, so the writer doesn't mark its own work.

One verdict per check of `CHECKS`, each with a reason when it fails. The checks of
`BLOCKING` decide whether the text may be stored at all: something false, or the answer
named before the question is answered. The others make a weak text: it is rewritten once
with the reasons and, if still weak, stored with `passed` false, for a person to read.

Stored on the `question_explainer` record as `grade`. `explainer.py` grades what it
writes; this step (mode `grade`) grades a stored explainer again without rewriting it, for
example after a changed check.
"""

import logging

from claude_exam.api.content.records import matches
from claude_exam.api.content.source import key_block
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.schemas.explainer import (
    ExplainerGrade,
    GradeReply,
    GradeVerdict,
    QuestionExplainer,
)
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.steps.background_check import named_models
from claude_exam.api.questions.domain import letter

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
MAX_REASON_WORDS = 45

# When a claim is not true enough to be shown.
TRUE_RULES = """\
  - it contradicts the official explanation or the feedback;
  - it is wrong for the model the question names (behaviour that changed between model \
generations: sampling parameters, forced tool choice, thinking settings, prefill);
  - it states a premise the explanation refutes, so a reader who trusts it is steered to a \
wrong answer;
  - it describes a setting as usable when the explanation says the model rejects, ignores \
or replaced it;
  - it leaves out a condition that decides between the options."""

# Each check, in the order it is asked, with what it asks.
CHECKS = {
    "problem_true": "PROBLEM claims nothing false (see FALSE below).",
    "problem_why": "PROBLEM gives the reason the trouble happens, not only what is seen. "
    "'Costs grow' is what is seen; 'every turn sends the whole history again' is the reason.",
    "problem_plain": "A newcomer understands PROBLEM on first reading: concrete words from this "
    "scenario, no abstract nouns standing for things ('the mechanism', 'the control'), no "
    "unexplained jargon.",
    "comparison": "The everyday comparison in PROBLEM has the same cause as the real problem and "
    "is easier to picture than the problem itself. A comparison that only shares the mood fails.",
    "need_true": "NEED TO KNOW claims nothing false (see FALSE below).",
    "need_why": "NEED TO KNOW says how the things involved work or why they behave so. A list of "
    "names, settings or file paths fails, even a correct one, when it does not say what each "
    "does and what follows from it.",
    "need_plain": "A newcomer understands NEED TO KNOW: each technical term is explained where it "
    "is used or is clear from the sentence.",
    "need_new": "NEED TO KNOW adds something PROBLEM does not say. The same point in other words fails.",
    "fair": "NEED TO KNOW covers what the competing options rely on, not only what the correct "
    "one uses. It fails when one option's feature is explained and no rival's is.",
    "open": "Neither PROBLEM nor NEED TO KNOW names the correct option as the one to pick, judges "
    "an option, or tells the reader what to do. Explaining how a feature works is allowed, even "
    "when a careful reader can work out the answer from it.",
    "why_true": "No option's text under AFTER THE ANSWER is false (see FALSE below), and each agrees "
    "with the key.",
    "why_plain": "Each option's text says in plain words what the option does in this situation and "
    "why that does or does not remove the cause. A bare verdict fails.",
}
BLOCKING = frozenset({"problem_true", "need_true", "open", "why_true"})

_SYSTEM = """\
You review short explanations written for a learner of an exam about Claude Code, the \
Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent design. \
English is not the learner's first language. You did not write them, and you do not \
rewrite them: you decide what is good enough.

The learner reads PROBLEM and NEED TO KNOW before answering, like a short page of a wiki, \
and then has to put the pieces together. They read AFTER THE ANSWER once they answered. \
You see the key, the feedback and the official explanation, which are the source of truth.

FALSE - a claim fails when:
{{TRUE_RULES}}

CHECKS - one verdict for each, by its name:
{{CHECKS}}

HOW TO JUDGE
- Judge each check on its own. One weak place does not fail the others.
- Fail a check only for a fault you can quote. Do not fail a text because you would word \
it differently. Length is never a fault: a longer text that explains is better than a short \
one that leaves the reason out.
- "reason": "" when the check passes. When it fails, quote the faulty words and say what \
is missing or wrong, in at most {{WORDS}} words, so that the writer can repair it.

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, one verdict per \
check in the order above, no markdown fences, no prose:
{{SKELETON}}\
"""


def messages(doc: dict, problem: str, fact: str, whys: list[str]) -> tuple[str, str]:
    """The (system, user) messages that grade the texts; `whys` has one text per answer."""
    system = (
        _SYSTEM.replace("{{TRUE_RULES}}", TRUE_RULES)
        .replace("{{CHECKS}}", "\n".join(f"- {name}: {asks}" for name, asks in CHECKS.items()))
        .replace("{{WORDS}}", str(MAX_REASON_WORDS - 15))
        .replace("{{SKELETON}}", schema_skeleton(GradeReply))
    )
    models = named_models(doc)
    after = "\n".join(f"  {letter(i)}. {text}" for i, text in enumerate(whys))
    user = "\n\n".join(
        [
            key_block(doc),
            f"MODEL THE QUESTION NAMES: {', '.join(models) if models else 'none'}",
            "TEXTS TO REVIEW",
            f"PROBLEM:\n{problem}",
            f"NEED TO KNOW:\n{fact}",
            f"AFTER THE ANSWER:\n{after}",
        ]
    )
    return system, user


def _stored_texts(record: dict | None, doc: dict) -> tuple[str, str, list[str]] | None:
    """The texts of a stored explainer that has all of them, written for this question's
    text (None otherwise: explainers from before 2026-12-24 have no problem or whys)."""
    if not matches(record, doc) or not record.get("problem"):
        return None
    whys = [o.get("why") or "" for o in record.get("options") or []]
    return (record["problem"], record.get("fact") or "", whys) if all(whys) else None


def key_of(doc: dict, problem: str, fact: str, whys: list[str]) -> str:
    """The input key of the grade of these texts (`step_key.py`)."""
    return step_key(CODE_VERSION, *messages(doc, problem, fact, whys))


def input_key(doc: dict, record: dict | None) -> str | None:
    """The input key the stored explainer's grade would have today (None: nothing to grade)."""
    texts = _stored_texts(record, doc)
    return None if texts is None else key_or_none(lambda: key_of(doc, *texts))


def grade_errors(parsed: dict) -> list[str]:
    """The gate of a grade, as sentences the model can act on."""
    reply, errors = parsed_model(GradeReply, parsed)
    if reply is None:
        return errors
    if [v.check for v in reply.verdicts] != list(CHECKS):
        return [f"give exactly one verdict per check, in this order: {', '.join(CHECKS)}"]
    for v in reply.verdicts:
        if not v.passes and not v.reason.strip():
            errors.append(f"{v.check} fails without a reason")
        if len(v.reason.split()) > MAX_REASON_WORDS:
            errors.append(f"the reason of {v.check} has more than {MAX_REASON_WORDS} words")
    return errors


async def grade_item(
    llm: InterrogationService,
    doc: dict,
    problem: str,
    fact: str,
    whys: list[str],
    model_id: ModelId,
    max_tokens: int | None = None,
) -> ExplainerGrade:
    """The grade of these texts, not stored."""
    reply, meta = await ask_step(
        llm,
        doc,
        messages(doc, problem, fact, whys),
        GradeReply,
        model_id,
        max_tokens,
        what="grade",
        errors=grade_errors,
    )
    verdicts = [
        GradeVerdict(check=v.check, passes=v.passes, reason="" if v.passes else v.reason.strip())
        for v in reply.verdicts
    ]
    return ExplainerGrade(
        passed=all(v.passes for v in verdicts),
        verdicts=verdicts,
        input_key=key_of(doc, problem, fact, whys),
        ica=meta,
    )


def faults(grade: ExplainerGrade, only: frozenset[str] | None = None) -> list[str]:
    """What the grade found, one sentence per failed check (of `only`, or all)."""
    return [
        f"{v.check}: {v.reason}" for v in grade.verdicts if not v.passes and (only is None or v.check in only)
    ]


async def _run_grade(call: StepCall) -> QuestionExplainer:
    record = await call.stores.explainer.get(call.question_id)
    texts = _stored_texts(record, call.doc)
    if texts is None:
        raise MissingInput("question has no current explainer to grade")
    grade = await grade_item(call.llm, call.doc, *texts, call.model_id, call.max_tokens)
    stored = await call.stores.explainer.set_if_unchanged(
        record, {"grade": grade.model_dump()}, "the explainer was rewritten while it was graded"
    )
    return QuestionExplainer(**stored)


STEP = Step(
    # Grades a stored explainer again; `explainer.py` already grades what it writes.
    "grade",
    "explainer",
    "grade.input_key",
    result=lambda r: (r.explainer or {}).get("grade"),
    expected=lambda doc, r: input_key(doc, r.explainer),
    run=_run_grade,
    optional=True,
)
