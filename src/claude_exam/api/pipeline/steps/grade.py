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
from typing import NamedTuple

from claude_exam.api.catalogs.feature_facts import facts_for
from claude_exam.api.content.records import matches
from claude_exam.api.content.source import explained_text, key_block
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
    "problem_story": "PROBLEM tells what the people have or do, where the trouble is and what they "
    "want in the end, with the conditions that must still hold. A small, relaxed story is what it is meant to be. It fails when it mainly describes "
    "how a feature behaves ('Claude can load a skill on its own when ...') and not this situation.",
    "problem_plain": "A newcomer understands PROBLEM on first reading: concrete words from this "
    "scenario, no abstract nouns standing for things ('the mechanism', 'the control'), no "
    "unexplained jargon.",
    "need_true": "NEED TO KNOW claims nothing false (see FALSE below).",
    "need_names": "NEED TO KNOW names each setting, command or file the options depend on, by its "
    "own name, and says what it does. 'Settings can switch this off' fails: which one, and what "
    "does it do? So does leaving out a fact the options cannot be judged without. When the "
    "options are ways of working and not settings, it says what each way leads to.",
    "need_why": "NEED TO KNOW says what follows from how things work. A bare list of names, "
    "settings or file paths fails; a list that says what each one does is the wanted form.",
    "need_plain": "A newcomer understands NEED TO KNOW: each technical term is explained where it "
    "is used or is clear from the sentence.",
    "need_new": "NEED TO KNOW adds something PROBLEM does not say. The same point in other words fails.",
    "fair": "NEED TO KNOW covers what the competing options rely on, not only what the correct "
    "one uses. It fails when one option's feature is explained and no rival's is.",
    "comparison": "ANALOGY is an everyday situation in which the same thing goes wrong for the same "
    "reason, and is easy to picture. One that only shares the mood or feels forced fails, and so does one that "
    "shows how the trouble is solved.",
    "open": "None of PROBLEM, NEED TO KNOW and ANALOGY names the correct option as the one to pick, "
    "judges an option, or tells the reader what to do. Naming a setting and saying what it does is "
    "allowed, even when a careful reader can work out the answer from it.",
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

The learner reads PROBLEM, NEED TO KNOW and ANALOGY before answering, like a short page of \
a wiki, and then has to put the pieces together. They read AFTER THE ANSWER once they \
answered. You see the key, the feedback, the official explanation and, when there are some, \
DOCUMENTATION FACTS. For how a feature works, the documentation facts are the first source \
of truth and the explanation the second. A claim that is in neither is no fault when you \
know it is true. For AFTER THE ANSWER the key and the explanation decide.

FALSE - a claim fails when:
{{TRUE_RULES}}

CHECKS - one verdict for each, by its name:
{{CHECKS}}

HOW TO JUDGE
- Judge each check on its own. One weak place does not fail the others.
- Fail a check only for a fault you can quote. Do not fail a text because you would word \
it differently. The texts are short on purpose: one short sentence about a feature is \
enough, and a detail that is left out is a fault only when the learner cannot judge the \
options without it.
- "reason": "" when the check passes. When it fails, quote the faulty words and say what \
is missing or wrong, in at most {{WORDS}} words, so that the writer can repair it.

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, one verdict per \
check in the order above, no markdown fences, no prose:
{{SKELETON}}\
"""


class Texts(NamedTuple):
    """What is graded; `whys` has one text per answer."""

    problem: str
    fact: str
    analogy: str
    whys: tuple[str, ...]


def messages(doc: dict, texts: Texts) -> tuple[str, str]:
    """The (system, user) messages that grade the texts."""
    system = (
        _SYSTEM.replace("{{TRUE_RULES}}", TRUE_RULES)
        .replace("{{CHECKS}}", "\n".join(f"- {name}: {asks}" for name, asks in CHECKS.items()))
        .replace("{{WORDS}}", str(MAX_REASON_WORDS - 15))
        .replace("{{SKELETON}}", schema_skeleton(GradeReply))
    )
    models = named_models(doc)
    after = "\n".join(f"  {letter(i)}. {text}" for i, text in enumerate(texts.whys))
    blocks = [key_block(doc)]
    if facts := facts_for(explained_text(doc)):
        blocks.append("DOCUMENTATION FACTS:\n" + "\n".join(f"- {t}" for t in facts))
    blocks += [
        f"MODEL THE QUESTION NAMES: {', '.join(models) if models else 'none'}",
        "TEXTS TO REVIEW",
        f"PROBLEM:\n{texts.problem}",
        f"NEED TO KNOW:\n{texts.fact}",
        f"ANALOGY:\n{texts.analogy}",
        f"AFTER THE ANSWER:\n{after}",
    ]
    return system, "\n\n".join(blocks)


def stored_texts(record: dict | None, doc: dict) -> Texts | None:
    """The texts of a stored explainer that has all of them, written for this question's
    text (None otherwise: older explainers lack the problem, the whys or the analogy, and
    are written again, not graded)."""
    if not matches(record, doc) or not (record.get("problem") and record.get("analogy")):
        return None
    whys = tuple(o.get("why") or "" for o in record.get("options") or [])
    return Texts(record["problem"], record.get("fact") or "", record["analogy"], whys) if all(whys) else None


def key_of(doc: dict, texts: Texts) -> str:
    """The input key of the grade of these texts (`step_key.py`)."""
    return step_key(CODE_VERSION, *messages(doc, texts))


def input_key(doc: dict, record: dict | None) -> str | None:
    """The input key the stored explainer's grade would have today (None: nothing to grade)."""
    texts = stored_texts(record, doc)
    return None if texts is None else key_or_none(lambda: key_of(doc, texts))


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
    texts: Texts,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> ExplainerGrade:
    """The grade of these texts, not stored."""
    reply, meta = await ask_step(
        llm,
        doc,
        messages(doc, texts),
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
        input_key=key_of(doc, texts),
        ica=meta,
    )


def faults(grade: ExplainerGrade, only: frozenset[str] | None = None) -> list[str]:
    """What the grade found, one sentence per failed check (of `only`, or all)."""
    return [
        f"{v.check}: {v.reason}" for v in grade.verdicts if not v.passes and (only is None or v.check in only)
    ]


async def _run_grade(call: StepCall) -> QuestionExplainer:
    record = await call.stores.explainer.get(call.question_id)
    texts = stored_texts(record, call.doc)
    if texts is None:
        raise MissingInput("question has no current explainer to grade")
    grade = await grade_item(call.llm, call.doc, texts, call.model_id, call.max_tokens)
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
