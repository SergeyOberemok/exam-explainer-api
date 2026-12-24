"""The check of a question's background (one model call, sees the key): which of the
key-free facts of `background.py` the briefing may show.

The background is written without the key, from what the model knows, and what it
knows can be out of date for the model the question names. On `6b1d6e68…e8d` (a claims
service on Claude Opus 5.5) it wrote "When thinking is enabled, a tool_choice that
forces a specific tool is not supported" and "Thinking is not compatible with modified
temperature settings": on Opus 5.5 both are rejected on every request, thinking or not,
so the facts planted exactly the wrong answer "turn thinking off" (a player picked it,
2026-12-19). The explanation said so; nothing compared the two.

This step only removes facts, never writes one, so nothing written with the key in view
reaches the briefing (the background itself stays key-free):

- in code (`version_facts.version_fault`): a fact that says a version-sensitive setting (forced
  `tool_choice`, temperature and the other sampling parameters, `budget_tokens`,
  prefill, turning thinking on or off) is supported, rejected or incompatible, without
  naming the models it holds for, is dropped, and so is one that describes a setting
  current models no longer take (`budget_tokens`, thinking `type: enabled`) without
  naming the models. Such behaviour differs between model generations, so an
  unqualified claim is wrong for some of them;
- by the model: it reads the question with its key, feedback and explanation
  (`flow.key_block`), the model the question names, and the remaining facts, and
  answers keep or drop per fact. It drops a fact that contradicts the explanation, that
  is wrong for the model the question names, or that states a premise the explanation
  refutes (it would steer a reader to a wrong answer). Gate (`check_errors`): one
  verdict per fact, each drop with a reason.

Stored on the decomposition record as `background_check` (one `BackgroundVerdict` per
fact of the background, with its text) with `background_check_ica` (None when no call
was needed: no facts, or none left after the code rule) and
`background_check_input_key`. `briefing.read_background` applies it, so the briefing,
the analogy and their keys read the checked facts; without a check of the same facts
(none yet, a failed one, a background rewritten since) it still applies the code rule. Writing a background clears it (`decompose.NO_BACKGROUND_CHECK`). Optional for
the game (`switches.OPTIONAL_STAGES`).
"""

import json
import re

from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.schemas import (
    Background,
    BackgroundCheck,
    BackgroundCheckReply,
    BackgroundVerdict,
    DecompositionRecord,
)
from claude_exam.api.content.version_facts import version_fault
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.pipeline.steps.briefing import read_background
from claude_exam.api.pipeline.steps.decompose import read_decomposition
from claude_exam.api.pipeline.steps.flow import key_block, parsed_model

# Bump when the code rule, the gate or the parsing changes what is stored from the same
# reply.
CODE_VERSION = "1"
MAX_ATTEMPTS = 3
MAX_REASON_WORDS = 30

# The model a question names: "Claude Opus 5.5", "claude-sonnet-4-5", "Sonnet 4.6".
_MODEL = re.compile(
    r"\bclaude[- ](?:opus|sonnet|haiku|fable|mythos)[- ]\d+(?:[.-]\d+)?\b"
    r"|\b(?:opus|sonnet|haiku|fable|mythos) \d+(?:\.\d+)?\b",
    re.IGNORECASE,
)

_SYSTEM = """\
You check the background facts shown to a learner BEFORE they answer one multiple-choice \
question of an exam about Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt \
engineering, tool use and agent design. The facts were written without the answer key, \
from general knowledge, so some can be wrong for the model or setup the question names. \
You see the key, the feedback and the official explanation; the learner never sees your \
reply. You only decide, per fact, whether it may be shown. You never rewrite a fact.

DROP a fact when:
- it contradicts the official explanation or the feedback;
- it is wrong for the model the question names (behaviour that changed between model \
generations: sampling parameters, forced tool choice, thinking settings, prefill), as the \
explanation or the documented behaviour of that model shows;
- it states a premise that the explanation refutes, so a reader who trusts it is steered \
to a wrong answer (for example a condition the explanation says does not matter).
- it describes how a setting works (as if it were usable) when the explanation says the \
model the question is about rejects, ignores or replaced that setting: true for an older \
model is still misleading here;
- it is true only under conditions it leaves out, and the missing condition is what an \
option turns on (for example "set temperature low to get the same answer": even a \
temperature of 0 is not fully deterministic).

When the question names several models (a migration from one to another), judge every \
fact for the model the scenario runs on or moves to. A fact that describes how a setting \
works, when the explanation says that model returns an error for the setting, is \
dropped: it makes the old setting look usable.

KEEP every other fact, even one you find unhelpful or obvious: dropping is only for \
facts that are false here or that mislead.

Give each dropped fact a reason of at most {{WORDS}} words that names what is wrong. \
A kept fact gets the reason "".

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, one verdict per \
fact number, no markdown fences, no prose:
{{SKELETON}}\
"""


def named_models(doc: dict) -> list[str]:
    """The Claude models the question's scenario, stem or answers name, in order."""
    q = key_free(doc)
    texts = [q.question, *q.answers]
    found: list[str] = []
    for text in texts:
        for m in _MODEL.finditer(text):
            name = m.group(0)
            if name.lower() not in (f.lower() for f in found):
                found.append(name)
    return found


def _asked(background: Background) -> list[int]:
    """The indices of the facts the model is asked about: those the code rule keeps."""
    return [i for i, f in enumerate(background.facts) if not version_fault(f.text)]


def messages(doc: dict, background: Background) -> tuple[str, str]:
    """The (system, user) messages of the check: the question with its key and
    explanation, the model it names and the facts the code rule kept, numbered from 1."""
    system = _SYSTEM.replace("{{WORDS}}", str(MAX_REASON_WORDS - 5)).replace(
        "{{SKELETON}}", schema_skeleton(BackgroundCheckReply)
    )
    models = named_models(doc)
    facts = [background.facts[i].text for i in _asked(background)]
    user = "\n\n".join(
        [
            key_block(doc),
            f"MODEL THE QUESTION NAMES: {', '.join(models) if models else 'none'}",
            "FACTS TO CHECK:\n" + "\n".join(f"  {n}. {t}" for n, t in enumerate(facts, start=1)),
        ]
    )
    return system, user


def input_key(doc: dict, background: Background) -> str:
    """The input key of the check of `background` (`step_key.py`)."""
    return step_key(CODE_VERSION, *messages(doc, background))


def check_errors(count: int, parsed: dict) -> list[str]:
    """The gate of a reply about `count` facts, as sentences the model can act on."""
    reply, errors = parsed_model(BackgroundCheckReply, parsed)
    if errors:
        return errors
    numbers = [v.fact for v in reply.verdicts]
    expected = list(range(1, count + 1))
    if sorted(numbers) != expected:
        return [f"give exactly one verdict for each fact number {expected}, got {numbers}"]
    for v in reply.verdicts:
        if not v.keep and not v.reason.strip():
            errors.append(f"fact {v.fact} is dropped without a reason")
        if len(v.reason.split()) > MAX_REASON_WORDS:
            errors.append(f"the reason for fact {v.fact} has more than {MAX_REASON_WORDS} words")
    return errors


async def check_item(
    llm: InterrogationService,
    doc: dict,
    background: Background,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[BackgroundCheck, CallMeta | None]:
    """The check of one question's background (no call when no fact is left to ask
    about)."""
    verdicts = [
        BackgroundVerdict(text=f.text, keep=not version_fault(f.text), reason=version_fault(f.text))
        for f in background.facts
    ]
    asked = _asked(background)
    if not asked:
        return BackgroundCheck(verdicts=verdicts), None
    system, user = messages(doc, background)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="background check",
        validate=lambda parsed: check_errors(len(asked), parsed),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=BackgroundCheckReply,
        label=doc.get("_id"),
    )
    for item in BackgroundCheckReply.model_validate(parsed).verdicts:
        verdict = verdicts[asked[item.fact - 1]]
        verdict.keep = item.keep
        verdict.reason = "" if item.keep else f"model: {item.reason.strip()}"
    return BackgroundCheck(verdicts=verdicts), meta


def check_warnings(check: BackgroundCheck) -> list[str]:
    """The dropped facts with their reasons (the dry run and the report)."""
    return [f"background fact dropped ({v.reason}): {v.text!r}" for v in check.verdicts if not v.keep]


async def check_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Check the background of a decomposed question (404 without a current
    decomposition or before the background step ran), conditional on the record not
    having been rewritten meanwhile."""
    record = await store.current(doc)
    if read_decomposition(record, doc) is None:
        raise MissingInput("question has no current decomposition")
    background = read_background(record, checked=False)
    if background is None or not (record or {}).get("background_ica"):
        raise MissingInput("question has no background yet: run the background step first")
    check, meta = await check_item(llm, doc, background, model_id, max_tokens)
    stored = await store.set_if_unchanged(
        record,
        {
            "background_check": check.model_dump(),
            # None without a call: the stored check marks the step as run.
            "background_check_ica": meta.model_dump() if meta is not None else None,
            "background_check_input_key": input_key(doc, background),
        },
        conflict="decomposition changed while the background was checked; retry",
    )
    return DecompositionRecord(**stored)


def dump(check: BackgroundCheck) -> str:
    """A compact JSON of a check (for logs and the report)."""
    return json.dumps(check.model_dump(), ensure_ascii=False)
