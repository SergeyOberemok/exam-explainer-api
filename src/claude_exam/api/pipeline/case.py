"""The case of a question (one model call, sees the key): its inputs and outputs, so that
one question can lead to another.

A question is read as one step of a longer story:

- `starts_from`: what is already in place when the case comes up (the input);
- `symptom` and `cause`: what is seen, and why it happens;
- `fixed`: what holds once the correct answer is in place (the output of a right answer);
- `leaves_open`: the next problem that this fix exposes, "" when there is none;
- `if_wrong`: per wrong answer, what is seen after it is tried (the output of a mistake).

The question links are found by comparing these texts across questions
(`knowledge/question_links.py`): one question's `leaves_open` or `if_wrong` with
another's `symptom` and `starts_from`. So every text describes a situation in general
terms, never by the question's company or product name, or two cases of the same
problem in two settings would not meet.

It names the fix, so like the resolution it is part of the answer key: nothing here is
in a game document, and no game response sends it before the question is scored.

Gate (`case_errors`): the texts' lengths, one `if_wrong` item per wrong answer and none
for a correct one, no answer letters, no number the question does not give, no name of
the question's own setting (`setting_names`), and a symptom that does not already state
the fix. Stored in `question_case`, one record per question. The input key covers the
question, its answers, key, feedback and explanation.
"""

import logging
import re

from claude_exam.api.game.domain import correct_indices
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decompose import invented_numbers, source_parts
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.flow import key_block, parsed_model
from claude_exam.api.pipeline.records import CaseRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.scenario_catalog import split_scenario, text_hash
from claude_exam.api.schemas.case import CaseReply, QuestionCase
from claude_exam.api.text import normalize

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
MAX_ATTEMPTS = 3
# The prompt asks for 25.
MAX_WORDS = 32
PROMPT_WORDS = 25
MIN_WORDS = 4

_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b")
# A capitalised word that is followed by a possessive or a verb of running a business in
# the scenario paragraph's first sentence names the setting ("Swiftway Travel's ...").
_NAME = re.compile(r"\b([A-Z][a-z]{3,})(?:\s+[A-Z][A-Za-z]+)*(?:['\u2019]s?\b|,\s+(?:an?|the)\b|\s+(?:runs|has|gives|offers|classifies|uses)\b)")
# Words a sentence may start with, and products every question may name.
_NOT_SETTING = frozenset(
    "claude anthropic code team teams the this that each every when their there these those "
    "messages bedrock github python google amazon azure customer customers user users".split()
)

_SYSTEM = """\
You read one multiple-choice question of an exam about Claude Code, the Claude Agent SDK, \
the Claude API, MCP, prompt engineering, tool use and agent design, with its correct \
answer and explanation. You describe it as ONE STEP OF A LONGER STORY: the situation it \
starts from, and the situation it leaves behind. Other questions are described the same \
way, and steps are joined where the end of one matches the start of another.

WHAT TO WRITE
- "starts_from": what is already in place or already done when this case comes up. Not \
the problem itself.
- "symptom": what the team observes or must decide, as they would report it before \
knowing the reason.
- "cause": why it happens, or what makes the decision hard.
- "fixed": what is true once the correct answer is in place.
- "leaves_open": the NEXT problem a team realistically meets because this fix is now in \
place: something the fix exposes, makes affordable, or does not cover. Describe it as a \
symptom. Use "" when nothing follows naturally; never invent one to fill the field.
- "if_wrong": one item for EACH wrong answer, with its letter in "answer" and in "then" \
what the team sees after doing it: the consequence in the system, not why the answer is \
wrong.

RULES
- One plain sentence per field, at most {{WORDS}} words, present tense.
- Describe the situation in general technical terms, so it fits any team with the same \
problem. Never use the question's company, product or application name: write "the \
assistant", "the nightly job", "the service". Keep the names of Claude features, API \
fields and models.
- "symptom" and "starts_from" must not state or hint at the fix.
- Never refer to an answer by letter inside a sentence.
- No number the question does not give.

EXAMPLE (another question)
{"starts_from": "A chat assistant already resends the whole stored conversation on each \
turn.", "symptom": "Input cost grows with every turn although most of each request \
repeats the last one.", "cause": "The unchanged start of each request is processed again \
at the full input price.", "fixed": "The repeated start of the conversation is read from \
the prompt cache at a reduced price.", "leaves_open": "After longer pauses between turns \
the cached start has expired, and the next request pays for all of it again.", \
"if_wrong": [{"answer": "B", "then": "Requests get cheaper, but the assistant forgets \
what the user said earlier."}]}

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, no markdown \
fences, no prose:
{{SKELETON}}\
"""


def messages(doc: dict) -> tuple[str, str]:
    """The (system, user) messages that describe the question as a step. 422 without
    answers, a valid key or a wrong answer."""
    _paragraph, _stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    if not answers or not correct or len(correct) >= len(answers):
        raise NotProcessable("question has no answers or no valid key")
    system = _SYSTEM.replace("{{WORDS}}", str(PROMPT_WORDS)).replace(
        "{{SKELETON}}", schema_skeleton(CaseReply)
    )
    wrong = ", ".join(chr(65 + i) for i in range(len(answers)) if i not in correct)
    return system, f"{key_block(doc)}\n\nWRONG ANSWERS, one \"if_wrong\" item each: {wrong}"


def input_key(doc: dict) -> str | None:
    """The input key of the case (None when it cannot have one)."""
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(doc)))


def setting_names(doc: dict) -> list[str]:
    """The proper names of the question's own setting (its company), which a case must
    not repeat: read from the first sentence of its scenario paragraph."""
    question = (doc.get("prompt") or {}).get("question")
    paragraph, _stem = split_scenario(question)
    first = re.split(r"(?<=[.!?])\s", paragraph.strip(), maxsplit=1)[0]
    names = (m.group(1) for m in _NAME.finditer(first))
    return list(dict.fromkeys(n for n in names if n.lower() not in _NOT_SETTING))


def _source(doc: dict) -> str:
    """What a number may come from: the question and also its feedback and explanation."""
    prompt = doc.get("prompt") or {}
    paragraph, stem, answers = source_parts(doc)
    extra = [prompt.get("explanation") or "", *(f or "" for f in prompt.get("feedbacks") or [])]
    return "\n".join([paragraph, stem, *answers, *extra])


def case_errors(doc: dict, parsed: dict) -> list[str]:
    """The gate of a case, as sentences the model can act on (empty when it passes)."""
    case, errors = parsed_model(CaseReply, parsed)
    if errors:
        return errors
    texts = {
        "starts_from": case.starts_from,
        "symptom": case.symptom,
        "cause": case.cause,
        "fixed": case.fixed,
        "leaves_open": case.leaves_open,
        **{f"if_wrong {w.answer}": w.then for w in case.if_wrong},
    }
    for name, text in texts.items():
        words = len(text.split())
        if name == "leaves_open" and not words:
            continue
        if words < MIN_WORDS:
            errors.append(f"{name}: write one full sentence")
        elif words > MAX_WORDS:
            errors.append(f"{name} has {words} words, at most {MAX_WORDS}")
        if _LETTERS.search(text):
            errors.append(f"{name} refers to an answer by letter: name what it does instead")
    _paragraph, _stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    wanted = [chr(65 + i) for i in range(len(answers)) if i not in correct]
    given = [w.answer.strip().upper() for w in case.if_wrong]
    if sorted(given) != wanted:
        errors.append(
            f"if_wrong needs exactly one item for each wrong answer ({', '.join(wanted)}), "
            f"got {', '.join(given) or 'none'}"
        )
    joined = "\n".join(texts.values())
    numbers = invented_numbers(_source(doc), [joined])
    if numbers:
        errors.append(f"has a number the question does not give ({', '.join(numbers)})")
    names = [n for n in setting_names(doc) if re.search(rf"\b{re.escape(n)}\b", joined)]
    if names:
        errors.append(
            f"names the question's own setting ({', '.join(names)}): describe it in general "
            "terms, such as 'the assistant' or 'the service'"
        )
    if normalize(case.symptom) == normalize(case.fixed) or normalize(case.leaves_open) == normalize(case.symptom):
        errors.append("the symptom, the fixed state and what is left open must differ")
    return errors


def record_fields(doc: dict, reply: CaseReply, meta: CallMeta) -> dict:
    """What `question_case` holds: the texts, with the wrong answers by index."""
    return {
        "text_hash": text_hash(doc),
        "starts_from": reply.starts_from.strip(),
        "symptom": reply.symptom.strip(),
        "cause": reply.cause.strip(),
        "fixed": reply.fixed.strip(),
        "leaves_open": reply.leaves_open.strip(),
        "if_wrong": sorted(
            (
                {"index": ord(w.answer.strip().upper()) - 65, "then": w.then.strip()}
                for w in reply.if_wrong
            ),
            key=lambda w: w["index"],
        ),
        "input_key": input_key(doc),
        "ica": meta.model_dump(),
    }


async def case_item(
    llm: InterrogationService, doc: dict, model_id: ModelId, max_tokens: int | None = None
) -> tuple[CaseReply, CallMeta]:
    """The case of one question, not stored."""
    system, user = messages(doc)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="case",
        validate=lambda parsed: case_errors(doc, parsed),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=CaseReply,
        label=doc.get("_id"),
    )
    return CaseReply.model_validate(parsed), meta


async def case_and_store(
    llm: InterrogationService,
    store: CaseRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> QuestionCase:
    """Write the case of a question on its `question_case` record, replacing it."""
    reply, meta = await case_item(llm, doc, model_id, max_tokens)
    return QuestionCase(**await store.upsert(str(doc["_id"]), record_fields(doc, reply, meta)))
