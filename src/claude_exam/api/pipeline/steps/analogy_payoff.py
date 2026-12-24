"""The payoff of a question's analogy (one model call, sees the key): one line that
finishes the everyday situation of `analogy.py` and ties it to the correct mechanism.

The setup is shown in the briefing and stops at the problem ("…the rulebook stays on
the old desk"). The payoff is what was left out of it ("…so the rulebook has to travel
with every task: the instructions go in each request's system prompt"). It names the
fix, so it is part of the answer key: compose puts it in `key.analogy` and the game
sends it only once the question is scored (`GameCardAnswerResult.analogy`).

The model reads the question with its key, feedback and explanation (`flow.key_block`)
and the stored setup with its mapping. Gate (`payoff_errors`): one line of at most
`MAX_WORDS` words that reuses an element of the setup (it continues the same picture),
no answer letter, no number the question does not give, no JSON. A reply whose line came
as a JSON object inside `text` (seen with ICA on Sonnet and Opus alike) is unwrapped in
code first (`unwrap_text`). A question without a setup
gets an empty payoff, stored without a model call, so the step is still done.

Its input key covers the setup, the key and the explanation; writing an analogy clears
it (`decomposed.NO_ANALOGY_PAYOFF`), as does writing a decomposition. Optional for the
game (`switches.OPTIONAL_STAGES`).
"""

import json
import logging
import re

from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.schemas import (
    Analogy,
    AnalogyPayoff,
    DecompositionRecord,
    QuestionDecomposition,
)
from claude_exam.api.content.source import key_block, source_text
from claude_exam.api.content.stored import read_analogy
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.core.text import normalize
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decomposed import decomposed_record, store_result
from claude_exam.api.pipeline.draft import DryCall, need
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step import Step, model_step, on_decomposition, on_record
from claude_exam.api.pipeline.step_key import step_key

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
# The prompt asks for 25.
MAX_WORDS = 32
PROMPT_WORDS = 25

_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b")

_SYSTEM = """\
A learner has just answered a multiple-choice question of an exam about Claude Code, the \
Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent design. \
Before answering they read an everyday analogy that stopped at the problem. You write \
its payoff: one line that finishes the same everyday situation with what the correct \
answer does, then names that mechanism in the question's own terms.

RULES
- One sentence of at most {{WORDS}} words.
- Continue the SAME picture: reuse at least one element of the setup word for word.
- Then tie it back: name what the correct answer does, in the question's own terms \
(after a colon or a dash).
- Never refer to an answer by letter. No number the question does not give.

STYLE (from another question, not this one):
  setup: "A chef keeps the house recipe card pinned above the stove. A new cook at a \
second kitchen gets only the order slip; the card stays pinned in the first kitchen."
  payoff: "So the recipe card has to travel with every order slip: put the \
instructions in each request's system prompt."

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, no markdown \
fences, no prose:
{{SKELETON}}\
"""


def messages(doc: dict, decomposition: QuestionDecomposition, analogy: Analogy) -> tuple[str, str]:
    """The (system, user) messages that write the payoff: the question with its key and
    the setup with what each of its elements stands for."""
    system = _SYSTEM.replace("{{WORDS}}", str(PROMPT_WORDS)).replace(
        "{{SKELETON}}", schema_skeleton(AnalogyPayoff)
    )
    names = {e.id: e.name for e in decomposition.entities}
    mapping = "\n".join(
        f"  {link.element} -> {names.get(link.entity_id, link.entity_id)}" for link in analogy.mapping
    )
    user = f"{key_block(doc)}\n\nSETUP:\n{analogy.setup}\n\nWHAT IT STANDS FOR:\n{mapping}"
    return system, user


def input_key(doc: dict, decomposition: QuestionDecomposition, analogy: Analogy | None) -> str:
    """The input key of the payoff for `analogy` (None: no setup, the empty payoff)."""
    if analogy is None:
        return step_key(CODE_VERSION, "no analogy")
    return step_key(CODE_VERSION, *messages(doc, decomposition, analogy))


def unwrap_text(parsed: dict) -> dict:
    """A reply whose `text` is itself a JSON object with a `text` string, with that string
    in its place (nested more than once too). The line inside is fine; only its wrapping
    is wrong, so the model is not asked again. Anything else is returned as it is."""
    for _ in range(3):
        text = parsed.get("text")
        if not isinstance(text, str) or not text.lstrip().startswith("{"):
            return parsed
        try:
            inner = json.loads(text)
        except ValueError:
            return parsed
        if not (isinstance(inner, dict) and isinstance(inner.get("text"), str)):
            return parsed
        parsed = {**parsed, "text": inner["text"]}
    return parsed


def payoff_errors(doc: dict, analogy: Analogy, parsed: dict) -> list[str]:
    """The gate of a payoff, as sentences the model can act on (empty when it passes)."""
    payoff, errors = parsed_model(AnalogyPayoff, parsed)
    if payoff is None:
        return errors
    text = payoff.text.strip()
    if not text:
        return ["write the payoff: one line"]
    if text.startswith(("{", "[")):
        return ['write the line itself as the value of "text", not a JSON object']
    words = len(text.split())
    if words > MAX_WORDS:
        errors.append(f"the payoff has {words} words, at most {MAX_WORDS}")
    normalized = normalize(text)
    if not any(normalize(link.element) in normalized for link in analogy.mapping if link.element.strip()):
        errors.append(
            "reuse at least one element of the setup word for word ("
            + ", ".join(repr(link.element) for link in analogy.mapping)
            + ")"
        )
    if _LETTERS.search(text):
        errors.append("refers to an answer by letter: name what it does instead")
    numbers = invented_numbers(source_text(doc), [text])
    if numbers:
        errors.append(f"has a number the question does not give ({', '.join(numbers)})")
    return errors


async def payoff_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    analogy: Analogy | None,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[AnalogyPayoff, CallMeta | None]:
    """The payoff of one question's analogy (empty, with no call, without a setup)."""
    if analogy is None:
        return AnalogyPayoff(text=""), None
    payoff, meta = await ask_step(
        llm,
        doc,
        messages(doc, decomposition, analogy),
        AnalogyPayoff,
        model_id,
        max_tokens,
        what="analogy payoff",
        errors=lambda parsed: payoff_errors(doc, analogy, parsed),
        transform=unwrap_text,
    )
    payoff.text = payoff.text.strip()
    return payoff, meta


async def payoff_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the payoff of a decomposed question's analogy (404 without a current
    decomposition or before the analogy step ran), conditional on the record not
    having been rewritten meanwhile."""
    record, decomposition = await decomposed_record(store, doc)
    if not (record or {}).get("analogy_ica"):
        raise MissingInput("question has no analogy yet: run the analogy step first")
    analogy = read_analogy(record)
    payoff, meta = await payoff_item(llm, doc, decomposition, analogy, model_id, max_tokens)
    return await store_result(
        store,
        record,
        "analogy_payoff",
        payoff,
        meta,
        input_key(doc, decomposition, analogy),
        what="the analogy payoff was written",
    )


async def _dry(c: DryCall):
    r = c.result
    decomposition = need(r.decomposition, "a decomposition")
    payoff, meta = await payoff_item(c.llm, c.doc, decomposition, r.analogy, c.model)
    r.analogy_payoff = payoff.text
    return meta


STEP = Step(
    "analogy_payoff",
    "decomposition",
    "analogy_payoff_input_key",
    # Stored as {"text": ""} without a setup (no call), so a dict marks it run.
    result=on_record("analogy_payoff"),
    expected=on_decomposition(lambda doc, r, found: input_key(doc, found, read_analogy(r.decomposition))),
    run=model_step(payoff_and_store),
    needs="analogy",
    chained=True,
    optional=True,
    dry=_dry,
)
