"""The analogy of a question (one model call, key-free): an everyday situation that
mirrors the scenario and what goes wrong in it, shown in the briefing before answering.

The reference case is `6b1c2947…5f333`. A team's claude.ai project holds instructions,
and the same user prompt sent through the Messages API ignores them. The analogy: "An
assistant keeps the house rulebook on their desk. You hire a new assistant and hand
them only the task; the rulebook stays on the old desk." A learner who reads that sees
the problem at once. As first told it ended "…so you have to give it to them", and that
clause is the correct answer. So the analogy is split by what a player may see:

- the setup (this step, key-free) describes the situation and its problem and stops
  there; it is a `analogy` part of the briefing (`briefing.py`);
- the payoff (`analogy_payoff.py`, written with the key) finishes it and goes into the
  answer key, sent only once the question is scored.

Word checks cannot catch a paraphrase, and an analogy is one by design, so the gate
(`analogy_errors`) checks structure as well:

- the setup is everyday language: it names no non-actor entity of the decomposition (by
  name or alias) and no identifier, so it cannot name a mechanism;
- every everyday element is mapped (`mapping`) to a scenario entity id
  (`source.scenario_view`: never one only an answer names) and occurs in the setup;
- resolution phrasing ("have to", "need to", "so you", ...) is refused, along with
  what the background's text rules refuse (`background.fact_errors`: leaks, words only
  the answers use, verdicts, advice, invented numbers, answer letters);
- at most `MAX_WORDS` words.

An empty setup is a valid reply: no analogy for a question that is clear as stated, or
whose only comparison would name the fix. The model also reads the stored background
facts (how the components work), which the analogy usually mirrors; they are in its
messages and so in its input key. Stored on the `question_decomposition` record; only
writing a decomposition clears it (`decomposed.NO_ANALOGY`). Optional for the game
(`switches.OPTIONAL_STAGES`).
"""

import json
import logging
import re

from claude_exam.api.content.leaks import MIN_TERM_CHARS
from claude_exam.api.content.question_view import KeyFreeQuestion, key_free
from claude_exam.api.content.schemas import (
    Analogy,
    Background,
    DecompositionRecord,
    QuestionDecomposition,
)
from claude_exam.api.content.source import scenario_view, source_parts
from claude_exam.api.content.stored import read_background
from claude_exam.api.core.text import normalize
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decomposed import NO_ANALOGY_PAYOFF, decomposed_record, store_result
from claude_exam.api.pipeline.draft import DryCall, need
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step import Step, model_step, on_decomposition, on_record
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.pipeline.steps.background import fact_errors
from claude_exam.api.questions.domain import letter

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
# The prompt asks for 35.
MAX_WORDS = 45
PROMPT_WORDS = 35
MAX_LINKS = 5

# What resolves the analogy (the payoff's job, after answering). Refused whatever the
# question says: a stem may well ask "What should the developer do?".
_RESOLVING = [
    re.compile(rf"\b{w}\b", re.IGNORECASE)
    for w in (
        r"have to",
        r"has to",
        r"need to",
        r"needs to",
        r"must",
        r"should",
        r"instead",
        r"so you",
        r"the fix",
        r"the solution",
    )
]
# An identifier: backticks, snake_case, camelCase, dotted names.
_IDENTIFIER = re.compile(r"`|\b\w+_\w+\b|\b[a-z]+[A-Z]\w*\b|\b\w+\.\w+\b")

_SYSTEM = """\
You write one everyday analogy for a multiple-choice question of an exam about Claude \
Code, the Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent \
design. The learner reads it in the briefing BEFORE answering, so it helps them see the \
situation, never the answer. You are not told which answer is correct.

RULES
- 0 or 1 analogy. The setup is 1 to 3 short sentences, at most {{WORDS}} words: an \
everyday situation (an office, a kitchen, a library, a workshop) whose parts mirror the \
scenario's components and what goes wrong between them.
- Stop at the problem. Never say what anyone does about it, never hint at a remedy: no \
"so you have to", "need to", "must", "should", "instead".
- Everyday words only: no product, tool, API, setting or technical term, no identifier, \
no number the question does not give.
- Mirror only the SCENARIO and QUESTION (the ENTITIES list), never what an answer \
proposes. The answers are shown only so you know what the options contend over: do not \
describe, hint at or mirror any of them.
- mapping: each everyday element of the setup (its exact words in the setup) with the \
id of the ENTITIES item it stands for; 1 to {{LINKS}} items.
- Return an empty setup and an empty mapping when the question is clear as stated, or \
when any comparison you can think of would show what should be done.

STYLE (from another question, not this one):
  setup: "A chef keeps the house recipe card pinned above the stove. A new cook at a \
second kitchen gets only the order slip; the card stays pinned in the first kitchen."
  mapping: chef's recipe card -> the stored instructions, second kitchen -> the other \
environment, order slip -> the request

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every field \
present ([] for an empty list, "" for no setup), no markdown fences, no prose:
{{SKELETON}}\
"""


def messages(
    q: KeyFreeQuestion, decomposition: QuestionDecomposition, background: Background | None = None
) -> tuple[str, str]:
    """The (system, user) messages that write the analogy of a question, from the
    key-free view, the scenario's entities and the background facts (the key never
    enters them)."""
    system = (
        _SYSTEM.replace("{{WORDS}}", str(PROMPT_WORDS))
        .replace("{{LINKS}}", str(MAX_LINKS))
        .replace("{{SKELETON}}", schema_skeleton(Analogy))
    )
    paragraph, stem, answers = source_parts(q)
    blocks = []
    if paragraph:
        blocks.append(f"SCENARIO (background):\n{paragraph}")
    blocks.append(f"QUESTION:\n{stem}")
    blocks.append(
        "ANSWERS (candidates, not facts - never mirror them):\n"
        + "\n".join(f"  {letter(i)}. {a}" for i, a in enumerate(answers))
    )
    entities = [
        {"id": e.id, "name": e.name, "type": e.type, "aliases": list(e.aliases)}
        for e in scenario_view(decomposition, q).entities
    ]
    blocks.append(f"ENTITIES:\n{json.dumps(entities, ensure_ascii=False, separators=(',', ':'))}")
    facts = [f.text for f in background.facts] if background is not None else []
    if facts:
        blocks.append("HOW THE COMPONENTS WORK:\n" + "\n".join(f"- {t}" for t in facts))
    return system, "\n\n".join(blocks)


def input_key(doc: dict, decomposition: QuestionDecomposition, background: Background | None = None) -> str:
    """The input key of the analogy written from `decomposition` and `background`."""
    return step_key(CODE_VERSION, *messages(key_free(doc), decomposition, background))


def _technical_names(decomposition: QuestionDecomposition, text: str) -> list[str]:
    """The names and aliases of non-actor entities that `text` uses (an actor, "the
    team", may well have an everyday counterpart of the same name)."""
    normalized = normalize(text)
    found = []
    for entity in decomposition.entities:
        if entity.type == "actor":
            continue
        for term in (entity.name, *entity.aliases):
            t = normalize(term)
            if len(t) >= MIN_TERM_CHARS and re.search(rf"\b{re.escape(t)}\b", normalized):
                found.append(term)
                break
    return found


def analogy_errors(
    doc: dict,
    decomposition: QuestionDecomposition,
    parsed: dict,
) -> list[str]:
    """The gate of an analogy, as sentences the model can act on (empty when it
    passes). See the module doc for the rules."""
    analogy, errors = parsed_model(Analogy, parsed)
    if analogy is None:
        return errors
    setup = analogy.setup.strip()
    if not setup:
        return [] if not analogy.mapping else ["an empty setup takes an empty mapping"]
    q = key_free(doc)
    words = len(setup.split())
    if words > MAX_WORDS:
        errors.append(f"the setup has {words} words, at most {MAX_WORDS}")
    if not analogy.mapping:
        errors.append("map each everyday element of the setup to an ENTITIES id")
    if len(analogy.mapping) > MAX_LINKS:
        errors.append(f"at most {MAX_LINKS} mapping items, got {len(analogy.mapping)}")
    ids = {e.id for e in scenario_view(decomposition, q).entities}
    normalized = normalize(setup)
    for link in analogy.mapping:
        if link.entity_id not in ids:
            errors.append(
                f"mapping {link.element!r} -> {link.entity_id!r} is not an ENTITIES id: "
                "mirror only the scenario's components"
            )
        if not link.element.strip() or normalize(link.element) not in normalized:
            errors.append(f"mapping element {link.element!r} must be words of the setup")
    technical = _technical_names(decomposition, setup)
    if technical:
        errors.append(
            f"names {', '.join(repr(t) for t in technical)}: use everyday words only, the "
            "mapping says what they stand for"
        )
    if _IDENTIFIER.search(setup):
        errors.append("has an identifier or code: use everyday words only")
    resolving = [m.group(0) for p in _RESOLVING if (m := p.search(setup))]
    if resolving:
        errors.append(f"resolves the problem ({', '.join(resolving)}): stop at what goes wrong")
    errors += fact_errors(setup, q, decomposition)
    return errors


async def analogy_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    model_id: ModelId,
    max_tokens: int | None = None,
    background: Background | None = None,
) -> tuple[Analogy, CallMeta]:
    """The analogy of one question, written key-free."""
    analogy, meta = await ask_step(
        llm,
        doc,
        messages(key_free(doc), decomposition, background),
        Analogy,
        model_id,
        max_tokens,
        what="analogy",
        errors=lambda parsed: analogy_errors(doc, decomposition, parsed),
    )
    analogy.setup = analogy.setup.strip()
    return analogy, meta


async def analogy_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the analogy of a decomposed question (404 without a current
    decomposition), conditional on the record not having been rewritten meanwhile. Its
    payoff, written for the old setup, goes with it."""
    record, decomposition = await decomposed_record(store, doc)
    background = read_background(record)
    analogy, meta = await analogy_item(llm, doc, decomposition, model_id, max_tokens, background)
    return await store_result(
        store,
        record,
        "analogy",
        analogy,
        meta,
        input_key(doc, decomposition, background),
        what="the analogy was written",
        clears=NO_ANALOGY_PAYOFF,
    )


async def _dry(c: DryCall):
    r = c.result
    decomposition = need(r.decomposition, "a decomposition")
    analogy, meta = await analogy_item(c.llm, c.doc, decomposition, c.model, background=r.background)
    r.analogy = analogy if analogy.setup else None
    r.analogy_payoff = ""
    return meta


STEP = Step(
    "analogy",
    "decomposition",
    "analogy_input_key",
    # An empty setup is a result too: the step ran.
    result=on_record("analogy_ica"),
    expected=on_decomposition(lambda doc, r, found: input_key(doc, found, read_background(r.decomposition))),
    run=model_step(analogy_and_store),
    needs="decompose",
    optional=True,
    dry=_dry,
)
