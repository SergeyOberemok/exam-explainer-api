"""The background of a question (one model call, key-free): how the components the
question names work, the knowledge a reader needs to judge its options.

A well-explained question can be solved from its briefing plus one or two general facts
the question takes for granted. In "web_fetch cannot reach a site with no public
address", the briefing states the private network and the failure on every fetch, but
not that `web_fetch` is a server tool and so runs on Anthropic's platform, outside that
network: with that fact a reader can see why a retry, a prompt or `allowed_domains`
leaves the request where it is. The decomposition may not write such facts (it records
only what the question says, `decompose.py`), so this step does, and the briefing
(`briefing.py`) shows them as `background` parts.

The facts are shown BEFORE answering and come from what the model knows, which tends to
be the answer itself, so:

- the model gets the key-free question (`question_view.key_free`: scenario, stem,
  answers as neutral candidates) and only the scenario's entities
  (`source.scenario_view`); never the key, the feedback or the explanation;
- the gate (`background_errors`) refuses, as sentences the model can act on:
  - more than `MAX_FACTS` facts, or one longer than `MAX_WORDS` words;
  - a fact that is about no scenario entity, or lists an id that is not one;
  - a fact that names an entity no scenario text names, or repeats an answer
    (`leaks.leak`, the wide set: such an entity is what an answer proposes);
  - a distinctive word that an answer uses and the scenario and stem do not
    (`leaks.answer_words`: an identifier, "allowed_domains", or the one-word name of an
    answer-only entity, "Backoff"): an answer's own word is its mechanism. Plain
    words found only in the answers ("message", "read") pass: they cannot be avoided;
  - a verdict or outcome word (`option_flows.verdict_words`) or advice ("should",
    "instead") that the scenario and stem do not use;
  - a number the scenario and stem do not give, or an answer letter;
  - a fact that repeats the scenario, or an earlier fact (`briefing.restates`: most of
    the fact's own words, so a short stem does not set the bar): it must add what the
    question does not say.
  No facts at all is a valid reply: a question that turns on what it states, or whose
  needed fact is what an answer proposes, gets none.
- `background_warnings` is the soft check (dry run, report): the caller passes the
  correct indices, and it says when the facts share clearly more words with a correct
  answer than with the others. It sees words only: a paraphrase of the correct
  mechanism ("already installed" for "pre-installed") passes it and the gate, so the
  facts of a backfill are to be read.

It reads the decomposition only, so only writing a decomposition clears it
(`decomposed.NO_BACKGROUND`); stored on the `question_decomposition` record. It is
optional for the game (`switches.OPTIONAL_STAGES`): the briefing builds without it.
"""

import json
import logging
import re

from claude_exam.api.content.leaks import answer_only, answer_words, leak, points_at_correct
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.question_view import KeyFreeQuestion, key_free
from claude_exam.api.content.schemas import (
    Background,
    DecompositionRecord,
    QuestionDecomposition,
)
from claude_exam.api.content.source import scenario_view, source_parts
from claude_exam.api.core.text import normalize
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decomposed import NO_BACKGROUND_CHECK, decomposed_record, store_result
from claude_exam.api.pipeline.draft import DryCall, need
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step import Step, model_step, on_decomposition, on_record
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.pipeline.steps.briefing import restates
from claude_exam.api.pipeline.steps.option_flows import verdict_words
from claude_exam.api.questions.domain import correct_indices, letter

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply (the
# prompt is in the input key, `step_key.py`).
CODE_VERSION = "1"
MAX_FACTS = 3
# The prompt asks for 20.
MAX_WORDS = 25
PROMPT_WORDS = 20

# Advice tells the reader what to do, which is choosing an option for them.
_ADVICE = [re.compile(rf"\b{w}\b", re.IGNORECASE) for w in (r"should", r"instead", r"better to")]
_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b")

_SYSTEM = """\
You write the background knowledge a learner needs for one multiple-choice question of \
an exam about Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt \
engineering, tool use and agent design. The learner reads a short briefing of the \
scenario before answering. Many questions turn on how a component the scenario names \
works: where it runs, what it can reach, what a setting the scenario names controls, \
what a named feature does or loads. A learner who knows that can judge every option \
alone. You write those facts. You are not told which answer is correct, and no fact \
may hint at it.

RULES
- 0 to {{MAX_FACTS}} facts. Each is one sentence of at most {{WORDS}} words: \
documented, general behaviour of the product you are sure of, true in any scenario, not \
a guess about this team's setup.
- Only about components the SCENARIO or QUESTION names (the ENTITIES list). Each fact \
lists in entity_ids the ids of the entities it is about.
- Never about what an answer proposes. The answers are shown only so you know what the \
options contend over: do not name, describe or hint at a tool, setting, feature or \
mechanism that only an answer mentions, and use no word that only the answers use.
- Do not judge, compare or advise: no words such as correct, best, better, fixes, \
solves, fails, effective, reliable, should, instead.
- Do not repeat the scenario or the question: each fact adds what they do not say.
- No numbers the question does not give. Never refer to an answer or its letter.
- Write a fact only when the question depends on it: without it, a reader could not \
follow why the scenario fails or what its components can and cannot do. Most \
questions need one fact or none; never add facts to reach the maximum, and never state \
the obvious (what a system prompt or a tool is).
- Return no facts when the question turns only on what it states, or when the fact it \
needs is what an answer proposes.

STYLE (examples from other questions, not this one):
- "A project's CLAUDE.md is loaded into every Claude Code session started in that \
project."
- "The Batches API processes requests asynchronously, with results available within \
24 hours."

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every field \
present ([] for an empty list), no markdown fences, no prose:
{{SKELETON}}\
"""


def messages(q: KeyFreeQuestion, decomposition: QuestionDecomposition) -> tuple[str, str]:
    """The (system, user) messages that write the background of a question, from the
    key-free view and the scenario's entities (the key never enters them)."""
    system = (
        _SYSTEM.replace("{{MAX_FACTS}}", str(MAX_FACTS))
        .replace("{{WORDS}}", str(PROMPT_WORDS))
        .replace("{{SKELETON}}", schema_skeleton(Background))
    )
    paragraph, stem, answers = source_parts(q)
    blocks = []
    if paragraph:
        blocks.append(f"SCENARIO (background):\n{paragraph}")
    blocks.append(f"QUESTION:\n{stem}")
    blocks.append(
        "ANSWERS (candidates, not facts - never write about them):\n"
        + "\n".join(f"  {letter(i)}. {a}" for i, a in enumerate(answers))
    )
    entities = [
        {"id": e.id, "name": e.name, "type": e.type, "aliases": list(e.aliases)}
        for e in scenario_view(decomposition, q).entities
    ]
    blocks.append(f"ENTITIES:\n{json.dumps(entities, ensure_ascii=False, separators=(',', ':'))}")
    return system, "\n\n".join(blocks)


def input_key(doc: dict, decomposition: QuestionDecomposition) -> str:
    """The input key of the background written from `decomposition` (`step_key.py`)."""
    return step_key(CODE_VERSION, *messages(key_free(doc), decomposition))


def fact_errors(text: str, q: KeyFreeQuestion, decomposition: QuestionDecomposition) -> list[str]:
    """Why one fact's text may not be shown before answering ([] when it may): the text
    rules of the gate, shared with the briefing's last check."""
    paragraph, stem, _ = source_parts(q)
    scenario = f"{paragraph}\n{stem}"
    errors = []
    reason = leak(text, answer_only(q, decomposition))
    if reason:
        errors.append(f"{reason}: write only about the scenario's components")
    words = answer_words(text, q, decomposition)
    if words:
        errors.append(
            f"uses {', '.join(repr(w) for w in words)}, which only the answers use: "
            "describe how the scenario's components work, not what an answer proposes"
        )
    judged = verdict_words(text, normalize(scenario)) + [
        m.group(0) for p in _ADVICE if (m := p.search(text)) and not p.search(scenario)
    ]
    if judged:
        errors.append(f"judges or advises ({', '.join(judged)}): state how it works only")
    if _LETTERS.search(text):
        errors.append("refers to an answer: remove it")
    numbers = invented_numbers(scenario, [text])
    if numbers:
        errors.append(f"has a number the question does not give ({', '.join(numbers)})")
    return errors


def background_errors(doc: dict, decomposition: QuestionDecomposition, parsed: dict) -> list[str]:
    """The gate of a background, as sentences the model can act on (empty when it
    passes). See the module doc for the rules."""
    background, errors = parsed_model(Background, parsed)
    if background is None:
        return errors
    q = key_free(doc)
    paragraph, stem, _ = source_parts(q)
    if len(background.facts) > MAX_FACTS:
        return [f"at most {MAX_FACTS} facts, got {len(background.facts)}"]
    ids = {e.id for e in scenario_view(decomposition, q).entities}
    earlier: list[str] = []
    for n, fact in enumerate(background.facts, start=1):
        where = f"fact {n}"
        text = fact.text.strip()
        if not text:
            errors.append(f"{where} is empty")
            continue
        if len(text.split()) > MAX_WORDS:
            errors.append(f"{where} has {len(text.split())} words, at most {MAX_WORDS}")
        if not fact.entity_ids:
            errors.append(f"{where} lists no entity: name the ENTITIES it is about")
        unknown = [i for i in fact.entity_ids if i not in ids]
        if unknown:
            errors.append(
                f"{where} lists {', '.join(unknown)}, which are not ENTITIES ids: "
                "write only about the scenario's components"
            )
        errors += [f"{where} {e}" for e in fact_errors(text, q, decomposition)]
        if restates(text, [s for s in (paragraph, stem) if s]):
            errors.append(f"{where} repeats the question: add what it does not say")
        elif restates(text, earlier):
            errors.append(f"{where} repeats an earlier fact")
        earlier.append(text)
    return errors


def background_warnings(doc: dict, background: Background, correct: list[int]) -> list[str]:
    """A soft check (never rejects): whether the facts point at a correct answer
    (`leaks.points_at_correct`). The caller passes `correct`, so this module never reads
    the key."""
    texts = [f.text for f in background.facts]
    warning = points_at_correct(texts, key_free(doc), correct, what="the background") if texts else ""
    return [warning] if warning else []


async def background_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[Background, CallMeta]:
    """The background of one question, written key-free."""
    background, meta = await ask_step(
        llm,
        doc,
        messages(key_free(doc), decomposition),
        Background,
        model_id,
        max_tokens,
        what="background",
        errors=lambda parsed: background_errors(doc, decomposition, parsed),
    )
    for fact in background.facts:
        fact.text = fact.text.strip()
    return background, meta


async def background_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    """Write the background of a decomposed question (404 without a current
    decomposition), conditional on the record not having been rewritten meanwhile."""
    record, decomposition = await decomposed_record(store, doc)
    background, meta = await background_item(llm, doc, decomposition, model_id, max_tokens)
    return await store_result(
        store,
        record,
        "background",
        background,
        meta,
        input_key(doc, decomposition),
        what="the background was written",
        clears=NO_BACKGROUND_CHECK,
    )


async def _dry(c: DryCall):
    decomposition = need(c.result.decomposition, "a decomposition")
    c.result.background, meta = await background_item(c.llm, c.doc, decomposition, c.model)
    c.warnings.extend(background_warnings(c.doc, c.result.background, correct_indices(c.doc)))
    return meta


STEP = Step(
    "background",
    "decomposition",
    "background_input_key",
    # A background with no facts is a result too: the step ran.
    result=on_record("background_ica"),
    expected=on_decomposition(lambda doc, r, found: input_key(doc, found)),
    run=model_step(background_and_store),
    needs="decompose",
    optional=True,
    dry=_dry,
)
