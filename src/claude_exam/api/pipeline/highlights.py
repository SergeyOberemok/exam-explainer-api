"""The keywords of a question (one model call, sees the key): the few phrases that tie
the question's decisive fact to what resolves it, highlighted wherever they occur (the
game shows, before answering, only those that give no answer away:
`game.domain.context_phrases`).

The step stores a plain list of phrases (`Highlights.phrases`), each copied word for
word from one of the question's texts, read as a whole: the scenario and stem, the
briefing the game shows, the answers, the feedback and explanation, the resolution, the
strategies played out and the analogy's payoff (`texts_of`). Nothing records where a
phrase sits: every reader finds the phrases in its own text by one rule (`find_spans`,
in `api/text.py`): the game in whatever it shows, `scripts/apply_highlights.py` in the vault
notes (`qlib.find_spans`, the same rule, pinned by `tests/test_highlights.py`).

The rule: case-insensitive; a phrase's words match with any whitespace between them;
a match starts and ends at a word boundary (no word character, `\\w`, just before or
just after it); longer phrases are matched first and a match overlapping one already
taken is skipped.

Phrases name the fix, so they are part of the answer key: compose puts them in
`key.highlights` and the game serves them only for a question the round has scored
(`GET /v2/game/rounds/{id}/highlights/{question_id}`); answer-side phrases would mark the
correct card before answering.

The model also reads what the vault's improvement passes found about the question: the
`### What sets each one apart` block of the problem hubs it belongs to (pushed with the
hub's synthesis, `problems.synthesis`): the hub's decisive fact and this question's own
line (`contrast_of`), and the misconception behind each wrong answer.

Gate (`highlights_errors`): `MIN_PHRASES`..`MAX_PHRASES` phrases of at most `MAX_WORDS`
words, each found in at least one text, none only small words, none a whole answer,
none repeated or inside another, no answer letters; at least one phrase in the question
(scenario, stem, briefing) and one in what resolves it (explanation, feedback,
resolution, play-out, payoff, the correct answer), and one phrase in both; no long text
more than `MAX_SHARE` highlighted. `highlights_warnings` is the soft check.

Stored on the decomposition record as `highlights`, `highlights_ica` and
`highlights_input_key`; writing a decomposition, a flow, a resolution or a play-out
clears it (`decompose.NO_HIGHLIGHTS`). Optional for the game (`hold.OPTIONAL_STAGES`).
"""

import json
import logging
import re
from collections.abc import Sequence
from typing import NamedTuple

from pydantic import ValidationError

from claude_exam.api.game.domain import answers_of, correct_indices, misconceptions_of
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.analogy_payoff import read_payoff
from claude_exam.api.pipeline.decompose import read_decomposition, source_parts
from claude_exam.api.pipeline.errors import MissingInput
from claude_exam.api.pipeline.flow import key_block, parsed_model
from claude_exam.api.pipeline.playout import read_resolution
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.schemas.decomposition import (
    DecompositionRecord,
    Highlights,
    Playout,
    SemanticPart,
)
from claude_exam.api.text import find_spans, normalize, phrase_pattern
from claude_exam.html_clean import clean_plain

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
MAX_ATTEMPTS = 3
MIN_PHRASES = 2
MAX_PHRASES = 12
# The prompt asks for at most 8 phrases of 5 words.
PROMPT_PHRASES = 8
PROMPT_WORDS = 5
MAX_WORDS = 6
MIN_CHARS = 3
# A text of at least `SHARE_MIN_WORDS` words may not be more than this much highlighted.
MAX_SHARE = 0.4
SHARE_MIN_WORDS = 20

_LETTERS = re.compile(r"\b(?i:option|answer|choice|strategy)s? +[A-J]\b")
_SMALL = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been "
    "it its this that these those not no can cannot do does did so than then into onto "
    "each every all any one two which what who when where how why".split()
)

# Which side of the question a text is on. The question: what the learner reads first.
QUESTION = "question"
# One answer's text.
ANSWER = "answer"
# What resolves the question: feedback, explanation, resolution, play-out, payoff.
RESOLUTION = "resolution"


class Text(NamedTuple):
    side: str
    where: str
    text: str


# ---------- the matching rule ----------


def occurs(text: str, phrase: str) -> bool:
    pattern = phrase_pattern(phrase)
    return pattern is not None and pattern.search(text) is not None


# ---------- what the step reads ----------


def read_parts(record: dict | None) -> list[SemanticPart]:
    try:
        return [SemanticPart.model_validate(p) for p in (record or {}).get("parts") or []]
    except ValidationError:
        return []


def read_playout(record: dict | None) -> Playout | None:
    stored = (record or {}).get("playout")
    try:
        return Playout.model_validate(stored) if stored else None
    except ValidationError:
        return None


def texts_of(doc: dict, record: dict | None, objectives: dict | None = None) -> list[Text]:
    """Every text of the question a phrase may be found in, with its side."""
    paragraph, stem, answers = source_parts(doc)
    prompt = doc.get("prompt") or {}
    correct = correct_indices(doc)
    texts = [Text(QUESTION, "the scenario", paragraph), Text(QUESTION, "the question", stem)]
    texts += [Text(QUESTION, f"briefing ({p.role})", p.text) for p in read_parts(record)]
    texts += [Text(ANSWER, f"answer {chr(65 + i)}", a) for i, a in enumerate(answers)]
    texts.append(Text(RESOLUTION, "the explanation", clean_plain(prompt.get("explanation") or "")))
    texts += [
        Text(RESOLUTION, f"feedback {chr(65 + i)}", clean_plain(f or ""))
        for i, f in enumerate(prompt.get("feedbacks") or [])
    ]
    resolution = read_resolution(record)
    if resolution is not None:
        texts.append(Text(RESOLUTION, "the rule", resolution.rule))
        texts += [Text(RESOLUTION, "a requirement", r) for r in resolution.answer_requirements]
        for o in resolution.options:
            texts.append(Text(RESOLUTION, f"reason {chr(65 + o.index)}", o.reason))
            texts.append(Text(RESOLUTION, f"consequence {chr(65 + o.index)}", o.consequence))
    played = read_playout(record)
    for o in played.options if played is not None else []:
        letter = chr(65 + o.index)
        texts += [Text(RESOLUTION, f"play-out {letter}", b.text) for b in o.beats]
        texts += [
            Text(RESOLUTION, f"finding {letter}", o.finding),
            Text(RESOLUTION, f"next move {letter}", o.next_move),
        ]
    texts.append(Text(RESOLUTION, "the analogy payoff", read_payoff(record)))
    for i, text in enumerate(misconceptions_of(objectives, len(answers), correct)):
        texts.append(Text(RESOLUTION, f"misconception {chr(65 + i)}", text))
    return [t for t in texts if t.text.strip()]


_APART = "### what sets each one apart"
_LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


# The duplicate-patterns pass notes near-duplicates on the same line; they name other
# questions, not this one's decisive fact.
_NEAR_DUPLICATE = re.compile(r"\s*Near-duplicate of [^→]*?(?=\s*→|$)")


def _flat(line: str) -> str:
    line = _LINK.sub(lambda m: m.group(2) or m.group(1), line)
    line = _NEAR_DUPLICATE.sub("", line)
    return line.replace("**", "").replace("`", "").strip()


def _apart_block(synthesis: str) -> list[str]:
    lines = synthesis.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().lower() == _APART]
    if not starts:
        return []
    block = []
    for line in lines[starts[0] + 1 :]:
        if line.startswith("#"):
            break
        if line.strip():
            block.append(line.strip())
    return block


def contrast_of(problems: list | None, title: str | None) -> list[str]:
    """What the problem hubs the question belongs to say sets it apart: each hub's
    decisive fact and the question's own line (by its vault title), flattened."""
    out = []
    for problem in sorted(problems or [], key=lambda p: (p.get("order") or 0, p.get("key") or "")):
        block = _apart_block(problem.get("synthesis") or "")
        if not block:
            continue
        head = next((line for line in block if not line.startswith("- ")), "")
        if head:
            out.append(f"{problem.get('title') or problem.get('key')}: {_flat(head)}")
        if not title:
            continue
        for line in block:
            match = _LINK.match(line[2:]) if line.startswith("- ") else None
            if match and match.group(1).strip().lower() == title.strip().lower():
                rest = line[2 + match.end() :].lstrip(" :")
                out.append(f"This question: {_flat(rest)}")
                break
    return out


# ---------- the messages ----------

_SYSTEM = """\
You mark the keywords of one multiple-choice question of an exam about Claude Code, the \
Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent design. \
After the learner answers, the game and the study notes highlight your phrases \
wherever they occur, so the learner sees which words of the question the answer turns \
on and where the explanation resolves them.

You get the question with its answers (the correct one marked), the feedback and the \
official explanation, the briefing the game shows, the resolution, the strategies \
played out, what a learner who picks each wrong answer believes, and, when there is \
one, what sets this question apart from its siblings that pose the same problem.

PICK {{MIN}} to {{PROMPT_MAX}} phrases:
- The decisive fact: the words of the question (scenario, question or briefing) the \
correct answer turns on: the defect, constraint, observed state or value that rules the \
other answers out. The CONTRAST lines, when given, name it.
- What resolves it: the words of the explanation, the feedback, the resolution or the \
correct answer that answer that fact (the mechanism, the setting, the property).
- Prefer phrases that occur in several texts, in the question AND in the explanation \
or resolution: one phrase then links both ends.
- Wording variants are separate phrases: if the question says "async output" and the \
explanation "async hooks", list both.
- Phrases of 2 to {{WORDS}} words. A single word only when it is a term written as one \
(an identifier or value such as "tool_choice", "BM25", "71%", "onFailure") or one the \
texts put in quotes; never a plain word such as "retry" or "contents".

RULES
- Copy every phrase word for word from the texts below (case does not matter): 1 to \
{{WORDS}} words, never a sentence, never a whole answer.
- No generic word of the topic ("agent", "tool call", "the model", "Claude") unless the \
question turns on it; no phrase of small words only.
- No phrase inside another phrase you list; no repeats.
- Never refer to an answer by letter.
- Be sparing: a highlight loses its value when everything is marked.

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, no markdown \
fences, no prose:
{{SKELETON}}\
"""


def messages(
    doc: dict, record: dict | None, objectives: dict | None, contrast: Sequence[str]
) -> tuple[str, str]:
    """The (system, user) messages that pick the question's phrases; 404 without a
    current resolution."""
    resolution = read_resolution(record)
    if resolution is None:
        raise MissingInput("question has no current resolution")
    system = (
        _SYSTEM.replace("{{MIN}}", str(max(MIN_PHRASES, 3)))
        .replace("{{PROMPT_MAX}}", str(PROMPT_PHRASES))
        .replace("{{WORDS}}", str(PROMPT_WORDS))
        .replace("{{SKELETON}}", schema_skeleton(Highlights))
    )
    blocks = [key_block(doc)]
    parts = read_parts(record)
    if parts:
        blocks.append(
            "BRIEFING (what the game shows before answering):\n"
            + "\n".join(f"- {p.role}: {p.text}" for p in parts)
        )
    lines = [f"  rule: {resolution.rule}"]
    lines += [f"  requirement: {r}" for r in resolution.answer_requirements]
    for o in sorted(resolution.options, key=lambda o: o.index):
        lines.append(f"  {chr(65 + o.index)} ({o.verdict}): {o.reason}")
        if o.consequence:
            lines.append(f"     consequence: {o.consequence}")
    blocks.append("RESOLUTION:\n" + "\n".join(lines))
    played = read_playout(record)
    if played is not None:
        lines = []
        for o in sorted(played.options, key=lambda o: o.index):
            beats = " / ".join(b.text for b in o.beats)
            lines.append(
                f"  {chr(65 + o.index)}: {beats}\n     finding: {o.finding}\n     next move: {o.next_move}"
            )
        blocks.append("STRATEGIES PLAYED OUT:\n" + "\n".join(lines))
    payoff = read_payoff(record)
    if payoff:
        blocks.append(f"ANALOGY PAYOFF:\n{payoff}")
    count = len(answers_of(doc))
    beliefs = [
        f"  {chr(65 + i)}: {text}"
        for i, text in enumerate(misconceptions_of(objectives, count, correct_indices(doc)))
        if text
    ]
    if beliefs:
        blocks.append("WHAT A LEARNER WHO PICKS EACH WRONG ANSWER BELIEVES:\n" + "\n".join(beliefs))
    if contrast:
        blocks.append(
            "CONTRAST (what sets this question apart among the questions of its problem):\n"
            + "\n".join(f"  {line}" for line in contrast)
        )
    return system, "\n\n".join(blocks)


def input_key(doc: dict, record: dict | None, objectives: dict | None, contrast: Sequence[str]) -> str | None:
    """The input key of the phrases (None without a current resolution)."""
    if read_resolution(record) is None:
        return None
    return step_key(CODE_VERSION, *messages(doc, record, objectives, contrast))


# ---------- the gate ----------


def decode_phrases(parsed: dict) -> dict:
    """A reply whose `phrases` came as a JSON string, with the list in its place."""
    phrases = parsed.get("phrases")
    if isinstance(phrases, str) and phrases.lstrip().startswith("["):
        try:
            return {**parsed, "phrases": json.loads(phrases)}
        except ValueError:
            return parsed
    return parsed


def shared_phrases(texts: list[Text], correct: set[int], limit: int = 5) -> list[str]:
    """Runs of 2 to 4 words the question side and the resolving side both contain (not
    only small words), longest first: what a repair note offers when no phrase links
    them."""
    asked = [t.text for t in texts if t.side == QUESTION]
    resolving = [t.text for t in texts if _resolving(t, correct)]
    found: dict[str, None] = {}
    for text in asked:
        words = re.findall(r"[\w'%.-]+", text)
        for size in (4, 3, 2):
            for i in range(len(words) - size + 1):
                run = [w.strip(".") for w in words[i : i + size]]
                if not all(run) or all(w.lower() in _SMALL for w in run):
                    continue
                if run[0].lower() in _SMALL or run[-1].lower() in _SMALL:
                    continue
                phrase = " ".join(run)
                if phrase.lower() in (f.lower() for f in found):
                    continue
                if any(occurs(r, phrase) for r in resolving):
                    found[phrase] = None
    ordered = sorted(found, key=lambda p: -len(p.split()))
    kept: list[str] = []
    for phrase in ordered:
        if not any(occurs(k, phrase) for k in kept):
            kept.append(phrase)
    return kept[:limit]


# A one-word phrase is a term when it is written like one: with `_`, a digit, `%`, `-` or
# `.` inside, or a capital after its first letter (`tool_choice`, `71%`, `BM25`,
# `onFailure`, `--max-turns`), or when a text quotes it (`"auto"`).
_TERM = re.compile(r"[_\d%.\-]|.[A-Z]")


def is_term(word: str, texts: list[Text]) -> bool:
    if _TERM.search(word):
        return True
    quoted = re.compile(rf"([\"'`“‘]){re.escape(word)}[\"'`”’]", re.IGNORECASE)
    return any(quoted.search(t.text) for t in texts)


def _hits(phrase: str, texts: list[Text]) -> list[Text]:
    return [t for t in texts if occurs(t.text, phrase)]


def _resolving(t: Text, correct: set[int]) -> bool:
    return t.side == RESOLUTION or (t.side == ANSWER and (ord(t.where[-1]) - 65) in correct)


def highlights_errors(doc: dict, texts: list[Text], parsed: dict) -> list[str]:
    """The gate of the phrases, as sentences the model can act on (empty when they pass)."""
    found, errors = parsed_model(Highlights, parsed)
    if errors:
        return errors
    phrases = [p.strip() for p in found.phrases]
    if not MIN_PHRASES <= len(phrases) <= MAX_PHRASES:
        errors.append(f"list {MIN_PHRASES} to {MAX_PHRASES} phrases (got {len(phrases)})")
    answers = {normalize(t.text) for t in texts if t.side == ANSWER}
    correct = set(correct_indices(doc))
    seen: set[str] = set()
    on_question = on_resolution = linked = False
    for phrase in phrases:
        words = phrase.split()
        if not words or len(phrase) < MIN_CHARS:
            errors.append(f"{phrase!r} is too short: give a phrase of real words")
            continue
        if len(words) > MAX_WORDS:
            errors.append(f"{phrase!r} has {len(words)} words, at most {MAX_WORDS}")
        if normalize(phrase) in seen:
            errors.append(f"{phrase!r} is listed twice")
            continue
        seen.add(normalize(phrase))
        if len(words) == 1 and not is_term(phrase, texts):
            errors.append(
                f"{phrase!r} is one plain word, which would light up everywhere: give the "
                "phrase it belongs to (2 or more words), or a term"
            )
        if all(w.lower().strip(".,;:!?\"'()") in _SMALL for w in words):
            errors.append(f"{phrase!r} has only small words: mark what the question turns on")
        if _LETTERS.search(phrase):
            errors.append(f"{phrase!r} refers to an answer by letter")
        if normalize(phrase) in answers:
            errors.append(f"{phrase!r} is a whole answer: mark the words in it that matter")
        others = [o for o in phrases if o.strip() and o.strip() != phrase]
        inside = [o for o in others if len(o.strip()) > len(phrase) and occurs(o, phrase)]
        if inside:
            errors.append(f"{phrase!r} is inside {inside[0].strip()!r}: keep one of them")
        hits = _hits(phrase, texts)
        if not hits:
            errors.append(f"{phrase!r} occurs in none of the texts: copy it word for word from one")
            continue
        question = any(t.side == QUESTION for t in hits)
        resolving = any(_resolving(t, correct) for t in hits)
        on_question |= question
        on_resolution |= resolving
        linked |= question and resolving
    if errors:
        return errors
    if not on_question:
        errors.append(
            "no phrase occurs in the question (scenario, question or briefing): mark its decisive fact"
        )
    if not on_resolution:
        errors.append(
            "no phrase occurs in the explanation, feedback, resolution or the correct answer: mark what resolves the decisive fact"
        )
    if on_question and on_resolution and not linked:
        shared = shared_phrases(texts, correct)
        errors.append(
            "no phrase occurs both in the question and in what resolves it: add the words "
            "they share" + (f", for example {', '.join(repr(p) for p in shared)}" if shared else "")
        )
    for t in texts:
        if len(t.text.split()) < SHARE_MIN_WORDS:
            continue
        covered = sum(end - start for start, end in find_spans(t.text, phrases))
        if covered > MAX_SHARE * len(t.text):
            errors.append(
                f"{t.where} would be {round(100 * covered / len(t.text))}% highlighted: "
                "use fewer or shorter phrases"
            )
    return errors


def highlights_warnings(texts: list[Text], phrases: Sequence[str]) -> list[str]:
    """Soft checks: a phrase found in one text only, none found in the briefing."""
    warnings = []
    for phrase in phrases:
        hits = _hits(phrase, texts)
        if len(hits) == 1:
            warnings.append(f"{phrase!r} occurs only in {hits[0].where}")
    if any(t.where.startswith("briefing") for t in texts) and not any(
        _hits(p, [t for t in texts if t.where.startswith("briefing")]) for p in phrases
    ):
        warnings.append("no phrase occurs in the briefing the game shows")
    return warnings


# ---------- running it ----------


async def highlights_item(
    llm: InterrogationService,
    doc: dict,
    record: dict | None,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    objectives: dict | None,
    contrast: Sequence[str],
) -> tuple[Highlights, CallMeta]:
    """The phrases of one question with a current resolution."""
    system, user = messages(doc, record, objectives, contrast)
    texts = texts_of(doc, record, objectives)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="highlights",
        validate=lambda parsed: highlights_errors(doc, texts, parsed),
        transform=decode_phrases,
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=Highlights,
        label=doc.get("_id"),
    )
    found = Highlights(phrases=[p.strip() for p in Highlights.model_validate(parsed).phrases])
    for warning in highlights_warnings(texts, found.phrases):
        logger.info("highlights of %s: %s", doc.get("_id"), warning)
    return found, meta


def read_highlights(record: dict | None) -> list[str]:
    """The stored phrases of a decomposition record ([] without them)."""
    stored = (record or {}).get("highlights")
    try:
        return list(Highlights.model_validate(stored).phrases) if stored else []
    except ValidationError:
        return []


async def highlights_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    objectives: dict | None,
    contrast: Sequence[str],
) -> DecompositionRecord:
    """Write the phrases of a question with a current resolution (404 otherwise),
    conditional on the record not having been rewritten meanwhile."""
    record = await store.current(doc)
    if read_decomposition(record, doc) is None:
        raise MissingInput("question has no current decomposition")
    found, meta = await highlights_item(
        llm, doc, record, model_id, max_tokens, objectives=objectives, contrast=contrast
    )
    stored = await store.set_if_unchanged(
        record,
        {
            "highlights": found.model_dump(),
            "highlights_ica": meta.model_dump(),
            "highlights_input_key": input_key(doc, record, objectives, contrast),
        },
        conflict="decomposition changed while the highlights were written; retry",
    )
    return DecompositionRecord(**stored)
