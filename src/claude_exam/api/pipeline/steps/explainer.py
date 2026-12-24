"""The explainer of a question (one model call, sees the key): what makes it
understandable once it is answered, in simple words.

The official feedback says of each answer why it is right or wrong, one at a time. What a
reader misses is the argument: what to ask of every answer, and how each does on it.
`case.py` already says why the problem happens (`cause`) and what follows from each wrong
answer (`if_wrong`), so this step gets them and writes only what is missing:

- `fact`: the product rule the question turns on ("" when what it says is enough);
- `tests`: the question to ask of every answer. One is enough for about half of the
  questions; the others need two (two conditions, or two faults to fix), and a question
  over several separate cases (four kinds of error, each with its own handling) one each;
- `options`: per answer and test, whether it passes and what is seen;
- `trap`: the wrong answer nearest to a correct one, what both share and what separates
  them;
- `terms`: the words the answer depends on, in plain words;
- `ignore`: what the scenario paragraph says that does not matter here (none without a
  paragraph: a question written for itself has little to ignore);
- `rule`: what to take to similar questions.

Gate (`explainer_errors`): the word limits (a sentence has at least `MIN_WORDS`: a
repaired reply once filled `fact` with a note to itself), no answer letter inside a sentence, no number
the source does not give, terms the question or its answers use, a trap that is one of `trap_candidates`
(the answers tagged tempting, and the wrong answer worded most like a correct one: the
tags miss a twin that differs in one name), and the table itself: every correct answer
passes every test, every wrong one fails at least one, no test is passed by all, no two give the same verdicts, and no pass
is one the answer did not earn ("not needed here", "works, but ..."; `_NO_PASS`). So
the tests do separate the answers as far as the reply judges them; whether each verdict
is true is for a reader to check.

It is part of the answer key: `compose` puts it in the game document's `key`, which is
sent only with a scored answer. Stored in
`question_explainer`, one record per question. The input key covers the question, its
answers, key, feedback, explanation, misconceptions and case.
"""

import logging
import re

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.records import misconceptions_of
from claude_exam.api.content.source import key_block, source_parts
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.core.text import content_words, normalize
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.records import ExplainerRepository
from claude_exam.api.pipeline.schemas.explainer import ExplainerReply, QuestionExplainer
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.questions.domain import correct_indices, letter

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
MAX_TESTS = 4
MAX_TERMS = 3
MAX_IGNORE = 2
MIN_WORDS = 5
# Words per text: what the prompt asks for, and what the gate accepts.
LIMITS = {
    "fact": (35, 45),
    "test": (16, 22),
    "result": (8, 12),
    "shared": (18, 24),
    "difference": (30, 38),
    "meaning": (20, 26),
    "ignore": (15, 20),
    "rule": (30, 38),
}

# A verdict that is none: the answer passes for a point it does not touch, or the result
# takes the pass back.
_NO_PASS = re.compile(
    r"\bnot (?:needed|relevant|applicable|its topic|touched on|(?:an? |the )?(?:\w+ )?(?:issue|cause))\b"
    r"|\bsays nothing\b|\bnothing is said\b|\bmakes no\b.*\bclaim\b|\bcovers? (?:it|this)\b|\bbut\b",
    re.IGNORECASE,
)
# A test is answered by yes or no.
_OPEN_QUESTION = re.compile(r"^\s*(?:how|what|which|who|where|when|why)\b", re.IGNORECASE)
_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b")
# "A commits the file": the letter A before a verb, not the article ("A malicious page").
_LETTER_A = re.compile(r"(?:^|[.;:] )A (?!series\b)[a-z]+(?<![sui])s\b")
_BARE_LETTER = re.compile(r"(?<![\w-])[B-J](?![\w#+-])")
_NUMBER_WORDS = {
    "one": "1",
    "single": "1",
    "two": "2",
    "both": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_SYSTEM = """\
You explain one multiple-choice question of an exam about Claude Code, the Claude Agent \
SDK, the Claude API, MCP, prompt engineering, tool use and agent design, to a learner who \
has just answered it and did not understand it. English is not the learner's first \
language. You get the question, its answers with the key and the official feedback, the \
official explanation, and a short note on the cause and on what each wrong answer leads \
to. The learner sees that note next to your text: do not repeat it.

Your job is the ARGUMENT: what to ask of every answer, and how each one does.

WHAT TO WRITE
- "fact": the one product rule the learner has to know, when the question cannot be \
solved from what it says. State it in general terms. At most {{fact}} words. "" when the \
scenario alone is enough.
- "tests": the yes/no question to ask of EVERY answer, at most {{test}} words, worded so \
that "yes" is good. Never start it with how, what or which. Think first about what really \
separates the correct answer from each wrong one.
  - Prefer ONE test, the one that goes to the cause.
  - Two tests that give the same yes and no for every answer are one test: keep the \
simpler one.
  - Use TWO when the correct answer has to meet two conditions, or when a wrong answer \
fixes the problem but breaks something else the question requires. When the question \
states a requirement (must, requires, still needs, without ...) that a wrong answer \
breaks, that requirement is a test.
  - Use three or four only when the question lists separate cases that each need their own \
handling (one test per case).
  - A test asks what the answer DOES in this situation, never whether it is correct, best \
or recommended, and does not name the correct answer's own solution when a more basic \
question exists ("Is there only one copy left to update?" before "Does it use a remote \
server?").
  - When the answers are statements and the question asks which one is accurate, use one \
test: whether the statement matches how the product works, naming the point in dispute \
("Does it describe correctly what counts toward the prompt length?"). Each "result" then \
says what is true instead of the wrong claim. Use this one test even when each wrong \
statement is wrong about a different point.
- "options": one item for EVERY answer in order, with its letter in "answer" and one entry \
in "results" per test: "passes" true or false, and "result", what you see when you apply \
the test, at most {{result}} words. Say the concrete state ("Three copies, one per team"), \
not a verdict ("Does not work").
  - Every correct answer passes every test. Every wrong answer fails at least one. Each \
test is failed by at least one answer.
  - "passes" is true only when the answer itself makes the test true, by the official \
feedback. An answer that does not touch the point, or only might do it, fails the test: \
an answer that only sets a limit measures nothing, and an answer that uses another tool \
instead does not fix the first one. \
Never pass an answer because the point is "not needed", "not its topic" or covered by \
another answer, and never write a passing result with a "but".
  - Judge every test on its own words. A wrong answer that does what the test asks passes \
it, even when it fails another test.
  - When several answers are correct, each one does a part of the work. The first test \
then asks whether the answer removes ONE of the causes ("Does it remove one of the two \
faults?"), and its results name which one. Never use one test per correct answer: the \
other correct answer would fail it.
- "trap": the wrong answer that is nearest to the correct one, from TRAP CANDIDATES. \
"shared": what is true of BOTH this answer and the correct one, starting with "Both", at \
most {{shared}} words; check it against the correct answer before you write it. \
"difference": the one thing that separates them, saying what each of the two does, at most \
{{difference}} words.
- "terms": 0 to {{MAX_TERMS}} technical terms the answer depends on, exactly as the \
question or its answers write them, each with a "meaning" in everyday words, at most \
{{meaning}} words. Skip terms every developer knows and terms "fact" already explains.
- "ignore": 0 to {{MAX_IGNORE}} facts of the SCENARIO (background) block that look \
important but change nothing for this question, at most {{ignore}} words each: name the \
fact only, with no comment. Never list a fact that is a clue, that rules out one of the \
answers, or that your other fields use. [] when there is none, and always [] without a \
SCENARIO block.
- "rule": what to remember for similar questions, in the form "When ..., ...", without \
this scenario's names, at most {{rule}} words.

RULES
- The official feedback and explanation are the source of truth. Add no technical claim \
they do not support.
- Short sentences, everyday words, active voice. No idioms.
- Never refer to an answer by its letter inside a text: say what it does.
- No number the question, feedback or explanation does not give.

EXAMPLE (another question: a chat resends its whole history on every turn and gets \
expensive; correct: cache the repeated start; wrong: drop old turns, lower max_tokens)
{"fact": "The API can store the unchanged start of a request and read it again at a much \
lower price. This is prompt caching.", "tests": ["Does the repeated history cost less on \
each turn?", "Can the assistant still read the whole conversation?"], "options": \
[{"answer": "A", "results": [{"passes": true, "result": "Fewer tokens are sent"}, \
{"passes": false, "result": "The first turns are gone"}]}, {"answer": "B", "results": \
[{"passes": true, "result": "Read from the cache at a low price"}, {"passes": true, \
"result": "Nothing is removed"}]}, {"answer": "C", "results": [{"passes": false, \
"result": "Only the reply gets shorter"}, {"passes": true, "result": "Nothing is \
removed"}]}], "trap": {"answer": "A", "shared": "Both make each request cheaper.", \
"difference": "Dropping turns removes information. Caching keeps it and only lowers the \
price."}, \
"terms": [{"term": "max_tokens", "meaning": "The upper limit for the length of the reply. \
It does not change what you send."}], "ignore": [], "rule": "When a request repeats the \
same long start, cache that start instead of removing content the model needs."}

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every field \
present, no markdown fences, no prose:
{{SKELETON}}\
"""


def current_case(doc: dict, record: dict | None) -> dict | None:
    """The question's case, when it was written for the question's text as it is."""
    return record if record and record.get("text_hash") == text_hash(doc) else None


def trap_candidates(doc: dict, tags: dict | None) -> list[int]:
    """The wrong answers a trap may name: those the objectives step tagged tempting, and
    the one that shares most of its words with a correct answer."""
    _paragraph, _stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    wrong = [i for i in range(len(answers)) if i not in correct]
    words = [set(content_words(a)) for a in answers]

    def likeness(i: int) -> float:
        return max(
            (len(words[i] & words[c]) / max(1, len(words[i] | words[c])) for c in correct), default=0.0
        )

    tempting = [i for i in (tags or {}).get("tempting") or [] if i in wrong]
    nearest = [max(wrong, key=likeness)] if wrong else []
    return sorted({*tempting, *nearest})


def messages(doc: dict, tags: dict | None, case: dict) -> tuple[str, str]:
    """The (system, user) messages that explain the question. 422 without answers, a
    valid key or a wrong answer."""
    _paragraph, _stem, answers = source_parts(doc)
    correct = correct_indices(doc)
    if not answers or not correct or len(set(correct)) >= len(answers):
        raise NotProcessable("question has no answers or no valid key")
    system = _SYSTEM
    for name, (asked, _most) in LIMITS.items():
        system = system.replace("{{" + name + "}}", str(asked))
    system = (
        system.replace("{{MAX_TERMS}}", str(MAX_TERMS))
        .replace("{{MAX_IGNORE}}", str(MAX_IGNORE))
        .replace("{{SKELETON}}", schema_skeleton(ExplainerReply))
    )
    note = [f"cause: {case.get('cause') or ''}", f"once fixed: {case.get('fixed') or ''}"]
    note += [f"after {letter(w['index'])}: {w['then']}" for w in case.get("if_wrong") or []]
    beliefs = [
        f"{letter(i)}: {text}"
        for i, text in enumerate(misconceptions_of(tags, len(answers), correct))
        if text
    ]
    blocks = [key_block(doc), "NOTE THE LEARNER ALREADY SEES:\n" + "\n".join(note)]
    if beliefs:
        blocks.append("WHAT PICKING A WRONG ANSWER SUGGESTS:\n" + "\n".join(beliefs))
    blocks.append("TRAP CANDIDATES: " + ", ".join(letter(i) for i in trap_candidates(doc, tags)))
    return system, "\n\n".join(blocks)


def input_key(doc: dict, tags: dict | None, case: dict | None) -> str | None:
    """The input key of the explainer (None when it cannot have one: no current case)."""
    found = current_case(doc, case)
    if found is None:
        return None
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(doc, tags, found)))


def _source(doc: dict) -> str:
    """What a term or a number may come from: the question, its feedback and explanation."""
    prompt = doc.get("prompt") or {}
    paragraph, stem, answers = source_parts(doc)
    extra = [prompt.get("explanation") or "", *(f or "" for f in prompt.get("feedbacks") or [])]
    return "\n".join([paragraph, stem, *answers, *extra])


def _with_digits(source: str) -> str:
    """The source with its number words as digits too: "three teams" allows "3 copies"."""
    words = set(re.findall(r"[a-z]+", source.lower()))
    return source + "\n" + " ".join(d for w, d in _NUMBER_WORDS.items() if w in words)


def _table_errors(reply: ExplainerReply, correct: set[int], count: int) -> list[str]:
    """Whether the tests separate the answers, by the reply's own verdicts."""
    given = [o.answer.strip().upper() for o in reply.options]
    wanted = [letter(i) for i in range(count)]
    if given != wanted:
        return [
            f"options needs one item per answer in order ({', '.join(wanted)}), got {', '.join(given) or 'none'}"
        ]
    errors = [
        f"options {o.answer} needs one result per test ({len(reply.tests)}), got {len(o.results)}"
        for o in reply.options
        if len(o.results) != len(reply.tests)
    ]
    if errors:
        return errors
    for i, option in enumerate(reply.options):
        errors += [
            f"options {option.answer} result {n} ({r.result!r}) is no pass: the answer itself must "
            "make the test true, else it fails"
            for n, r in enumerate(option.results, start=1)
            if r.passes and _NO_PASS.search(r.result)
        ]
        failed = [n for n, r in enumerate(option.results, start=1) if not r.passes]
        if i in correct and failed:
            errors.append(
                f"the correct answer {letter(i)} fails test {', '.join(map(str, failed))}: word the "
                "tests so that every correct answer passes each of them on its own"
            )
        if i not in correct and not failed:
            errors.append(
                f"the wrong answer {letter(i)} passes every test: the tests do not separate it. "
                "Reword a test, or add one for the condition it breaks"
            )
    for n, test in enumerate(reply.tests):
        if all(o.results[n].passes for o in reply.options):
            errors.append(f"test {n + 1} ({test!r}) is passed by every answer: drop it")
    columns = [tuple(o.results[n].passes for o in reply.options) for n in range(len(reply.tests))]
    for n, column in enumerate(columns):
        if column in columns[:n]:
            errors.append(
                f"test {n + 1} gives the same verdicts as test {columns.index(column) + 1}: keep the simpler one"
            )
    return errors


def explainer_errors(doc: dict, tags: dict | None, parsed: dict) -> list[str]:
    """The gate of an explainer, as sentences the model can act on (empty when it
    passes). See the module doc for the rules."""
    reply, errors = parsed_model(ExplainerReply, parsed)
    if errors:
        return errors
    paragraph, stem, answers = source_parts(doc)
    if reply.ignore and not paragraph:
        errors.append("ignore must be [] without a SCENARIO block")
    if not 1 <= len(reply.tests) <= MAX_TESTS:
        errors.append(f"1 to {MAX_TESTS} tests, got {len(reply.tests)}")
    if len(reply.terms) > MAX_TERMS:
        errors.append(f"at most {MAX_TERMS} terms, got {len(reply.terms)}")
    if len(reply.ignore) > MAX_IGNORE:
        errors.append(f"at most {MAX_IGNORE} ignore items, got {len(reply.ignore)}")

    texts = [("fact", "fact", reply.fact)] if reply.fact.strip() else []
    texts += [(f"test {n}", "test", t) for n, t in enumerate(reply.tests, start=1)]
    texts += [
        (f"options {o.answer} result {n}", "result", r.result)
        for o in reply.options
        for n, r in enumerate(o.results, start=1)
    ]
    texts.append(("trap shared", "shared", reply.trap.shared))
    texts.append(("trap difference", "difference", reply.trap.difference))
    texts += [(f"term {t.term!r}", "meaning", t.meaning) for t in reply.terms]
    texts += [(f"ignore {n}", "ignore", t) for n, t in enumerate(reply.ignore, start=1)]
    texts.append(("rule", "rule", reply.rule))
    source = _source(doc)
    letters = set(_BARE_LETTER.findall(source))
    for where, kind, text in texts:
        words, most = len(text.split()), LIMITS[kind][1]
        if not words:
            errors.append(f"{where} is empty")
        elif kind in ("fact", "difference", "rule") and words < MIN_WORDS:
            errors.append(
                f"{where} is no full sentence" + (' (use "" for no fact)' if kind == "fact" else "")
            )
        elif words > most:
            errors.append(f"{where} has {words} words, at most {LIMITS[kind][0]}")
        if (
            _LETTERS.search(text)
            or _LETTER_A.search(text)
            or any(m not in letters for m in _BARE_LETTER.findall(text))
        ):
            errors.append(f"{where} refers to an answer by letter: say what it does instead")
        if '\\"' in text:
            errors.append(f"{where} has a backslash before a quote: write the plain quote")
    errors += [
        f"test {n} must be a yes/no question"
        for n, t in enumerate(reply.tests, start=1)
        if not t.strip().endswith("?") or _OPEN_QUESTION.match(t)
    ]

    numbers = invented_numbers(_with_digits(source), [t for _, _, t in texts])
    if numbers:
        errors.append(f"has a number the question does not give ({', '.join(numbers)})")
    known = normalize("\n".join([paragraph, stem, *answers]))
    errors += [
        f"term {t.term!r} is in neither the question nor its answers: use their wording, or leave it out"
        for t in reply.terms
        if normalize(t.term) not in known
    ]
    candidates = [letter(i) for i in trap_candidates(doc, tags)]
    if reply.trap.answer.strip().upper() not in candidates:
        errors.append(
            f"trap must be one of the TRAP CANDIDATES ({', '.join(candidates)}), got {reply.trap.answer!r}"
        )
    return errors + _table_errors(reply, set(correct_indices(doc)), len(answers))


def record_fields(doc: dict, tags: dict | None, case: dict, reply: ExplainerReply, meta: CallMeta) -> dict:
    """What `question_explainer` holds: the reply, with the answers by index."""
    return {
        "text_hash": text_hash(doc),
        "fact": reply.fact.strip(),
        "tests": [t.strip() for t in reply.tests],
        "options": [
            {"index": i, "results": [{"passes": r.passes, "result": r.result.strip()} for r in o.results]}
            for i, o in enumerate(reply.options)
        ],
        "trap": {
            "index": ord(reply.trap.answer.strip().upper()) - 65,
            "shared": reply.trap.shared.strip(),
            "difference": reply.trap.difference.strip(),
        },
        "terms": [{"term": t.term.strip(), "meaning": t.meaning.strip()} for t in reply.terms],
        "ignore": [t.strip() for t in reply.ignore],
        "rule": reply.rule.strip(),
        "input_key": input_key(doc, tags, case),
        "ica": meta.model_dump(),
    }


async def explainer_item(
    llm: InterrogationService,
    doc: dict,
    tags: dict | None,
    case: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[ExplainerReply, CallMeta]:
    """The explainer of one question, not stored."""
    reply, meta = await ask_step(
        llm,
        doc,
        messages(doc, tags, case),
        ExplainerReply,
        model_id,
        max_tokens,
        what="explainer",
        errors=lambda parsed: explainer_errors(doc, tags, parsed),
    )
    return reply, meta


async def explainer_and_store(
    llm: InterrogationService,
    store: ExplainerRepository,
    doc: dict,
    tags: dict | None,
    case: dict | None,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> QuestionExplainer:
    """Write the explainer of a question on its `question_explainer` record, replacing
    it (404 without a current case, which it builds on)."""
    found = current_case(doc, case)
    if found is None:
        raise MissingInput("question has no current case")
    reply, meta = await explainer_item(llm, doc, tags, found, model_id, max_tokens)
    fields = record_fields(doc, tags, found, reply, meta)
    return QuestionExplainer(**await store.upsert(str(doc["_id"]), fields))


async def _run_explainer(call: StepCall) -> QuestionExplainer:
    return await explainer_and_store(
        call.llm,
        call.stores.explainer,
        call.doc,
        await call.stores.objectives.get(call.question_id),
        await call.stores.case.get(call.question_id),
        call.model_id,
        call.max_tokens,
    )


STEP = Step(
    # The question in simple words (with the key), from its case and misconceptions.
    # No `needs`: neither step is part of the "full" job, and it refuses to run
    # without a current case itself.
    "explainer",
    "explainer",
    "input_key",
    result=lambda r: r.explainer,
    expected=lambda doc, r: input_key(doc, r.objectives, r.case),
    run=_run_explainer,
    optional=True,
)
