"""The explainer of a question (sees the key): what makes it understandable, in simple
words, before and after it is answered.

The game is a wiki with simple tests (`explainer.md`). Before answering, a round with
guides shows `problem` and `fact`: what is happening and how the features involved work and
why, without saying which option to pick. Until 2026-12-24 three steps wrote those texts
without seeing each other (the background, the case's cause, the fact) and repeated one
another; now one call writes all of them, from the case and the checked background facts,
and a second one grades them (`grade.py`).

The official feedback says of each answer why it is right or wrong, one at a time. What a
reader misses is the argument: what to ask of every answer, and how each does on it.
`case.py` says why the problem happens (`cause`) and what follows from each wrong answer
(`if_wrong`), but in the general wording the question links are compared by, so they are
source material here, not shown text:

- `problem`: what goes wrong and why, in this scenario's words, with one everyday comparison;
- `fact`: how the things behind the competing options work, and why they behave so;
- `tests`: the question to ask of every answer. One is enough for about half of the
  questions; the others need two (two conditions, or two faults to fix), and a question
  over several separate cases (four kinds of error, each with its own handling) one each;
- `options`: per answer and test, whether it passes and what is seen, and `why`: what the
  answer does and why that does or does not remove the cause, shown after answering;
- `trap`: the wrong answer nearest to a correct one, what both share and what separates
  them;
- `terms`: the words the answer depends on, in plain words;
- `ignore`: what the scenario paragraph says that does not matter here (none without a
  paragraph: a question written for itself has little to ignore);
- `rule`: what to take to similar questions.

Gate (`explainer_errors`): `problem` and `fact` repeat neither each other nor the question,
copy no answer, advise and judge nothing (`_JUDGES`) and make no unqualified claim about a
setting that differs between models (`version_fault`); a `why` says more than its answer;
the word limits (a sentence has at least `MIN_WORDS`: a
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
`question_explainer`, one record per question, with its `grade`. A text the grader fails is
rewritten once with its reasons; one that is still false, or still gives the answer away, is
not stored and the record stays as it was. The input key covers the question, its answers,
key, feedback, explanation, misconceptions, case and checked background.
"""

import hashlib
import logging
import random
import re

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.records import matches, misconceptions_of
from claude_exam.api.content.source import explained_text, key_block, source_parts
from claude_exam.api.content.stored import read_background
from claude_exam.api.content.version_facts import version_fault
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.core.text import content_words, normalize
from claude_exam.api.llm.ask import repair_note
from claude_exam.api.llm.errors import ReplyRejected
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.schemas.explainer import ExplainerGrade, ExplainerReply, QuestionExplainer
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.steps import grade
from claude_exam.api.pipeline.steps.briefing import restates
from claude_exam.api.questions.domain import correct_indices, letter

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "2"
MAX_TESTS = 4
MAX_TERMS = 3
MAX_IGNORE = 2
MIN_WORDS = 5
# Rewrites after a failed grade.
MAX_REWRITES = 1
# Words per text: what the prompt names, and what the gate accepts. Meaning decides the
# length (the user's rule, 2026-12-24): for the texts a learner reads this is only a ceiling
# against a runaway reply, and the prompt gives them no target.
LIMITS = {
    "problem": (150, 180),
    "fact": (200, 240),
    "why": (90, 110),
    "test": (16, 22),
    "result": (8, 12),
    "shared": (40, 50),
    "difference": (70, 85),
    "meaning": (50, 60),
    "ignore": (15, 20),
    "rule": (50, 60),
}

# A verdict that is none: the answer passes for a point it does not touch, or the result
# takes the pass back.
# Where the everyday comparison of `problem` may be set. Each question is written on its
# own, so none knows what the others compare with: asked for "an everyday comparison", 34 of
# 48 went to the kitchen. Each question is offered its own few (`settings_for`).
SETTINGS = (
    "a library",
    "a doctor's office or a pharmacy",
    "a train or bus journey",
    "a sports team and its coach",
    "a garden",
    "moving to another home",
    "a theatre play and its rehearsals",
    "an orchestra or a band",
    "a post office or a parcel delivery",
    "a building site",
    "a car repair shop",
    "a hotel reception",
    "an airport",
    "a school class",
    "a shop and its stockroom",
    "a museum visit",
    "a board game and its rules",
    "a newspaper office",
    "a lost and found desk",
    "a camping trip",
    "a family calendar",
    "a tailor or a shoemaker",
    "a farm with animals",
    "a ship and its crew",
    "a photo album",
    "keys, locks and doors",
    "road signs and traffic",
    "a phone call or a voice message",
)
SETTINGS_OFFERED = 5

_NO_PASS = re.compile(
    r"\bnot (?:needed|relevant|applicable|its topic|touched on|(?:an? |the )?(?:\w+ )?(?:issue|cause))\b"
    r"|\bsays nothing\b|\bnothing is said\b|\bmakes no\b.*\bclaim\b|\bcovers? (?:it|this)\b|\bbut\b",
    re.IGNORECASE,
)
# A test is answered by yes or no.
_OPEN_QUESTION = re.compile(r"^\s*(?:how|what|which|who|where|when|why)\b", re.IGNORECASE)
# Advice or a verdict in a text read before answering. How a feature behaves is neither.
_JUDGES = re.compile(
    r"\bshould(?:n't)?\b|\bbetter to\b|\brecommended\b"
    r"|\b(?:best|correct|right|wrong|ideal|proper) (?:answer|option|choice|fix|solution|approach|way|tool)s?\b"
    r"|\bthe (?:fix|solution|answer) (?:is|here)\b",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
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
SDK, the Claude API, MCP, prompt engineering, tool use and agent design, to a learner \
whose first language is not English. You get the question, its answers with the key and \
the official feedback, the official explanation, and notes other steps wrote. The learner \
does not see the notes: take what is useful from them and say it better.

The learner reads "problem" and "fact" BEFORE answering, like a short page of a wiki, and \
then puts the pieces together. Everything else comes AFTER the answer.

LENGTH: meaning decides it. Use as many short sentences as the reader needs to understand \
what happens and why, and stop there. Never drop a reason or an explanation to be brief, \
and never pad.

BEFORE THE ANSWER
- "problem": what is going wrong here and WHY it happens. Use the concrete things of this scenario, not general nouns. The \
question itself is on the screen: do not retell it, say what is behind it. Include one \
everyday comparison that has the same cause, so the reader can picture it. The message \
lists settings for it: take the one where the same thing goes wrong for the same reason. If \
it fits none of them, use another everyday setting, but not cooking or food: many other \
questions already do. When nothing is broken and the question asks how something works or which \
choice fits, say what makes the choice hard and why.
- "fact": what the learner needs to know to judge the options: how the features or methods the \
COMPETING options use work, and why they behave so. A list of names, files or settings \
teaches nothing: say what each one does, when, and what follows from that. Start with what they have in common or where they differ. Explain a \
technical term where you use it. Cover the rivals as well as the correct option's \
feature: explaining only one shows the reader which to pick. Say nothing "problem" \
already says.
- In both: explain, never judge. Do not say which option works, is best or is wrong, do \
not advise ("should"), and do not repeat an option's wording as a statement. It is fine \
when a careful reader can work out the answer from how things behave.
- When a setting behaves differently on different Claude models, name the models.

AFTER THE ANSWER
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
  - "why" of each option, in plain sentences: what the option \
does in this situation, and why that does or does not remove the cause. Concrete, as you \
would tell a colleague: "Repeating the old test shows how much the scores vary, not what \
the test leaves out." Say more than the option's own text, and never only a verdict.
  - When several answers are correct, each one does a part of the work. The first test \
then asks whether the answer removes ONE of the causes ("Does it remove one of the two \
faults?"), and its results name which one. Never use one test per correct answer: the \
other correct answer would fail it.
- "trap": the wrong answer that is nearest to the correct one, from TRAP CANDIDATES. \
"shared": what is true of BOTH this answer and the correct one, starting with "Both"; \
check it against the correct answer before you write it. \
"difference": the one thing that separates them, saying what each of the two does.
- "terms": 0 to {{MAX_TERMS}} technical terms the answer depends on, exactly as the \
question or its answers write them, each with a "meaning" in everyday words. \
Skip terms every developer knows and terms "problem" or "fact" already explains.
- "ignore": 0 to {{MAX_IGNORE}} facts of the SCENARIO (background) block that look \
important but change nothing for this question, at most {{ignore}} words each: name the \
fact only, with no comment. Never list a fact that is a clue, that rules out one of the \
answers, or that your other fields use. [] when there is none, and always [] without a \
SCENARIO block.
- "rule": what to remember for similar questions, in the form "When ..., ...", without \
this scenario's names.

RULES
- The official feedback and explanation are the source of truth. Add no technical claim \
they do not support.
- Short sentences, everyday words, active voice. No idioms.
- Never refer to an answer by its letter inside a text: say what it does.
- No number the question, feedback or explanation does not give.

EXAMPLE (another question: a chat resends its whole history on every turn and gets \
expensive; correct: cache the repeated start; wrong: drop old turns, lower max_tokens)
{"problem": "The model keeps nothing between turns, so the app sends the whole \
conversation again each time. It is like retelling a friend the full story before every \
new sentence: the longer you talk, the more you repeat.", "fact": "You pay for every \
token you send, and separately for every token the model writes. max_tokens limits only \
what it writes. The API can also keep the unchanged start of a request and read it again \
at a lower price; this is prompt caching. The model knows only what is in the request, so \
a turn that is not sent is unknown to it.", "tests": ["Does the repeated history cost less on \
each turn?", "Can the assistant still read the whole conversation?"], "options": \
[{"answer": "A", "results": [{"passes": true, "result": "Fewer tokens are sent"}, \
{"passes": false, "result": "The first turns are gone"}], "why": "Each request gets smaller, but the \
assistant no longer knows what the customer said first."}, {"answer": "B", "results": \
[{"passes": true, "result": "Read from the cache at a low price"}, {"passes": true, \
"result": "Nothing is removed"}], "why": "The repeated start is read from the cache at a \
lower price, and the assistant still sees every turn."}, {"answer": "C", "results": [{"passes": false, \
"result": "Only the reply gets shorter"}, {"passes": true, "result": "Nothing is \
removed"}], "why": "The replies get shorter, but the growing part is what the app sends, \
and that stays the same."}], "trap": {"answer": "A", "shared": "Both make each request cheaper.", \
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


def background_facts(doc: dict, decomposition: dict | None) -> list[str]:
    """The question's checked background facts, when they were written for its text."""
    background = read_background(decomposition) if matches(decomposition, doc) else None
    return [f.text for f in background.facts] if background else []


def settings_for(doc: dict) -> list[str]:
    """The settings offered for the question's comparison: always the same ones for one
    question (they are in its input key), different ones from question to question."""
    seed = hashlib.sha256(str(doc.get("_id")).encode()).digest()
    return random.Random(seed).sample(SETTINGS, SETTINGS_OFFERED)


def messages(
    doc: dict, tags: dict | None, case: dict, background: list[str] | None = None
) -> tuple[str, str]:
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
    blocks = [key_block(doc), "NOTE ON THE CASE (general wording, not shown):\n" + "\n".join(note)]
    if background:
        blocks.append("CHECKED BACKGROUND FACTS (not shown):\n" + "\n".join(f"- {t}" for t in background))
    if beliefs:
        blocks.append("WHAT PICKING A WRONG ANSWER SUGGESTS:\n" + "\n".join(beliefs))
    blocks.append("SETTINGS FOR THE COMPARISON: " + "; ".join(settings_for(doc)))
    blocks.append("TRAP CANDIDATES: " + ", ".join(letter(i) for i in trap_candidates(doc, tags)))
    return system, "\n\n".join(blocks)


def input_key(
    doc: dict, tags: dict | None, case: dict | None, background: list[str] | None = None
) -> str | None:
    """The input key of the explainer (None when it cannot have one: no current case)."""
    found = current_case(doc, case)
    if found is None:
        return None
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(doc, tags, found, background)))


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


def _repeats(text: str, earlier: list[str]) -> str:
    """The first sentence of `text` that says nothing one of `earlier` does not, or ""."""
    return next((s for s in _SENTENCES.split(text.strip()) if s and restates(s, earlier)), "")


def reading_errors(doc: dict, reply: ExplainerReply) -> list[str]:
    """What is wrong with the texts as reading matter: repeats, copied answers, advice."""
    paragraph, stem, answers = source_parts(doc)
    asked = [t for t in (paragraph, stem) if t]
    errors = []
    if restates(reply.problem, asked):
        errors.append("problem only retells the question: say why it happens")
    if found := _repeats(reply.fact, [reply.problem]):
        errors.append(f"fact repeats problem ({found!r}): say something new or leave it out")
    if found := _repeats(reply.fact, asked):
        errors.append(f"fact repeats the question ({found!r}): say how it works instead")
    for where, text in (("problem", reply.problem), ("fact", reply.fact)):
        if found := _repeats(text, answers):
            errors.append(
                f"{where} copies an answer ({found!r}): explain how the things it uses behave, in other words"
            )
        if judged := _JUDGES.search(text):
            errors.append(f"{where} advises or judges ({judged.group(0)!r}): only explain how things work")
        if any(version_fault(s) for s in _SENTENCES.split(text)):
            errors.append(
                f"{where} says how a setting that differs between Claude models behaves: name the models"
            )
    errors += [
        f"options {o.answer} why only repeats the answer: say what it leads to here"
        for o, answer in zip(reply.options, answers)
        if restates(o.why, [answer])
    ]
    return errors


def explainer_errors(doc: dict, tags: dict | None, parsed: dict) -> list[str]:
    """The gate of an explainer, as sentences the model can act on (empty when it
    passes). See the module doc for the rules."""
    reply, errors = parsed_model(ExplainerReply, parsed)
    if reply is None:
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

    texts = [("problem", "problem", reply.problem), ("fact", "fact", reply.fact)]
    texts += [(f"test {n}", "test", t) for n, t in enumerate(reply.tests, start=1)]
    texts += [
        (f"options {o.answer} result {n}", "result", r.result)
        for o in reply.options
        for n, r in enumerate(o.results, start=1)
    ]
    texts += [(f"options {o.answer} why", "why", o.why) for o in reply.options]
    texts.append(("trap shared", "shared", reply.trap.shared))
    texts.append(("trap difference", "difference", reply.trap.difference))
    texts += [(f"term {t.term!r}", "meaning", t.meaning) for t in reply.terms]
    texts += [(f"ignore {n}", "ignore", t) for n, t in enumerate(reply.ignore, start=1)]
    texts.append(("rule", "rule", reply.rule))
    source = explained_text(doc)
    letters = set(_BARE_LETTER.findall(source))
    for where, kind, text in texts:
        words, most = len(text.split()), LIMITS[kind][1]
        if not words:
            errors.append(f"{where} is empty")
        elif kind in ("problem", "fact", "why", "difference", "rule") and words < MIN_WORDS:
            errors.append(f"{where} is no full sentence")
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
    errors += reading_errors(doc, reply)
    return errors + _table_errors(reply, set(correct_indices(doc)), len(answers))


def record_fields(
    doc: dict,
    tags: dict | None,
    case: dict,
    background: list[str],
    reply: ExplainerReply,
    meta: CallMeta,
    graded: ExplainerGrade,
) -> dict:
    """What `question_explainer` holds: the reply, with the answers by index, and its grade."""
    return {
        "text_hash": text_hash(doc),
        "problem": reply.problem.strip(),
        "fact": reply.fact.strip(),
        "tests": [t.strip() for t in reply.tests],
        "options": [
            {
                "index": i,
                "results": [{"passes": r.passes, "result": r.result.strip()} for r in o.results],
                "why": o.why.strip(),
            }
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
        "input_key": input_key(doc, tags, case, background),
        "ica": meta.model_dump(),
        "grade": graded.model_dump(),
    }


async def explainer_item(
    llm: InterrogationService,
    doc: dict,
    tags: dict | None,
    case: dict,
    background: list[str],
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[ExplainerReply, CallMeta, ExplainerGrade]:
    """The explainer of one question with its grade, not stored. A text that fails its grade
    is written again with the reasons (`MAX_REWRITES`), and the best of them is returned.
    `ReplyRejected` (not retried) when each of them is false or gives the answer away."""
    system, user = messages(doc, tags, case, background)
    note = ""
    tokens = 0
    usable: list[tuple[ExplainerReply, CallMeta, ExplainerGrade]] = []
    for attempt in range(1 + MAX_REWRITES):
        reply, meta = await ask_step(
            llm,
            doc,
            (system, user + note),
            ExplainerReply,
            model_id,
            max_tokens,
            what="explainer",
            errors=lambda parsed: explainer_errors(doc, tags, parsed),
        )
        tokens += meta.total_tokens
        graded = await grade.grade_item(
            llm, doc, reply.problem, reply.fact, [o.why for o in reply.options], model_id, max_tokens
        )
        found = grade.faults(graded)
        if not grade.faults(graded, grade.BLOCKING):
            usable.append((reply, meta, graded))
        if graded.passed:
            break
        logger.info(
            "explainer of %s failed its grade on text %d of %d: %s",
            doc.get("_id"),
            attempt + 1,
            1 + MAX_REWRITES,
            "; ".join(found),
        )
        note = repair_note(reply.model_dump(), found)
    if not usable:
        rejected = ReplyRejected(f"explainer failed its grade: {'; '.join(found)}")
        rejected.reply = reply.model_dump_json(indent=1)
        # It was already written again with the reasons; another try costs as much again.
        rejected.retryable = False
        raise rejected
    # The fewest faults; of two as good, the later one, written with the reasons.
    reply, meta, graded = min(reversed(usable), key=lambda u: len(grade.faults(u[2])))
    meta.total_tokens = tokens
    return reply, meta, graded


async def _run_explainer(call: StepCall) -> QuestionExplainer:
    """Write and grade the explainer of a question on its `question_explainer` record,
    replacing it (404 without a current case, which it builds on)."""
    records = await call.stores.records.load(call.question_id)
    case = current_case(call.doc, records.case)
    if case is None:
        raise MissingInput("question has no current case")
    tags, background = records.objectives, background_facts(call.doc, records.decomposition)
    reply, meta, graded = await explainer_item(
        call.llm, call.doc, tags, case, background, call.model_id, call.max_tokens
    )
    fields = record_fields(call.doc, tags, case, background, reply, meta, graded)
    return QuestionExplainer(**await call.stores.explainer.upsert(call.question_id, fields))


STEP = Step(
    # The question in simple words (with the key), from its case, misconceptions and
    # background. No `needs`: neither step is part of the "full" job, and it refuses to run
    # without a current case itself.
    "explainer",
    "explainer",
    "input_key",
    result=lambda r: r.explainer,
    expected=lambda doc, r: input_key(doc, r.objectives, r.case, background_facts(doc, r.decomposition)),
    run=_run_explainer,
    optional=True,
)
