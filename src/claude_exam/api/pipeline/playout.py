"""The play-out of a question's strategies (one model call): what the player lives
through when they try an answer.

The game treats the answers as strategies to try: each plays out as a few `beats` (what
the team does, what changes, what shows up), ends in a `finding` (what the attempt
taught about the problem) and a `next_move` (what to look for next). It continues the
resolution (`resolve.py`): same verdicts, impacts and consequences. It sees the key, so it
is part of the answer key: compose puts it into `key.outcomes` and nothing of it is sent
before the first answer.

The player may try one strategy after another, so a WRONG one must not hand over the
right one: `spoiler_errors` rejects a wrong play-out that repeats the correct answer or
its mechanism, or names an entity only the correct answer names. On a multi-select
question (several correct answers, found one by one) a correct strategy may not hand over
the other correct ones either. The gate catches names, not paraphrases;
`playout_warnings` is the soft check behind it.

Stored on the question's `question_decomposition` record; writing a decomposition, a flow
or a resolution clears it.
"""

import json
import logging
import re
from collections.abc import Iterable

from pydantic import ValidationError

from claude_exam.api.game.domain import answers_of, correct_indices, has_valid_key
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.decompose import NO_HIGHLIGHTS, has_resolution, invented_numbers, read_decomposition
from claude_exam.api.pipeline.errors import MissingInput, NotProcessable
from claude_exam.api.pipeline.flow import (
    compact,
    key_block,
    multi_note,
    parsed_model,
    story_block,
)
from claude_exam.api.pipeline.leaks import (
    MIN_ANSWER_CHARS,
    answer_only_entities,
    names_entity,
    names_in,
    points_at_correct,
)
from claude_exam.api.pipeline.question_view import key_free
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.story import person_rule
from claude_exam.api.scenario_catalog import BY_KEY
from claude_exam.api.schemas.decomposition import (
    DecompositionRecord,
    OptionPlayout,
    Playout,
    QuestionDecomposition,
    Resolution,
)
from claude_exam.api.text import normalize

logger = logging.getLogger(__name__)

# Bump when the gate or the parsing changes what is stored from the same reply (the
# prompt is in the input key, `step_key.py`).
CODE_VERSION = "1"
MAX_ATTEMPTS = 3
MIN_BEATS = 2
MAX_BEATS = 4
# The prompt asks for less than the gate allows: a model counts words loosely.
PROMPT_BEAT_WORDS = 15
MAX_BEAT_WORDS = 24
PROMPT_LINE_WORDS = 20
MAX_LINE_WORDS = 35
# "Option B", "answer C": the player sees strategies, not letters.
_LETTERS = re.compile(r"\b(?i:option|answer|choice|strategy)s? +[A-J]\b")

_SYSTEM = """\
You play out the strategies of one multiple-choice question of an exam about Claude \
Code, the Claude Agent SDK, the Claude API, MCP, prompt engineering, tool use and agent \
design. In the game each answer is an operational strategy the player can try. The \
player picks one, watches what happens, learns something, and may try another.

You get the question, its answers with the correct one marked, the feedback and the \
official explanation (the source of truth: do not invent technical facts), what each \
answer proposes, the resolution (verdict, impact, consequence and gaps per answer) and \
the game's story.

WRITE, for every answer (same order, A is index 0):
1. beats: {{MIN_BEATS}} to {{MAX_BEATS}} steps, in order, of the team trying this \
strategy. Each is one line of at most {{BEAT_WORDS}} words, present tense, with a kind:
   - "action": what the team does (the first beat is always an action);
   - "effect": what changes in the system or the work;
   - "signal": what shows up that the player can observe (a log, a review, a report, a \
metric, a complaint). Every strategy has at least one signal.
   The beats lead to the resolution's consequence for that answer and match its impact: \
"success" works, "partial" helps but the problem stays, "failure" does not help or \
makes it worse. Show what happens; do not lecture.
2. finding: one line of at most {{LINE_WORDS}} words: what this attempt teaches about \
the PROBLEM. For a wrong answer, only what this attempt showed: what it changed, what \
it left as it was, what turned out not to be the cause.
3. next_move: one line of at most {{LINE_WORDS}} words.
   - For a wrong answer: where to look or what to check next in the situation as it \
is. Do not describe the solution or the properties it must have: "Identify a value \
the system returns with each result" gives it away; "Check what the results file \
says about the order of its lines" leaves it to the player.
   - For the correct answer: what the team can do next now that this works.

NO SPOILERS. Each wrong strategy is read by a player who has not found the right one. \
In its beats, finding and next_move never name or paraphrase what the correct answer \
proposes, nor a part or tool that only the correct answer mentions. Talk about this \
strategy and the problem only.

STYLE
- Plain words, concrete, no exam talk: no "correct", no "wrong", no answer letters.
- No numbers, thresholds or facts the question and its explanation do not give.
{{PERSON}}

{{OUTPUT}}\
"""


# Appended to the system message of a multi-select question only.
MULTI_PLAYOUT_NOTE = """

MULTI-SELECT: this question has {{COUNT}} correct answers ({{LETTERS}}); the fix is \
their combination, and the player looks for them one by one. Each correct strategy is \
one piece of the fix: its beats show it working, but the problem is not fully solved \
by it alone. Its finding says what it settled; its next_move says what is still \
missing, as a place to look, never naming or paraphrasing the other correct \
answer(s), nor a part or tool only they mention (the player is still looking for \
them). The NO SPOILERS rule covers every correct answer: no strategy names or \
paraphrases a correct answer other than itself.\
"""


def playout_messages(
    doc: dict, decomposition: QuestionDecomposition, resolution: Resolution, place: dict | None
) -> tuple[str, str]:
    """The (system, user) messages that play out `doc` after `resolution`; 422 unless it
    has exactly one correct answer, or several on a multi-select question (which a job
    does not retry). A multi-select question gets `MULTI_PLAYOUT_NOTE` appended; a
    single-answer question's messages are as they were before, so are their keys."""
    correct = correct_indices(doc)
    # As in `resolve.resolve_messages`: a single-answer question is played out whatever its
    # number of answers, as before multi-select.
    if len(correct) != 1 and not has_valid_key(doc):
        raise NotProcessable(
            "the play-out needs exactly one correct answer, or several on a multi-select question"
        )
    scenario = BY_KEY.get((place or {}).get("scenario") or "")
    output = (
        "OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every "
        "field present, no markdown fences, no prose:\n" + schema_skeleton(Playout)
    )
    system = (
        _SYSTEM.replace("{{MIN_BEATS}}", str(MIN_BEATS))
        .replace("{{MAX_BEATS}}", str(MAX_BEATS))
        .replace("{{BEAT_WORDS}}", str(PROMPT_BEAT_WORDS))
        .replace("{{LINE_WORDS}}", str(PROMPT_LINE_WORDS))
        .replace("{{PERSON}}", person_rule(bool(scenario and scenario.cast)))
        .replace("{{OUTPUT}}", output)
    )
    if len(correct) > 1:
        system += multi_note(MULTI_PLAYOUT_NOTE, correct)
    proposals = "\n".join(
        f"  {chr(65 + o.index)}: {o.mechanism}"
        for o in sorted(decomposition.answer_options, key=lambda o: o.index)
    )
    user = (
        f"{key_block(doc)}\n\n"
        f"WHAT EACH ANSWER PROPOSES:\n{proposals}\n\n"
        f"RESOLUTION:\n{compact(resolution, exclude={'flow'})}\n\n"
        f"{story_block(place)}"
    )
    return system, user


def playout_input_key(
    doc: dict, decomposition: QuestionDecomposition, resolution: Resolution, place: dict | None
) -> str | None:
    """The input key of the play-out that continues `resolution` (`step_key.py`)."""
    return key_or_none(
        lambda: step_key(CODE_VERSION, *playout_messages(doc, decomposition, resolution, place))
    )


def _texts(option: OptionPlayout) -> list[tuple[str, str]]:
    """Every line of one strategy, as (where, text)."""
    return [
        *((f"beat {i + 1}", beat.text) for i, beat in enumerate(option.beats)),
        ("finding", option.finding),
        ("next_move", option.next_move),
    ]


def spoiler_errors(
    doc: dict,
    decomposition: QuestionDecomposition,
    option: OptionPlayout,
    correct: int | Iterable[int],
) -> list[str]:
    """Why the lines of a strategy hand over a correct answer other than its own ([] when
    they do not): a wrong strategy may not hand over any correct one, and on a
    multi-select question a correct strategy may not hand over the other correct ones.
    What the scenario, the stem or the strategy's own answer names may be said.
    `correct` is the correct index or a collection of them."""
    correct = [correct] if isinstance(correct, int) else sorted(correct)
    q = key_free(doc)
    answers = [normalize(a) for a in q.answers]
    if not 0 <= option.index < len(answers):
        return []
    hidden = [i for i in correct if i != option.index and 0 <= i < len(answers)]
    if not hidden:
        return []
    scenario = normalize(f"{q.paragraph}\n{q.stem}")
    own = answers[option.index]
    entities = [
        e
        for e in answer_only_entities(decomposition, q)
        if any(names_in(e, answers[i]) for i in hidden) and not names_in(e, own)
    ]
    mechanisms = {o.index: normalize(o.mechanism) for o in decomposition.answer_options}
    phrases = [
        p
        for i in hidden
        for p in (answers[i], mechanisms.get(i, ""))
        if len(p) >= MIN_ANSWER_CHARS and p not in scenario and p not in own
    ]
    letter = chr(65 + option.index)
    one_of = option.index in correct
    whose = "another correct answer" if one_of else "the correct answer"
    errors = []
    for where, text in _texts(option):
        named = names_entity(text, entities)
        if named:
            reason = f"names {named!r}, which only {whose} mentions"
        elif any(p in normalize(text) for p in phrases):
            reason = f"repeats what {whose} proposes"
        else:
            continue
        errors.append(
            f"option {letter} {where} {reason}: "
            + (
                "the player is still looking for the other correct answer; say what is "
                "still missing without naming it"
                if one_of
                else "a wrong strategy must not hand over the right one; talk about this "
                "strategy and the problem"
            )
        )
    return errors


def decode_options(parsed: dict) -> dict:
    """A reply whose "options" came as a JSON-encoded string, with the list decoded: a
    model asked to repair its reply tends to send it that way (seen with ICA), and the
    content is fine. Anything else is returned as it is (the gate names the fault)."""
    options = parsed.get("options")
    if not isinstance(options, str):
        return parsed
    try:
        decoded = json.loads(options)
    except ValueError:
        return parsed
    return {**parsed, "options": decoded} if isinstance(decoded, list) else parsed


def playout_errors(
    doc: dict, decomposition: QuestionDecomposition, parsed: dict, place: dict | None
) -> list[str]:
    """The gate of a play-out, as sentences the model can act on (empty when it passes)."""
    playout, errors = parsed_model(Playout, parsed)
    if errors:
        return errors
    count = len(answers_of(doc))
    if sorted(o.index for o in playout.options) != list(range(count)):
        return [f"options must have one item per answer, with index 0 to {count - 1}"]
    correct = correct_indices(doc)
    for option in playout.options:
        letter = chr(65 + option.index)
        if not MIN_BEATS <= len(option.beats) <= MAX_BEATS:
            errors.append(
                f"option {letter}: {MIN_BEATS} to {MAX_BEATS} beats, got {len(option.beats)}"
            )
        if option.beats and option.beats[0].kind != "action":
            errors.append(f'option {letter}: the first beat must be an "action"')
        if not any(beat.kind == "signal" for beat in option.beats):
            errors.append(f'option {letter}: at least one beat must be a "signal"')
        for where, text in _texts(option):
            limit = MAX_BEAT_WORDS if where.startswith("beat") else MAX_LINE_WORDS
            words = len(text.split())
            if not words:
                errors.append(f"option {letter} {where} is empty")
            elif words > limit:
                errors.append(f"option {letter} {where} has {words} words, at most {limit}")
            if _LETTERS.search(text):
                errors.append(f"option {letter} {where} refers to an answer letter: remove it")
        errors += spoiler_errors(doc, decomposition, option, correct)
    numbers = invented_numbers(
        f"{key_block(doc)}\n{story_block(place)}",
        [text for option in playout.options for _, text in _texts(option)],
    )
    if numbers:
        errors.append(f"these numbers are not in the question; remove them: {', '.join(numbers)}")
    return errors


def playout_warnings(doc: dict, playout: Playout) -> list[str]:
    """A soft check (never rejects): the strategies whose lines share clearly more words
    with a correct answer other than their own than with the others
    (`leaks.points_at_correct`)."""
    correct = correct_indices(doc)
    found = (
        points_at_correct(
            [text for _, text in _texts(option)],
            doc,
            [i for i in correct if i != option.index],
            what=f"the play-out of {chr(65 + option.index)}",
        )
        for option in playout.options
        if option.index not in correct or len(correct) > 1
    )
    return [warning for warning in found if warning]


async def playout_item(
    llm: InterrogationService,
    doc: dict,
    decomposition: QuestionDecomposition,
    resolution: Resolution,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    place: dict | None,
) -> tuple[Playout, CallMeta]:
    """The play-out of one question's strategies; needs exactly one correct answer, or
    several on a multi-select question."""
    system, user = playout_messages(doc, decomposition, resolution, place)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="playout",
        validate=lambda parsed: playout_errors(doc, decomposition, parsed, place),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=Playout,
        label=doc.get("_id"),
        transform=decode_options,
    )
    playout = Playout.model_validate(parsed)
    playout.options.sort(key=lambda o: o.index)
    for warning in playout_warnings(doc, playout):
        logger.info("play-out of %s: %s", doc.get("_id"), warning)
    return playout, meta


def read_resolution(record: dict | None) -> Resolution | None:
    """The record's resolution, None without a well-formed one."""
    if not has_resolution(record):
        return None
    try:
        return Resolution.model_validate(record["resolution"])
    except ValidationError:
        return None


async def playout_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    *,
    place: dict | None,
) -> DecompositionRecord:
    """Write the play-out of a question that has a current resolution (404 otherwise).
    `place` is where the story puts the question (`game.domain.story_of`)."""
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    resolution = read_resolution(record)
    if resolution is None:
        raise MissingInput("question has no current resolution")
    playout, meta = await playout_item(
        llm, doc, decomposition, resolution, model_id, max_tokens, place=place
    )
    stored = await store.set_if_unchanged(
        record,
        {
            "playout": playout.model_dump(),
            "playout_ica": meta.model_dump(),
            "playout_input_key": playout_input_key(doc, decomposition, resolution, place),
            **NO_HIGHLIGHTS,
        },
        conflict="decomposition changed while the play-out was written; retry",
    )
    return DecompositionRecord(**stored)
