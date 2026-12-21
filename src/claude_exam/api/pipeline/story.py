"""The story around a question: where it sits in its chapter and what the game says
before and after it (a model call of its own, or the hand-written seed).

The chapter comes from the question's text (`scenario_catalog.scenario_of`); for a
question without a scenario paragraph the model picks one of the chapters that claim a
paragraph. A kind with chapters placed by domain (`kinds.py`: a developer question) is
given its chapter by the caller (`scenario_catalog.domain_chapter`, from the question's
hub and the capability map), or none, only a stage, when no such chapter holds it. This step
adds the `stage` of the chapter and the `win` / `fail` line shown after the answer; it
reads the key, which those lines need. The `beat` shown before the question is written
by its own key-free step (`beat.py`) onto the same record, and writing the story clears
it. The question and its answers are never changed. Records live in `question_story`,
one per question.

A record has an `origin`. "seed" records come from `data/story_seed.json`
(`scripts/load_story_seed.py`, which fills only questions without a record unless
`--force`; `scripts/sync_story_seed.py` keeps the file in line with the live records)
and a backfill leaves them alone; "ica" records are
written here and are redone when the prompt or their chapter's key, marker or the stage
list changes.
"""

import logging
from typing import Literal

from pydantic import BaseModel

from claude_exam.api.game.domain import answers_of, correct_indices
from claude_exam.api.kinds import has_chapters, has_domain_chapters
from claude_exam.api.llm.ask import ask_validated, parse_keeping_reply
from claude_exam.api.llm.errors import ReplyRejected
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.leaks import MIN_ANSWER_CHARS
from claude_exam.api.pipeline.records import StoryRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.scenario_catalog import (
    COMPANY,
    BY_KEY,
    COMPANY_INTRO,
    PARAGRAPH_SCENARIOS,
    STAGES,
    ScenarioDef,
    known_scenario,
    known_stage,
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
    unknown_paragraph,
)
from claude_exam.api.schemas.records import QuestionStory
from claude_exam.api.text import squash

logger = logging.getLogger(__name__)

# Bump when `parse_story` / `record_fields` change what is stored from the same reply
# (the prompt itself is in the input key, `step_key.py`).
CODE_VERSION = "2"
# The prompt asks for less than the parser allows: a model counts words loosely.
PROMPT_LINE_WORDS = 16
MAX_LINE_WORDS = 20
# Hand-written seed lines may run a little longer.
SEED_LINE_WORDS = 30
MAX_LINE_CHARS = 220
# An answer this long found inside a line means the line gives the answer away.
MIN_LEAK_CHARS = MIN_ANSWER_CHARS
# Seed records are ordered by hand from 1. Records written by the model come after them,
# easier questions first: `ICA_ORDER` plus the question's difficulty (0 when untagged).
ICA_ORDER = 1000

_SYSTEM_MESSAGE = """\
You place one multiple-choice exam question into the story of a quiz game and write \
the two short story lines shown after it is answered. The exam is about Claude Code, the Claude Agent SDK, \
the Claude API, MCP, prompt engineering, tool use and agent design.

THE STORY
{{COMPANY_INTRO}}

{{CHAPTER}}

STAGES OF A CHAPTER - "key: when a question belongs to it"
{{STAGES}}

WHAT TO WRITE
{{PICK}}"stage": the one stage key that fits what happens in the question. Decide from \
the situation the question describes, not from its topic.
- "win": shown AFTER a correct answer: what is better in the project now, as an \
observable result. Do not restate the answer.
- "fail": shown AFTER a wrong answer: what keeps going wrong, as an observable \
result. Do not name or hint at the correct answer.

STYLE
- Each line is at most {{LINE_WORDS}} words, plain English, present tense, about \
{{COMPANY}}'s people and systems.
{{PERSON_RULE}}
- No exclamation marks, no praise or blame for the player, no "you".
- Do not repeat the question's sentences. A line is a consequence or a symptom, not a \
summary.

EXAMPLES OF THE STYLE - from other questions; never reuse their content.
- situation (for context, not to write): "In 9% of runs the report is written before \
synthesis has finished, and citations are missing."
  win: "The report writer cannot start until synthesis has delivered."
  fail: "The ordering still slips now and then, and reports go out incomplete."
- situation: "On pull requests with 40 files the reviewer contradicts itself and misses \
changes that span files."
  win: "Each file gets full attention, and what spans files is caught as well."
  fail: "The reviewer still flags a pattern in one file and approves it in the next."
- situation: "The support team wants every pull request on the refund tools reviewed by Claude in CI, \
with a script deciding pass or fail."
  win: "The pipeline reads the review and fails the build on critical findings, with \
nobody involved."
  fail: "The job waits for input nobody will give, or produces text the script cannot \
read."

OUTPUT FORMAT - respond with ONLY a single valid JSON object and nothing else - no \
markdown fences, no prose, no comments. Exactly this schema:

{
{{SCENARIO_FIELD}}  "stage": {{STAGE_KEYS}},
  "win": "<one line>",
  "fail": "<one line>"
}\
"""


def people(scenario: ScenarioDef) -> str:
    return ", ".join(f"{name} ({role})" for name, role in scenario.cast) or "(none named)"


def people_line(scenario: ScenarioDef) -> str:
    """The chapter's `People:` line for a prompt, after a newline; "" without a cast."""
    return f"\nPeople: {people(scenario)}" if scenario.cast else ""


def person_rule(has_cast: bool) -> str:
    """The STYLE rule on people: the chapter's cast by first name when there is one,
    else no person at all (the casts are empty until the characters are designed)."""
    if has_cast:
        return (
            "- Use a person only where it adds something, and then only one of the people "
            "listed for the chapter, by first name. Most lines need no person at all."
        )
    return (
        "- Name no person. Say who acts by team or role (the support team, a reviewer), "
        "or not at all."
    )


def needs_chapter_pick(doc: dict) -> bool:
    """True for a question without a scenario paragraph: the model then picks the
    chapter. A paragraph no chapter claims is not that case (it needs a new chapter),
    nor is a kind without chapters (`kinds.py`: placed by stage alone)."""
    return has_chapters(doc) and not split_scenario((doc.get("prompt") or {}).get("question"))[0]


# For a kind without chapters (a developer question): the company is the whole setting.
_NO_CHAPTER = (
    "THIS QUESTION'S PLACE - no chapter: it comes up somewhere in "
    f"{COMPANY}'s work with Claude. Take the team and the system from the question itself."
)


def domain_place(doc: dict, chapter: str) -> ScenarioDef | None:
    """The chapter placed by domain that a question of such a kind (`kinds.py`) is
    given (`scenario_catalog.domain_chapter`, computed by the caller from the vault's
    hubs and map), None when it has none or its kind takes no such chapter."""
    scenario = BY_KEY.get(chapter or "")
    return scenario if scenario and scenario.domains and has_domain_chapters(doc) else None


def _build_system_message(doc: dict, chapter: str = "") -> str:
    scenario = scenario_of(doc) or domain_place(doc, chapter)
    if not has_chapters(doc) and scenario is None:
        chapter, has_cast, pick, field = _NO_CHAPTER, False, "- ", ""
    elif scenario is not None:
        chapter = (
            f'THIS QUESTION\'S CHAPTER - "{scenario.title}"\n{scenario.intro}'
            f"{people_line(scenario)}"
        )
        has_cast = bool(scenario.cast)
        pick, field = "- ", ""
    else:
        has_cast = any(s.cast for s in PARAGRAPH_SCENARIOS)
        header = "key: what the team builds. People" if has_cast else "key: what the team builds"
        chapter = f'CHAPTERS - "{header}"\n' + "\n".join(
            f"- {s.key}: {s.intro}" + (f" People: {people(s)}" if s.cast else "")
            for s in PARAGRAPH_SCENARIOS
        )
        pick = (
            '- "scenario": the key of the one chapter whose system the question is '
            "about. When the question names no system, take the chapter where its "
            "situation would most naturally come up.\n- "
        )
        field = "  \"scenario\": " + " | ".join(f'"{s.key}"' for s in PARAGRAPH_SCENARIOS) + ",\n"
    return (
        _SYSTEM_MESSAGE.replace("{{COMPANY_INTRO}}", COMPANY_INTRO)
        .replace("{{COMPANY}}", COMPANY)
        .replace("{{CHAPTER}}", chapter)
        .replace("{{PICK}}", pick)
        .replace("{{SCENARIO_FIELD}}", field)
        .replace("{{LINE_WORDS}}", str(PROMPT_LINE_WORDS))
        .replace("{{PERSON_RULE}}", person_rule(has_cast))
        .replace("{{STAGES}}", "\n".join(f"- {s.key}: {s.description}" for s in STAGES))
        .replace("{{STAGE_KEYS}}", " | ".join(f'"{s.key}"' for s in STAGES))
    )


def _build_user_message(doc: dict, correct: list[int]) -> str:
    lines = "\n".join(f"  {chr(65 + i)}. {a}" for i, a in enumerate(answers_of(doc)))
    question = stem_of(doc) or (doc.get("prompt") or {}).get("question") or ""
    return (
        f"QUESTION:\n{question}\n\n"
        f"ANSWERS:\n{lines}\n\n"
        f"CORRECT ANSWER: {', '.join(chr(65 + i) for i in correct)}"
    )


def parse_story(
    parsed: dict,
    answers: list,
    *,
    correct: list[int] = (),
    max_words: int = MAX_LINE_WORDS,
    pick_chapter: bool = False,
    with_beat: bool = False,
) -> dict:
    """
    Validate a story reply (or a seed item) and return the fields to store: `stage`,
    `win`, `fail`, with `pick_chapter` the `scenario` the model chose and with
    `with_beat` (the hand-written seed) the `beat`. Anything wrong rejects it (502, so a
    job retries it): an unknown stage or chapter, an empty or over-long line, a `win` /
    `fail` line that repeats a correct answer (`correct`: their indices), or a seed beat
    that repeats any answer.
    """

    def bad(msg: str) -> ReplyRejected:
        return ReplyRejected(f"Story output rejected: {msg}")

    stage = known_stage(parsed.get("stage"))
    if stage is None:
        raise bad(f"'stage' must be a stage key, got {parsed.get('stage')!r}")

    fields: dict = {"stage": stage}
    if pick_chapter:
        scenario = known_scenario(parsed.get("scenario"))
        if scenario is None or not BY_KEY[scenario].marker:
            raise bad(f"'scenario' must be a chapter key, got {parsed.get('scenario')!r}")
        fields["scenario"] = scenario
    names = ("beat", "win", "fail") if with_beat else ("win", "fail")
    for name in names:
        text = parsed.get(name)
        text = squash(text) if isinstance(text, str) else ""
        if not text:
            raise bad(f"'{name}' must be a sentence")
        if len(text.split()) > max_words or len(text) > MAX_LINE_CHARS:
            raise bad(f"'{name}' is longer than {max_words} words")
        fields[name] = text

    squashed = [squash(a).lower() if isinstance(a, str) else "" for a in answers]
    for name in names:
        line = squash(fields[name]).lower()
        for i, answer in enumerate(squashed):
            # The beat is read before answering, so no answer may be in it; the lines
            # after it only must not spell out the correct one.
            if name != "beat" and i not in correct:
                continue
            if len(answer) >= MIN_LEAK_CHARS and answer in line:
                raise bad(f"'{name}' repeats answer {chr(65 + i)}")
    return fields


def record_fields(doc: dict, fields: dict, origin: str, order: int, chapter: str = "") -> dict:
    """What a `question_story` record holds besides its dates and call metadata. The
    chapter is the one the question's text names, else the one in `fields`; for a kind
    with chapters placed by domain, `chapter` (`domain_place`), else one of those
    chapters picked for a question in no hub (`frame.chapter_pick`)."""
    fields = dict(fields)
    picked = fields.pop("scenario", None)
    scenario = scenario_of(doc)
    key = scenario.key if scenario else picked
    if not has_chapters(doc):
        placed = domain_place(doc, chapter)
        # In no hub: the frame step picked one of the chapters placed by domain.
        chosen = None if placed else domain_place(doc, picked or "")
        if placed:
            key, scenario_origin = placed.key, "map"
        elif chosen:
            key, scenario_origin = chosen.key, "model"
        else:
            key, scenario_origin = "", "none"
    else:
        scenario_origin = "text" if scenario else "model"
    return {
        **fields,
        "text_hash": text_hash(doc),
        "scenario": key,
        # "text": read from the scenario paragraph; "model": picked for a question
        # without one (or a developer question in no hub); "map": placed by the question's hub and its capability-map
        # domain; "none": a kind without chapters, placed by stage alone.
        "scenario_origin": scenario_origin,
        "order": order,
        "origin": origin,
    }


def messages(doc: dict, chapter: str = "") -> tuple[str, str]:
    """The (system, user) messages that write the story of `doc` (`chapter`: its chapter
    placed by domain, "" for none); 422 when it cannot have one."""
    correct = correct_indices(doc)
    # Not retried by a job (unlike 502): asking again cannot help.
    if not answers_of(doc) or not correct:
        raise NotProcessable("question has no answers or no answer key")
    if unknown_paragraph(doc):
        raise NotProcessable("the question's scenario is not in scenario_catalog.py")
    return _build_system_message(doc, chapter), _build_user_message(doc, correct)


class StoryReply(BaseModel):
    """The reply shape of the story step, sent as the reply schema only: the prompt text
    describes the same object, `parse_story` is the gate, and neither is in the input key."""

    stage: Literal[tuple(s.key for s in STAGES)]
    win: str
    fail: str


class StoryPickReply(StoryReply):
    """The same, for a question with no scenario paragraph: the model picks the chapter."""

    scenario: Literal[tuple(s.key for s in PARAGRAPH_SCENARIOS)]


def input_key(doc: dict, chapter: str = "") -> str | None:
    """The input key of a model-written story of `doc` (`step_key.py`); None when it
    cannot have one. Seed records have none: they are current as they are."""
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(doc, chapter)))


async def write_story(
    llm: InterrogationService,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    chapter: str = "",
) -> tuple[dict, CallMeta]:
    """Ask the model for the story fields of one `examination` question."""
    system, user = messages(doc, chapter)

    def parse(parsed: dict) -> dict:
        return parse_story(
            parsed,
            answers_of(doc),
            correct=correct_indices(doc),
            pick_chapter=needs_chapter_pick(doc),
        )

    def story_errors(parsed: dict) -> list[str]:
        # A refused reply goes back to the model with the reason (an over-long line
        # came back the same on every fresh try); only the first attempt's messages
        # are in the input key.
        try:
            parse(parsed)
        except ReplyRejected as exc:
            return [str(exc.detail)]
        return []

    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="the story",
        validate=story_errors,
        max_tokens=max_tokens,
        schema=StoryPickReply if needs_chapter_pick(doc) else StoryReply,
        label=doc.get("_id"),
    )
    fields = parse_keeping_reply(parsed, lambda: parse(parsed), "the story")
    return fields, meta


async def story_and_store(
    llm: InterrogationService,
    story: StoryRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    difficulty: int = 0,
    chapter: str = "",
) -> QuestionStory:
    """Write the story of one `examination` question and store it, replacing an earlier
    record of the same question (a seed record too: load the seed again to restore it).
    `difficulty` (1-3, 0 when unknown) places it among the model-written records of its
    stage. `chapter` is its chapter placed by domain ("" for none). Errors propagate and
    leave the earlier record as it was."""
    fields, meta = await write_story(llm, doc, model_id, max_tokens, chapter)
    stored = await story.upsert(
        str(doc["_id"]),
        {
            **record_fields(doc, fields, "ica", ICA_ORDER + difficulty, chapter),
            "input_key": input_key(doc, chapter),
            # The beat was written for the old stage: `beat.py` writes it again.
            "beat": "",
            "beat_ica": None,
            "beat_input_key": None,
            "ica": meta.model_dump(),
        },
    )
    return QuestionStory(**stored)
