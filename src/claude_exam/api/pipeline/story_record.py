"""The story record of a question (`question_story`): where it sits in the game's story.

The chapter comes from the question's text (`scenario_catalog.scenario_of`); for a
question without a scenario paragraph the frame step picks one of the chapters that claim a
paragraph. A kind with chapters placed by domain (`kinds.py`: a developer question) is
given its chapter by the caller (`scenario_catalog.domain_chapter`, from the question's
hub and the capability map), or none, only a stage, when no such chapter holds it. The
question and its answers are never changed.

A record has an `origin`: "seed" records come from `data/story_seed.json`
(`scripts/load_story_seed.py`, which checks each item with `parse_seed`), "frame" records
are created by the frame step (`frame.py`), and "ica" ones were written by the story step
that step replaced (2026-12-20); it keeps their stage and order.
"""

import logging

from claude_exam.api.kinds import has_chapters, has_domain_chapters
from claude_exam.api.llm.errors import ReplyRejected
from claude_exam.api.pipeline.leaks import MIN_ANSWER_CHARS
from claude_exam.api.scenario_catalog import (
    BY_KEY,
    ScenarioDef,
    known_stage,
    scenario_of,
    split_scenario,
    text_hash,
)
from claude_exam.api.text import squash

logger = logging.getLogger(__name__)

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


def needs_chapter_pick(doc: dict) -> bool:
    """True for a question without a scenario paragraph: the model then picks the
    chapter. A paragraph no chapter claims is not that case (it needs a new chapter),
    nor is a kind without chapters (`kinds.py`: placed by stage alone)."""
    return has_chapters(doc) and not split_scenario((doc.get("prompt") or {}).get("question"))[0]


def domain_place(doc: dict, chapter: str) -> ScenarioDef | None:
    """The chapter placed by domain that a question of such a kind (`kinds.py`) is
    given (`scenario_catalog.domain_chapter`, computed by the caller from the vault's
    hubs and map), None when it has none or its kind takes no such chapter."""
    scenario = BY_KEY.get(chapter or "")
    return scenario if scenario and scenario.domains and has_domain_chapters(doc) else None


def parse_seed(parsed: dict, answers: list, correct: list[int] = ()) -> dict:
    """The fields a hand-written seed item stores: `stage`, `beat` (shown before the
    question), `win` and `fail` (after it). 502 when something is wrong with it: an unknown
    stage, an empty or over-long line, a beat that repeats any answer, or a `win` / `fail`
    that repeats a correct one (`correct`: their indices)."""

    def bad(msg: str) -> ReplyRejected:
        return ReplyRejected(f"Story output rejected: {msg}")

    stage = known_stage(parsed.get("stage"))
    if stage is None:
        raise bad(f"'stage' must be a stage key, got {parsed.get('stage')!r}")

    fields: dict = {"stage": stage}
    names = ("beat", "win", "fail")
    for name in names:
        text = parsed.get(name)
        text = squash(text) if isinstance(text, str) else ""
        if not text:
            raise bad(f"'{name}' must be a sentence")
        if len(text.split()) > SEED_LINE_WORDS or len(text) > MAX_LINE_CHARS:
            raise bad(f"'{name}' is longer than {SEED_LINE_WORDS} words")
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
