"""The frame of a question (a model call, key-free): the line shown BEFORE it (the beat)
and its place in the story (the stage, and the chapter when its text names none).

It replaces the story step (`story.py`, which saw the key to write the win / fail lines
after the answer) and the beat step (`beat.py`, which read the company and the chapter's
intro), both switched off since 2026-12-20 (`PIPELINE_DISABLED_STEPS`): the lines after
the answer were barely read, and the chapter text in the prompts reran steps on every
chapter move or reskin. The model sees only the `KeyFreeQuestion` (stem and the answers
the player will see), the stage list and, for a question without a scenario paragraph,
the chapters that claim one (keys and markers, no skin text). Never the correct answer,
the feedback or the explanation.

A reply must pass `frame_errors`: the beat gate (`beat.beat_errors`: one line, no widened
fact, no answer given away, `leaks.leak_errors` with the decomposition) plus a known
stage and, when asked, a known chapter.

Stored on the question's `question_story` record, which the knowledge graph, the round
filters and the story order read: a usable record (written for the question's text as
it is) keeps its stage, order and origin, and gets the beat; the chapter is set again
from the text or the question's hub and domain (`story.record_fields`), so a hub moved
to another domain moves the question too. Without a usable record one is created
(`origin: "frame"`, order `story.ICA_ORDER` plus the question's difficulty).
"""

import logging
from typing import Literal

from pydantic import BaseModel

from claude_exam.api.game.domain import usable_story
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.beat import beat_errors
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.leaks import answer_only, terms_key
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, key_free
from claude_exam.api.pipeline.records import StoryRepository
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.story import (
    ICA_ORDER,
    PROMPT_LINE_WORDS,
    domain_place,
    needs_chapter_pick,
    record_fields,
)
from claude_exam.api.scenario_catalog import (
    BY_KEY,
    PARAGRAPH_SCENARIOS,
    STAGES,
    known_scenario,
    known_stage,
    unknown_paragraph,
)
from claude_exam.api.schemas.decomposition import QuestionDecomposition
from claude_exam.api.schemas.records import QuestionStory
from claude_exam.api.text import squash

logger = logging.getLogger(__name__)

# Bump when `frame_errors` or `placement` change what is stored from the same reply
# (the prompt is in the input key, `step_key.py`).
CODE_VERSION = "1"
MAX_ATTEMPTS = 3
ORIGIN = "frame"

_SYSTEM_MESSAGE = """\
You frame one multiple-choice exam question for a quiz game: you write the one line \
shown just BEFORE the question and say at which stage of a project it comes up. The \
exam is about Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt \
engineering, tool use and agent design.

STAGES OF A PROJECT - "key: when a question belongs to it"
{{STAGES}}
{{CHAPTERS}}
WHAT TO WRITE
{{PICK}}- "stage": the one stage key that fits what happens in the question. Decide from \
the situation the question describes, not from its topic.
- "beat": what lands on the team's desk. State the problem or the decision as the team \
sees it, with the one or two concrete facts of the question that make it real (a \
number, a symptom). You do not know which answer is correct, and the line must not \
hint at any answer: do not name what an answer proposes, do not repeat an answer, and \
do not say what should be done.

STYLE OF THE BEAT
- At most {{LINE_WORDS}} words, plain English, present tense, about the team and the \
systems the question itself describes. Invent no company, product or system.
- Name no person. Say who acts by team or role (the support team, a reviewer), or not \
at all.
- No exclamation marks, no "you".
- Do not repeat the question's sentences. The line is a symptom or a situation, not a \
summary.
- Keep each fact's scope and wording: "most" stays "most", "silent or ambiguous" does \
not become "never covers", and no "all", "every" or "never" the question does not use.

EXAMPLES OF THE STYLE - from other questions; never reuse their content.
- "In 9% of runs the report is written before synthesis has finished, and citations \
are missing."
- "On pull requests with 40 files the reviewer contradicts itself and misses changes \
that span files."
- "The team wants every pull request on the refund tools reviewed by Claude in CI, with \
a script deciding pass or fail."

OUTPUT FORMAT - respond with ONLY a single valid JSON object and nothing else - no \
markdown fences, no prose, no comments. Exactly this schema:

{
{{SCENARIO_FIELD}}  "stage": {{STAGE_KEYS}},
  "beat": "<one line>"
}\
"""


def _chapters() -> str:
    """The chapters a question without a scenario paragraph may be set in: their keys
    and markers (the structure, not the theme's text)."""
    return '\nCHAPTERS - "key: the system its team builds"\n' + "\n".join(
        f"- {s.key}: {s.marker}" for s in PARAGRAPH_SCENARIOS
    ) + "\n"


def messages(q: KeyFreeQuestion, pick_chapter: bool = False) -> tuple[str, str]:
    """The (system, user) messages that frame a question; with `pick_chapter` the model
    also picks the chapter (a question without a scenario paragraph). 422 without
    answers."""
    if not q.answers:
        raise NotProcessable("question has no answers")
    if pick_chapter:
        pick = (
            '- "scenario": the key of the one chapter whose system the question is about. '
            "When the question names no system, take the chapter where its situation would "
            "most naturally come up.\n"
        )
        field = '  "scenario": ' + " | ".join(f'"{s.key}"' for s in PARAGRAPH_SCENARIOS) + ",\n"
    else:
        pick, field = "", ""
    system = (
        _SYSTEM_MESSAGE.replace("{{STAGES}}", "\n".join(f"- {s.key}: {s.description}" for s in STAGES))
        .replace("{{CHAPTERS}}", _chapters() if pick_chapter else "")
        .replace("{{PICK}}", pick)
        .replace("{{SCENARIO_FIELD}}", field)
        .replace("{{STAGE_KEYS}}", " | ".join(f'"{s.key}"' for s in STAGES))
        .replace("{{LINE_WORDS}}", str(PROMPT_LINE_WORDS))
    )
    choices = "\n".join(f"  {chr(65 + i)}. {a}" for i, a in enumerate(q.answers))
    user = (
        f"QUESTION:\n{q.stem or q.question}\n\n"
        "ANSWERS THE PLAYER WILL SEE AFTER THE LINE (name or hint none of them):\n"
        f"{choices}"
    )
    return system, user


def _domain_chapter(doc: dict, chapter: str) -> str:
    """`chapter` when it is the question's chapter placed by domain, else ""."""
    placed = domain_place(doc, chapter)
    return placed.key if placed else ""


def input_key(
    doc: dict, decomposition: QuestionDecomposition | None = None, chapter: str = ""
) -> str | None:
    """The input key of the frame of `doc` (`step_key.py`); None when it cannot have one.
    It covers the answer-only entities the leak gate tested (`leaks.terms_key`) and the
    chapter placed by domain (`chapter`, from the question's hub), which the frame
    stores: a hub moved to another domain frames the question again."""
    if unknown_paragraph(doc):
        return None
    q = key_free(doc)

    def build() -> str:
        parts = list(messages(q, needs_chapter_pick(doc)))
        terms = terms_key(answer_only(q, decomposition).narrow())
        placed = _domain_chapter(doc, chapter)
        return step_key(
            CODE_VERSION,
            *parts,
            *([terms] if terms else []),
            *([f"chapter:{placed}"] if placed else []),
        )

    return key_or_none(build)


def frame_errors(
    q: KeyFreeQuestion,
    parsed: dict,
    decomposition: QuestionDecomposition | None = None,
    pick_chapter: bool = False,
) -> list[str]:
    """What makes a reply unusable (empty when it passes)."""
    errors = []
    if known_stage(parsed.get("stage")) is None:
        errors.append(
            f'"stage" must be one of {", ".join(s.key for s in STAGES)}, got {parsed.get("stage")!r}'
        )
    if pick_chapter:
        picked = known_scenario(parsed.get("scenario"))
        if picked is None or not BY_KEY[picked].marker:
            errors.append(
                '"scenario" must be one of '
                f"{', '.join(s.key for s in PARAGRAPH_SCENARIOS)}, got {parsed.get('scenario')!r}"
            )
    return errors + beat_errors(q, parsed, decomposition)


class FrameReply(BaseModel):
    """The reply shape of the frame step, sent as the reply schema only (`frame_errors`
    is the gate; the schema is not in the input key)."""

    stage: Literal[tuple(s.key for s in STAGES)]
    beat: str


class FramePickReply(FrameReply):
    """The same, for a question with no scenario paragraph: the model picks the chapter."""

    scenario: Literal[tuple(s.key for s in PARAGRAPH_SCENARIOS)]


async def frame_item(
    llm: InterrogationService,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    decomposition: QuestionDecomposition | None = None,
) -> tuple[dict, CallMeta]:
    """The frame of one question: `beat`, `stage` and, for a question without a scenario
    paragraph, `scenario` (502 when the last reply still fails `frame_errors`; 422 for a
    paragraph no chapter claims)."""
    if unknown_paragraph(doc):
        raise NotProcessable("the question's scenario is not in scenario_catalog.py")
    q = key_free(doc)
    pick = needs_chapter_pick(doc)
    system, user = messages(q, pick)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="frame",
        schema=FramePickReply if pick else FrameReply,
        validate=lambda parsed: frame_errors(q, parsed, decomposition, pick),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        label=doc.get("_id"),
    )
    fields = {"beat": squash(parsed["beat"]), "stage": known_stage(parsed["stage"])}
    if pick:
        fields["scenario"] = known_scenario(parsed["scenario"])
    return fields, meta


def placement(
    doc: dict, record: dict | None, framed: dict, chapter: str = "", difficulty: int = 0
) -> dict:
    """The `question_story` fields of a framed question. A usable record (written for
    the question's text as it is) keeps its stage, order, origin and a chapter the model
    picked; the chapter read from the text or placed by domain is set again. Otherwise
    the frame's stage and chapter, ordered `ICA_ORDER` plus `difficulty`."""
    usable = usable_story(doc, record)
    if usable is not None:
        stage = usable["stage"]
        order = usable.get("order") if isinstance(usable.get("order"), int) else ICA_ORDER + difficulty
        origin = usable.get("origin") or ORIGIN
        picked = known_scenario(usable.get("scenario")) or framed.get("scenario")
    else:
        stage, order, origin = framed["stage"], ICA_ORDER + difficulty, ORIGIN
        picked = framed.get("scenario")
    fields = {"stage": stage, **({"scenario": picked} if picked else {})}
    return record_fields(doc, fields, origin, order, chapter)


async def frame_and_store(
    llm: InterrogationService,
    story: StoryRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    decomposition: QuestionDecomposition | None = None,
    chapter: str = "",
    difficulty: int = 0,
) -> QuestionStory:
    """Frame one question and store it on its story record (`placement`). `chapter` is
    its chapter placed by domain ("" for none), `difficulty` (1-3, 0 when unknown) orders
    a new record. 409 when a usable record changed meanwhile."""
    question_id = str(doc["_id"])
    record = await story.get(question_id)
    framed, meta = await frame_item(llm, doc, model_id, max_tokens, decomposition)
    fields = {
        **placement(doc, record, framed, chapter, difficulty),
        "beat": framed["beat"],
        "frame_ica": meta.model_dump(),
        "frame_input_key": input_key(doc, decomposition, chapter),
    }
    if usable_story(doc, record) is not None:
        stored = await story.set_if_unchanged(
            record, fields, conflict="story changed while the frame was written; retry"
        )
    else:
        stored = await story.upsert(question_id, {**fields, "win": "", "fail": ""})
    return QuestionStory(**stored)
