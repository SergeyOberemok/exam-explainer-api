"""The frame of a question (a model call, key-free): the line shown BEFORE it (the beat)
and its place in the story (the stage, and the chapter when its text names none).

Its prompt carries no chapter text, so moving or reskinning a chapter reruns nothing. The
model sees only the `KeyFreeQuestion` (stem and the answers
the player will see), the stage list and, when its chapter is not known otherwise
(`chapter_pick`), the chapters it may be set in: for a question without a scenario
paragraph the chapters that claim one (keys and markers), for a developer question in no
problem hub the chapters placed by domain (keys and their capability-map domain titles).
No skin text either way. Never the correct answer,
the feedback or the explanation.

A reply must pass `frame_errors`: the beat gate (`beat_errors`: one line, no widened
fact, no answer given away, `leaks.leak_errors` with the decomposition) plus a known
stage and, when asked, a known chapter.

Stored on the question's `question_story` record, which the knowledge graph, the round
filters and the story order read: a usable record (written for the question's text as
it is) keeps its stage, order and origin, and gets the beat; the chapter is set again
from the text or the question's hub and domain (`story_record.record_fields`), so a hub moved
to another domain moves the question too. Without a usable record one is created
(`origin: "frame"`, order `story_record.ICA_ORDER` plus the question's difficulty).
"""

import logging
from functools import lru_cache
from typing import Literal, NamedTuple

from pydantic import BaseModel, create_model

from claude_exam.api.catalogs.kinds import has_domain_chapters
from claude_exam.api.catalogs.scenarios import (
    DOMAIN_SCENARIOS,
    PARAGRAPH_SCENARIOS,
    STAGES,
    domain_chapter,
    known_scenario,
    known_stage,
    unknown_paragraph,
)
from claude_exam.api.content.exam_terms import widened
from claude_exam.api.content.leaks import answer_only, leak_errors, terms_key
from claude_exam.api.content.question_view import KeyFreeQuestion, key_free
from claude_exam.api.content.records import ICA_ORDER, difficulty_of, usable_story
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.content.stored import read_decomposition
from claude_exam.api.core.text import squash
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.draft import DryCall
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.model_step import MAX_ATTEMPTS
from claude_exam.api.pipeline.records import Records, StoryRepository
from claude_exam.api.pipeline.schemas.records import QuestionStory
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.steps.story_record import (
    MAX_LINE_CHARS,
    MAX_LINE_WORDS,
    PROMPT_LINE_WORDS,
    domain_place,
    needs_chapter_pick,
    record_fields,
)
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.domain import letter

logger = logging.getLogger(__name__)

# Bump when `frame_errors` or `placement` change what is stored from the same reply
# (the prompt is in the input key, `step_key.py`).
CODE_VERSION = "1"
ORIGIN = "frame"
# Hand-placed records (`data/story_seed.json`): never re-staged.
SEED_ORIGIN = "seed"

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


class ChapterPick(NamedTuple):
    """The chapters the model picks from, and how the prompt presents them."""

    # (key, what sets the chapter apart), in catalog order.
    choices: tuple[tuple[str, str], ...]
    header: str
    instruction: str

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.choices)


# A question without a scenario paragraph: the chapters that claim one, by marker.
_PARAGRAPH_HEADER = "key: the system its team builds"
_PARAGRAPH_INSTRUCTION = (
    '- "scenario": the key of the one chapter whose system the question is about. '
    "When the question names no system, take the chapter where its situation would "
    "most naturally come up.\n"
)
# A question of a kind placed by domain that sits in no problem hub (so no domain places
# it): the chapters placed by domain, by the capability-map domains they hold.
_DOMAIN_HEADER = "key: the topics its questions are about"
_DOMAIN_INSTRUCTION = '- "scenario": the key of the one chapter whose topics the question is mostly about.\n'


def chapter_pick(doc: dict, chapter: str = "", capability_map: dict | None = None) -> ChapterPick | None:
    """The chapters the model picks the question's chapter from, None when its chapter
    is known otherwise (its paragraph, or its hub's domain: `chapter`). A question
    without a paragraph picks among the chapters claiming one; a developer question in
    no hub among the chapters placed by domain, shown by the domain titles of
    `capability_map` (the structure, never skin text)."""
    if needs_chapter_pick(doc):
        return ChapterPick(
            tuple((s.key, s.marker) for s in PARAGRAPH_SCENARIOS),
            _PARAGRAPH_HEADER,
            _PARAGRAPH_INSTRUCTION,
        )
    if has_domain_chapters(doc) and domain_place(doc, chapter) is None:
        titles = {
            d["key"]: squash(d.get("title") or d["key"])
            for d in (capability_map or {}).get("domains") or []
            if isinstance(d, dict) and isinstance(d.get("key"), str)
        }
        return ChapterPick(
            tuple((s.key, ", ".join(titles.get(k, k) for k in s.domains)) for s in DOMAIN_SCENARIOS),
            _DOMAIN_HEADER,
            _DOMAIN_INSTRUCTION,
        )
    return None


def _chapters(pick: ChapterPick) -> str:
    """The chapters the question may be set in: their keys and what sets them apart
    (the structure, not the theme's text)."""
    return (
        f'\nCHAPTERS - "{pick.header}"\n' + "\n".join(f"- {key}: {text}" for key, text in pick.choices) + "\n"
    )


def messages(q: KeyFreeQuestion, pick: ChapterPick | None = None) -> tuple[str, str]:
    """The (system, user) messages that frame a question; with `pick` the model also
    picks the chapter (`chapter_pick`). 422 without answers."""
    if not q.answers:
        raise NotProcessable("question has no answers")
    if pick:
        instruction = pick.instruction
        field = '  "scenario": ' + " | ".join(f'"{k}"' for k in pick.keys) + ",\n"
    else:
        instruction, field = "", ""
    system = (
        _SYSTEM_MESSAGE.replace("{{STAGES}}", "\n".join(f"- {s.key}: {s.description}" for s in STAGES))
        .replace("{{CHAPTERS}}", _chapters(pick) if pick else "")
        .replace("{{PICK}}", instruction)
        .replace("{{SCENARIO_FIELD}}", field)
        .replace("{{STAGE_KEYS}}", " | ".join(f'"{s.key}"' for s in STAGES))
        .replace("{{LINE_WORDS}}", str(PROMPT_LINE_WORDS))
    )
    choices = "\n".join(f"  {letter(i)}. {a}" for i, a in enumerate(q.answers))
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
    doc: dict,
    decomposition: QuestionDecomposition | None = None,
    chapter: str = "",
    capability_map: dict | None = None,
) -> str | None:
    """The input key of the frame of `doc` (`step_key.py`); None when it cannot have one.
    It covers the answer-only entities the leak gate tested (`leaks.terms_key`) and the
    chapter placed by domain (`chapter`, from the question's hub), which the frame
    stores: a hub moved to another domain frames the question again. A developer question
    in no hub picks its chapter (`chapter_pick`, in the messages)."""
    if unknown_paragraph(doc):
        return None
    q = key_free(doc)

    def build() -> str:
        parts = list(messages(q, chapter_pick(doc, chapter, capability_map)))
        terms = terms_key(answer_only(q, decomposition).narrow())
        placed = _domain_chapter(doc, chapter)
        return step_key(
            CODE_VERSION,
            *parts,
            *([terms] if terms else []),
            *([f"chapter:{placed}"] if placed else []),
        )

    return key_or_none(build)


def beat_errors(
    q: KeyFreeQuestion, parsed: dict, decomposition: QuestionDecomposition | None = None
) -> list[str]:
    """What makes a reply unusable (empty when it passes)."""
    text = parsed.get("beat")
    text = squash(text) if isinstance(text, str) else ""
    if not text:
        return ['"beat" must be one sentence']
    errors = []
    if len(text.split()) > MAX_LINE_WORDS or len(text) > MAX_LINE_CHARS:
        errors.append(f"the beat is longer than {MAX_LINE_WORDS} words")
    sweeping = widened(q.question, text)
    if sweeping:
        errors.append(
            f"the beat says {', '.join(sweeping)}, which the question does not: keep "
            "its own scope (most, some, these), never widen a fact"
        )
    errors += leak_errors(
        [("the beat", text)],
        answer_only(q, decomposition).narrow(),
        "the line before the question must not say what any answer proposes",
    )
    return errors


def frame_errors(
    q: KeyFreeQuestion,
    parsed: dict,
    decomposition: QuestionDecomposition | None = None,
    pick: ChapterPick | None = None,
) -> list[str]:
    """What makes a reply unusable (empty when it passes)."""
    errors = []
    if known_stage(parsed.get("stage")) is None:
        errors.append(
            f'"stage" must be one of {", ".join(s.key for s in STAGES)}, got {parsed.get("stage")!r}'
        )
    if pick and parsed.get("scenario") not in pick.keys:
        errors.append(f'"scenario" must be one of {", ".join(pick.keys)}, got {parsed.get("scenario")!r}')
    return errors + beat_errors(q, parsed, decomposition)


class FrameReply(BaseModel):
    """The reply shape of the frame step, sent as the reply schema only (`frame_errors`
    is the gate; the schema is not in the input key)."""

    stage: Literal[tuple(s.key for s in STAGES)]
    beat: str


@lru_cache
def _pick_reply(keys: tuple[str, ...]) -> type[FrameReply]:
    """The reply shape when the model picks the chapter among `keys`."""
    return create_model("FramePickReply", __base__=FrameReply, scenario=(Literal[keys], ...))


async def frame_item(
    llm: InterrogationService,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
    decomposition: QuestionDecomposition | None = None,
    chapter: str = "",
    capability_map: dict | None = None,
) -> tuple[dict, CallMeta]:
    """The frame of one question: `beat`, `stage` and, when its chapter is not known
    otherwise (`chapter_pick`), `scenario` (502 when the last reply still fails
    `frame_errors`; 422 for a paragraph no chapter claims)."""
    if unknown_paragraph(doc):
        raise NotProcessable("the question's scenario is not in catalogs/scenarios.py")
    q = key_free(doc)
    pick = chapter_pick(doc, chapter, capability_map)
    system, user = messages(q, pick)
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="frame",
        schema=_pick_reply(pick.keys) if pick else FrameReply,
        validate=lambda parsed: frame_errors(q, parsed, decomposition, pick),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        label=doc.get("_id"),
    )
    fields = {"beat": squash(parsed["beat"]), "stage": known_stage(parsed["stage"])}
    if pick:
        fields["scenario"] = parsed["scenario"]
    return fields, meta


def placement(
    doc: dict,
    record: dict | None,
    framed: dict,
    chapter: str = "",
    difficulty: int = 0,
    restage: bool = False,
) -> dict:
    """The `question_story` fields of a framed question. A usable record (written for
    the question's text as it is) keeps its stage, order, origin and a chapter the model
    picked; the chapter read from the text or placed by domain is set again. With
    `restage`, a usable record a model wrote (not a hand-placed seed) takes the frame's
    key-free stage instead, and its origin becomes the frame's. Otherwise the frame's
    stage and chapter, ordered `ICA_ORDER` plus `difficulty`."""
    usable = usable_story(doc, record)
    if usable is not None:
        stage = usable["stage"]
        order = usable.get("order") if isinstance(usable.get("order"), int) else ICA_ORDER + difficulty
        origin = usable.get("origin") or ORIGIN
        if restage and origin != SEED_ORIGIN:
            stage, origin = framed["stage"], ORIGIN
        # A chapter placed by domain is set again below; only a picked one is kept.
        kept = usable.get("scenario") if usable.get("scenario_origin") != "map" else None
        picked = known_scenario(kept) or framed.get("scenario")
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
    capability_map: dict | None = None,
    restage: bool = False,
) -> QuestionStory:
    """Frame one question and store it on its story record (`placement`). `chapter` is
    its chapter placed by domain ("" for none), `difficulty` (1-3, 0 when unknown) orders
    a new record; `capability_map` names the domains of the chapters a developer question
    in no hub picks from; `restage` lets the key-free frame re-place a model-written
    stage. 409 when a usable record changed meanwhile."""
    question_id = str(doc["_id"])
    record = await story.get(question_id)
    framed, meta = await frame_item(llm, doc, model_id, max_tokens, decomposition, chapter, capability_map)
    fields = {
        **placement(doc, record, framed, chapter, difficulty, restage),
        "beat": framed["beat"],
        "frame_ica": meta.model_dump(),
        "frame_input_key": input_key(doc, decomposition, chapter, capability_map),
    }
    if usable_story(doc, record) is not None:
        stored = await story.set_if_unchanged(
            record, fields, conflict="story changed while the frame was written; retry"
        )
    else:
        stored = await story.upsert(question_id, {**fields, "win": "", "fail": ""})
    return QuestionStory(**stored)


def _story_chapter(doc: dict, records: Records) -> str:
    """The chapter placed by domain the frame step gives a question of such a kind
    (developer questions), from its hubs and the capability map; "" for another kind."""
    if not has_domain_chapters(doc):
        return ""
    return domain_chapter(records.problems, records.capability_map)


def _frame_key(doc: dict, records: Records) -> str | None:
    return input_key(
        doc,
        read_decomposition(records.decomposition, doc),
        _story_chapter(doc, records),
        records.capability_map,
    )


async def frame_inputs(stores: Stores, doc: dict) -> dict:
    """What the frame reads besides the question (`frame_item` / `frame_and_store`
    keywords): its decomposition, chapter placed by domain, difficulty and the map."""
    records = await stores.records.load(str(doc["_id"]))
    return {
        "decomposition": read_decomposition(records.decomposition, doc),
        "chapter": _story_chapter(doc, records),
        "difficulty": difficulty_of(records.objectives),
        "capability_map": records.capability_map,
    }


async def _run_frame(call: StepCall):
    return await frame_and_store(
        call.llm,
        call.stores.story,
        call.doc,
        call.model_id,
        call.max_tokens,
        **await frame_inputs(call.stores, call.doc),
        restage=call.restage,
    )


async def _dry(c: DryCall):
    # The beat and, without a stored story record, the place this run gives the question
    # (`frame.placement`; a chapter placed by domain is left out: the dry run does not
    # read the hubs), which a dry compose then uses.
    framed, meta = await frame_item(c.llm, c.doc, c.model, decomposition=c.result.decomposition)
    c.result.beat = framed["beat"]
    c.story["beat"] = framed["beat"]
    if c.story_record is None:
        c.story["stage"] = framed["stage"]
        c.story["framed_record"] = {
            **placement(c.doc, None, framed, difficulty=difficulty_of(c.objectives_record)),
            "beat": framed["beat"],
        }
    return meta


STEP = Step(
    # The beat and the place in the story (key-free), on the story record; see
    # `story_record.py`.
    "frame",
    "story",
    "frame_input_key",
    result=lambda r: (r.story or {}).get("frame_input_key"),
    expected=_frame_key,
    run=_run_frame,
    needs="decompose",
    dry=_dry,
)
