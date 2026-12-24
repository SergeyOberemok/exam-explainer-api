"""The game document of a question (`game_question`): the pipeline's last step, no model call.

The game reads one document per question and nothing else. This step puts it together
from what the earlier steps stored, so the rules for what is usable (a decomposition
written for the question's text as it is, a usable story record, icons still in the
catalog, ...) live here and not in the game's request handlers.

The document is shaped for how a player meets the question (`schemas.game.GameCard`):

1. `briefing`: the question's semantic parts in the order context, current state,
   constraint, problem, consequence, background (how the components the question
   names work, `background.py`), analogy (an everyday picture of the problem,
   `analogy.py`), goal, shown one by one, then the `ask`.
2. `tools`: one per answer: its text, what it proposes (`label`, the decomposition's
   unjudged `answer_options[].mechanism`), the `cast` members it is made of
   (`components`: concepts included, which tell the answers apart) and the steps it
   performs (`steps`, from `option_flows.py`: drawn key-free and gated to describe,
   never judge; empty without them). Every icon (cast, actions, tools, the question,
   flow nodes that draw a member) comes from `content/entity_catalog.py`: a cast member or
   event the vault's entity catalog names keeps its wording but takes the catalog's
   icon and key (`entity`), so the game draws it the same way in every question.
3. `map`: the pre-answer flow, unchanged.
4. After answering, `key.outcomes[answer]`: the answer's verdict and `impact`, from the
   key; `key.review`, the question's explanation; and `key.analogy`, the analogy's payoff.
   The other texts of the contract (consequences, misconceptions, beats, rule,
   requirements, win / fail, resolution flow, keywords) stay empty: the steps that wrote
   them were removed because they were barely read.
   `key.explainer` is the question in simple words (`explainer.py`, with the cause and
   the wrong answers' results from `case.py`; only stored when there is one that fits).

`public` is everything sent before answering; `key` stays in the round entry. Nothing
in `public` comes from the answer key: the parts, cast, tools and map are built from
the key-free steps (the answer steps included), and `tests/test_compose.py` checks it
with sentinel strings.

A question is composed only when everything it needs is there: a playable question, a
current decomposition with a briefing and a flow, a usable story record (written by the
frame step) and objectives. The answer steps, the background, the analogy and the
explainer are used when there.
Otherwise the step answers 422 with what is missing, and an
older document of the question is deleted (the game stops serving it).

The input key is a hash of the composed document itself, so the stored one is current
exactly while composing again would give the same document: any upstream change that
shows in the game (a new beat, a new icon, a catalog key that left)
outdates it, and nothing has to be bumped.
"""

import json
import re

from pydantic import ValidationError

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content import entity_catalog
from claude_exam.api.content.leaks import answer_only_entities
from claude_exam.api.content.question_view import KeyFreeQuestion, key_free, the_ask
from claude_exam.api.content.records import difficulty_of, has_flow, objectives_of, story_of, usable_story
from claude_exam.api.content.schemas import QuestionDecomposition, SemanticPart
from claude_exam.api.content.source import listed_actions
from claude_exam.api.content.stored import (
    read_analogy,
    read_decomposition,
    read_option_flows,
    read_payoff,
)
from claude_exam.api.core.clock import utc_now
from claude_exam.api.game.document import flow_of, game_flow, parts_of, to_review
from claude_exam.api.game.schemas import (
    GameAction,
    GameAsk,
    GameCard,
    GameCardKey,
    GameCastMember,
    GameExplainedAnswer,
    GameExplainer,
    GameFlow,
    GameOutcome,
    GameTool,
)
from claude_exam.api.pipeline.draft import DryCall
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.flowchart import as_flow
from claude_exam.api.pipeline.records import GameQuestionRepository
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.questions import hold
from claude_exam.api.questions.domain import MAX_STORED_ANSWERS, answers_of, correct_indices, has_valid_key

# Bump when the same records compose into a different document.
CODE_VERSION = "1"

# The order of the briefing: where the player is, what holds, what they may not change,
# what goes wrong and what it costs, then what they want. The ask comes last, apart.
BRIEFING_ORDER = (
    "context",
    "current_state",
    "constraint",
    "problem",
    "consequence",
    # How the components the question names work (`background.py`): what the reader
    # needs to know, just before the goal and the ask.
    "background",
    # An everyday picture of the problem (`analogy.py`), after the facts it mirrors.
    "analogy",
    "goal",
)


def _shown_payoff(record: dict, briefing: list) -> str:
    """The analogy's payoff, only when the briefing shows the setup it finishes ("" when
    the briefing dropped the setup as a leak, or is older than the stored analogy): a
    payoff for a picture the player never saw explains nothing."""
    analogy = read_analogy(record)
    if analogy is None:
        return ""
    setup = analogy.setup.strip()
    if not any(p.role == "analogy" and p.text.strip() == setup for p in briefing):
        return ""
    return read_payoff(record)


# Paired bold marks; the `**` of a file pattern (`**/*.sql`) is none.
_BOLD = re.compile(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*")


def _unmarked(text: str) -> str:
    """`text` without bold and code marks, which the game would show as they are. Its
    paragraphs stay."""
    return _BOLD.sub(r"\1", text).replace("`", "")


def _explainer(doc: dict, case: dict | None, record: dict | None) -> GameExplainer:
    """The question in simple words: its explainer, whose `problem` and `why` texts are the
    cause and what is said of each answer (`plain`). One written before it had them takes
    the cause and the wrong answers' results of its case. Empty unless both were written for the question's text as it is
    and the table fits the key (a result per answer and test; exactly the correct answers
    pass every test), so a corrected key never shows an explainer that argues for the old
    one. It never keeps a question from being composed."""
    now = text_hash(doc)
    if not case or not record or case.get("text_hash") != now or record.get("text_hash") != now:
        return GameExplainer()
    try:
        found = GameExplainer.model_validate(
            {
                k: record[k]
                for k in ("fact", "tests", "options", "trap", "terms", "ignore", "rule")
                if k in record
            }
        )
        then = {int(w["index"]): str(w["then"]) for w in case.get("if_wrong") or []}
    except (ValidationError, KeyError, TypeError, ValueError):
        return GameExplainer()
    correct = set(correct_indices(doc))
    options = sorted(found.options, key=lambda o: o.index)
    fits = (
        bool(found.tests)
        and [o.index for o in options] == list(range(len(answers_of(doc))))
        and all(len(o.results) == len(found.tests) for o in options)
        and all(all(r.passes for r in o.results) == (o.index in correct) for o in options)
        and 0 <= found.trap.index < len(options)
        and found.trap.index not in correct
    )
    if not fits:
        return GameExplainer()
    whys = {int(o["index"]): o.get("why") or "" for o in record["options"]}
    if record.get("problem") and all(whys.values()):
        found.plain = True
        found.cause = _unmarked(record["problem"])
        found.fact = _unmarked(found.fact)
        found.analogy = _unmarked(record.get("analogy") or "")
        found.trap.shared = _unmarked(found.trap.shared)
        found.trap.difference = _unmarked(found.trap.difference)
        found.rule = _unmarked(found.rule)
        for term in found.terms:
            term.meaning = _unmarked(term.meaning)
        found.options = [
            GameExplainedAnswer(index=o.index, results=o.results, then=_unmarked(whys[o.index]))
            for o in options
        ]
        return found
    found.cause = case.get("cause") or ""
    found.options = [
        GameExplainedAnswer(
            index=o.index, results=o.results, then="" if o.index in correct else then.get(o.index, "")
        )
        for o in options
    ]
    return found


def missing(doc: dict, objectives: dict | None, story: dict | None, decomposition: dict | None) -> list[str]:
    """What the question still lacks before it can be composed ([] when nothing)."""
    lacks = []
    if not has_valid_key(doc):
        lacks.append(
            f"a playable question (2 to {MAX_STORED_ANSWERS} answers, one correct, "
            "or several on a multi-select question)"
        )
    semantic = read_decomposition(decomposition, doc)
    if semantic is None:
        lacks.append("decomposition")
    else:
        if not parts_of(decomposition):
            lacks.append("briefing")
        if not has_flow(decomposition):
            lacks.append("flow")
    if usable_story(doc, story) is None:
        lacks.append("story")
    if not objectives_of(objectives):
        lacks.append("objectives")
    return lacks


def _drawn(flow: GameFlow, drawing: entity_catalog.Drawing) -> GameFlow:
    """A flow whose nodes drawing a member of the cast show the member's icon."""
    if not flow.nodes:
        return flow
    nodes = entity_catalog.node_icons(flow.nodes, drawing.cast, drawing.before)
    return flow.model_copy(update={"nodes": nodes})


def _cast(
    semantic: QuestionDecomposition, q: KeyFreeQuestion, drawing: entity_catalog.Drawing
) -> list[GameCastMember]:
    """Every entity of the decomposition with its icon; `scene` is false for one only an
    answer names."""
    resolved, icons = drawing.resolved, drawing.cast
    answer_only = {e.id for e in answer_only_entities(semantic, q)}
    return [
        GameCastMember(
            ref=e.id,
            name=e.name,
            type=e.type,
            aliases=list(e.aliases),
            icon=icons[e.id],
            entity=resolved[e.id].key if e.id in resolved else "",
            scene=e.id not in answer_only,
        )
        for e in semantic.entities
    ]


def _actions(
    semantic: QuestionDecomposition,
    q: KeyFreeQuestion,
    decomposition: dict | None,
    catalog: dict | None,
    links: list | None,
    refs: set[str],
) -> list[GameAction]:
    """What happens in the scenario, in order, between members of the cast (`refs`)."""

    def ref(value: str | None) -> str:
        return value if value in refs else ""

    events = listed_actions(semantic, q)
    picks = entity_catalog.stored_picks(decomposition)
    acted = entity_catalog.resolve(
        entity_catalog.catalog_of(catalog), entity_catalog.links_of(links), events, action=True
    )
    return [
        GameAction(
            ref=event.id,
            name=event.name,
            sequence=event.sequence or 0,
            actor=ref(event.actor_id),
            target=ref(event.target_id),
            inputs=[i for i in event.input_ids if i in refs],
            outputs=[i for i in event.output_ids if i in refs],
            icon=entity_catalog.action_icon(event, acted, picks),
            entity=acted[event.id].key if event.id in acted else "",
        )
        for event in events
    ]


def _briefing_and_ask(
    decomposition: dict | None, q: KeyFreeQuestion, refs: set[str]
) -> tuple[list[SemanticPart], GameAsk]:
    """The parts of the briefing in reading order, and what the question asks."""
    parts = parts_of(decomposition)
    asks = [p for p in parts if p.role == "ask"]
    rank = {role: i for i, role in enumerate(BRIEFING_ORDER)}
    briefing = sorted((p for p in parts if p.role != "ask"), key=lambda p: rank.get(p.role, len(rank)))
    ask = (
        GameAsk(text=asks[-1].text, entity_ids=[i for i in asks[-1].entity_ids if i in refs])
        if asks
        else GameAsk(text=the_ask(q) or q.stem)
    )
    return briefing, ask


def _tools(
    answers: list,
    semantic: QuestionDecomposition,
    decomposition: dict | None,
    drawing: entity_catalog.Drawing,
) -> list[GameTool]:
    """One card per answer: its text, what it proposes, its icon and its steps."""
    count = len(answers)
    proposals = {o.index: o for o in semantic.answer_options}
    steps = read_option_flows(decomposition, count)
    components, tool_icons = drawing.components, drawing.answers
    tools = []
    for i, text in enumerate(answers):
        option = proposals.get(i)
        tools.append(
            GameTool(
                index=i,
                text=text or "",
                label=option.mechanism if option else "",
                icon=tool_icons[i],
                components=components[i],
                steps=_drawn(game_flow(as_flow(steps[i]).model_dump()), drawing) if steps else GameFlow(),
            )
        )
    return tools


def _key(doc: dict, analogy: str, explained: GameExplainer) -> dict:
    """What is sent only with an answer's result. What a question has none of is left out,
    as before the field existed, so its document keeps its input key (`key_of`)."""
    count = len(answers_of(doc))
    correct = correct_indices(doc)
    outcomes = [
        GameOutcome(
            index=i,
            verdict="correct" if i in correct else "incorrect",
            impact="success" if i in correct else "failure",
        )
        for i in range(count)
    ]
    key = GameCardKey(
        correct=correct[0],
        correct_indices=correct,
        review=to_review(doc),
        outcomes=outcomes,
        analogy=analogy,
        explainer=explained,
    )
    empty: dict = {"highlights": True}
    if not key.analogy:
        empty["analogy"] = True
    if not key.explainer.tests:
        empty["explainer"] = True
    elif left_out := {k for k in ("plain", "analogy") if not getattr(key.explainer, k)}:
        empty["explainer"] = left_out
    return key.model_dump(exclude=empty)


def compose(
    doc: dict,
    objectives: dict | None,
    story: dict | None,
    decomposition: dict | None,
    catalog: dict | None = None,
    links: list | None = None,
    case: dict | None = None,
    explainer: dict | None = None,
) -> tuple[dict | None, list[str]]:
    """The game document of a question (`public`, `key` and the fields a round filters
    and orders by), or None and what is missing. `catalog` is the stored
    `entity_catalog` document and `links` the question's stored entity links
    (`question_findings.entities`); None for either is the same as empty. `case` and
    `explainer` are the question's stored records of those steps (optional). Pure."""
    lacks = missing(doc, objectives, story, decomposition)
    if lacks:
        return None, lacks
    semantic = read_decomposition(decomposition, doc)
    answers = answers_of(doc)
    count = len(answers)
    q = key_free(doc)
    place = story_of(doc, story)
    record = usable_story(doc, story) or {}
    drawing = entity_catalog.draw(semantic, q, count, catalog, links, decomposition)
    cast = _cast(semantic, q, drawing)
    refs = {member.ref for member in cast}
    briefing, ask = _briefing_and_ask(decomposition, q, refs)
    card = GameCard(
        id=str(doc["_id"]),
        section=doc.get("section") or "",
        assessment_type=doc.get("assessment_type") or "",
        kind=kind_of(doc),
        scenario=place["scenario"],
        stage=place["stage"],
        objectives=objectives_of(objectives),
        difficulty=difficulty_of(objectives),
        icon=drawing.question,
        beat=place["beat"],
        question=(doc.get("prompt") or {}).get("question") or "",
        stem=place["stem"],
        pick_count=len(correct_indices(doc)),
        briefing=briefing,
        ask=ask,
        cast=cast,
        actions=_actions(semantic, q, decomposition, catalog, links, refs),
        tools=_tools(answers, semantic, decomposition, drawing),
        map=_drawn(flow_of(doc, decomposition), drawing),
    )
    return {
        "section": card.section,
        "assessment_type": card.assessment_type,
        "kind": card.kind,
        "scenario": card.scenario,
        "stage": card.stage,
        "order": record.get("order") if isinstance(record.get("order"), int) else 0,
        "objectives": card.objectives,
        "difficulty": card.difficulty,
        "count": count,
        # The guide is made from the key for the rounds that ask for it (`cards.guided`).
        "public": card.model_dump(exclude={"guide"}),
        "key": _key(doc, _shown_payoff(decomposition, briefing), _explainer(doc, case, explainer)),
    }, []


def key_of(composed: dict) -> str:
    """The input key of a composed document: a hash of what it holds."""
    return step_key(CODE_VERSION, json.dumps(composed, sort_keys=True, ensure_ascii=False))


def input_key(
    doc: dict,
    objectives: dict | None,
    story: dict | None,
    decomposition: dict | None,
    catalog: dict | None = None,
    links: list | None = None,
    case: dict | None = None,
    explainer: dict | None = None,
) -> str | None:
    """The key the question's game document would have if it were composed today (None
    when it cannot be composed)."""
    composed, _ = compose(doc, objectives, story, decomposition, catalog, links, case, explainer)
    return None if composed is None else key_of(composed)


async def compose_and_store(
    store: GameQuestionRepository,
    doc: dict,
    objectives: dict | None,
    story: dict | None,
    decomposition: dict | None,
    catalog: dict | None = None,
    links: list | None = None,
    case: dict | None = None,
    explainer: dict | None = None,
) -> dict:
    """Write the question's game document (upsert by `question_id`). When the question
    cannot be composed, its old document is deleted and the step answers 422 with what
    is missing (a job does not retry a 422)."""
    question_id = str(doc["_id"])
    composed, lacks = compose(doc, objectives, story, decomposition, catalog, links, case, explainer)
    if composed is None:
        await store.delete(question_id)
        raise NotProcessable(f"not ready for the game, missing: {', '.join(lacks)}")
    fields = {
        **composed,
        "question_id": question_id,
        "text_hash": text_hash(doc),
        "input_key": key_of(composed),
        "held": hold.is_held(doc),
        "updated_at": utc_now(),
    }
    await store.replace(question_id, fields)
    return fields


async def _run_compose(call: StepCall):
    records = await call.stores.records.load(call.question_id)
    return await compose_and_store(
        call.stores.game_question,
        call.doc,
        records.objectives,
        records.story,
        records.decomposition,
        records.entity_catalog,
        records.entity_links,
        records.case,
        records.explainer,
    )


async def _dry(c: DryCall):
    # From the pieces of this run and the stored objectives and story (with the beat
    # this run wrote, if it wrote one).
    r = c.result
    story_for = c.story_record or c.story.get("framed_record")
    if c.story_record is not None and r.beat is not None:
        story_for = {**c.story_record, "beat": r.beat}
    game, r.game_missing = compose(
        c.doc,
        c.objectives_record,
        story_for,
        r.decomposition_record(c.doc),
        r.entity_catalog,
        r.entity_links,
        r.case,
        r.explainer,
    )
    r.game = {k: game[k] for k in ("public", "key")} if game else None
    if game is None:
        raise NotProcessable(f"not ready for the game, missing: {', '.join(r.game_missing)}")
    return


STEP = Step(
    "compose",
    "game_question",
    "input_key",
    result=lambda r: r.game_question,
    expected=lambda doc, r: input_key(
        doc, r.objectives, r.story, r.decomposition, r.entity_catalog, r.entity_links, r.case, r.explainer
    ),
    run=_run_compose,
    dry=_dry,
)
