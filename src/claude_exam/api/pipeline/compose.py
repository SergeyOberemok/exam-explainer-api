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
   flow nodes that draw a member) comes from `entity_catalog.py`: a cast member or
   event the vault's entity catalog names keeps its wording but takes the catalog's
   icon and key (`entity`), so the game draws it the same way in every question.
3. `map`: the pre-answer flow, unchanged.
4. After answering, `key.outcomes[answer]`: the answer's verdict, `impact` and
   `consequence` (written by the resolve step), its misconception and its gaps, and
   the strategy played out (`beats`, `finding`, `next_move`, `playout.py`); and
   `key.highlights`, the keywords the client finds and highlights in what it shows
   after answering (`highlights.py`; only stored when there are some).
   Since 2026-12-20 the story, resolve, play-out and keyword steps are switched off
   (`hold.DISABLED`): the outcomes then carry only the verdict and impact, from the
   key, and the misconceptions, win / fail lines, rule, requirements, resolution flow
   and keywords are left empty; the review (the question's explanation) and the
   analogy's payoff stay.
   `key.explainer` is the question in simple words (`explainer.py`, with the cause and
   the wrong answers' results from `case.py`; only stored when there is one that fits).

`public` is everything sent before answering; `key` stays in the round entry. Nothing
in `public` comes from the answer key: the parts, cast, tools and map are built from
the key-free steps (the answer steps included), and `tests/test_compose.py` checks it
with sentinel strings.

A question is composed only when everything is there: a playable question, a current
decomposition with a briefing, flow and a resolution with consequences (while the
resolve step is on), a usable story record (written by the frame step) and objectives (a play-out and the answer steps are used when there, not
required). Otherwise the step answers 422 with what is missing, and an
older document of the question is deleted (the game stops serving it).

The input key is a hash of the composed document itself, so the stored one is current
exactly while composing again would give the same document: any upstream change that
shows in the game (a new beat, a new icon, a new resolution, a catalog key that left)
outdates it, and nothing has to be bumped.
"""

import json

from pydantic import ValidationError

from claude_exam.api import entity_catalog
from claude_exam.api.clock import utc_now
from claude_exam.api.game.domain import (
    MAX_STORED_ANSWERS,
    answers_of,
    correct_indices,
    difficulty_of,
    flow_of,
    game_flow,
    has_valid_key,
    misconceptions_of,
    objectives_of,
    outcomes_of,
    parts_of,
    story_of,
    to_review,
    usable_story,
)
from claude_exam.api.kinds import kind_of
from claude_exam.api.pipeline import hold
from claude_exam.api.pipeline.analogy_payoff import read_payoff
from claude_exam.api.pipeline.briefing import read_analogy
from claude_exam.api.pipeline.decompose import (
    has_flow,
    has_resolution,
    listed_actions,
    read_decomposition,
)
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.highlights import read_highlights
from claude_exam.api.pipeline.leaks import answer_only_entities
from claude_exam.api.pipeline.option_flows import as_flow, read_option_flows
from claude_exam.api.pipeline.question_view import key_free, the_ask
from claude_exam.api.pipeline.records import GameQuestionRepository
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.api.schemas.decomposition import (
    OptionPlayout,
    Playout,
    Resolution,
)
from claude_exam.api.schemas.game import (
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


def _resolution(doc: dict, record: dict) -> Resolution | None:
    """The stored resolution if it fits the question: one option per answer, verdicts
    matching the key and a consequence for every option (one written before
    consequences existed is not enough for the game)."""
    try:
        resolution = Resolution.model_validate(record["resolution"])
    except (ValidationError, KeyError, TypeError):
        return None
    count = len(answers_of(doc))
    correct = set(correct_indices(doc))
    options = sorted(resolution.options, key=lambda o: o.index)
    if [o.index for o in options] != list(range(count)):
        return None
    if any((o.verdict == "correct") != (o.index in correct) for o in options):
        return None
    if any(not o.consequence.strip() for o in options):
        return None
    resolution.options = options
    return resolution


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


def _playouts(record: dict, count: int) -> dict[int, OptionPlayout]:
    """The stored play-out by answer index, {} without one that fits the question. Not
    required (`missing`): a question without it is served with its consequences only."""
    try:
        playout = Playout.model_validate(record["playout"])
    except (ValidationError, KeyError, TypeError):
        return {}
    options = {o.index: o for o in playout.options}
    return options if sorted(options) == list(range(count)) else {}


def _explainer(doc: dict, case: dict | None, record: dict | None) -> GameExplainer:
    """The question in simple words: its explainer with the cause and the wrong answers'
    results of its case. Empty unless both were written for the question's text as it is
    and the table fits the key (a result per answer and test; exactly the correct answers
    pass every test), so a corrected key never shows an explainer that argues for the old
    one. It never keeps a question from being composed."""
    now = text_hash(doc)
    if not case or not record or case.get("text_hash") != now or record.get("text_hash") != now:
        return GameExplainer()
    try:
        found = GameExplainer.model_validate(
            {k: record[k] for k in ("fact", "tests", "options", "trap", "terms", "ignore", "rule") if k in record}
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
    found.cause = case.get("cause") or ""
    found.options = [
        GameExplainedAnswer(
            index=o.index, results=o.results, then="" if o.index in correct else then.get(o.index, "")
        )
        for o in options
    ]
    return found


def missing(
    doc: dict, objectives: dict | None, story: dict | None, decomposition: dict | None
) -> list[str]:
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
        elif hold.is_disabled("resolve"):
            pass
        elif not has_resolution(decomposition):
            lacks.append("resolution")
        elif not lacks and _resolution(doc, decomposition) is None:
            lacks.append("resolution with a consequence per answer")
    if usable_story(doc, story) is None:
        lacks.append("story")
    if not objectives_of(objectives):
        lacks.append("objectives")
    return lacks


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
    # The texts after the answer that were barely read (2026-12-20): while their steps
    # are switched off (`hold.DISABLED`) the game gets none of them, only the verdicts
    # (from the key), the review (the question's own explanation) and the analogy's
    # payoff. The misconceptions go with the resolution; the objectives stay stored.
    resolution = None if hold.is_disabled("resolve") else _resolution(doc, decomposition)
    answers = answers_of(doc)
    count = len(answers)
    q = key_free(doc)
    place = story_of(doc, story)
    record = usable_story(doc, story) or {}

    drawing = entity_catalog.draw(semantic, q, count, catalog, links, decomposition)
    resolved, icons = drawing.resolved, drawing.cast
    answer_only = {e.id for e in answer_only_entities(semantic, q)}
    cast = [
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
    refs = {member.ref for member in cast}

    def ref(value: str | None) -> str:
        return value if value in refs else ""

    def drawn(flow: GameFlow) -> GameFlow:
        """A flow whose nodes drawing a member show the member's icon."""
        if not flow.nodes:
            return flow
        return flow.model_copy(
            update={"nodes": entity_catalog.node_icons(flow.nodes, icons, drawing.before)}
        )

    events = listed_actions(semantic, q)
    picks = entity_catalog.stored_picks(decomposition)
    acted = entity_catalog.resolve(
        entity_catalog.catalog_of(catalog), entity_catalog.links_of(links), events, action=True
    )
    actions = [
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

    parts = parts_of(decomposition)
    asks = [p for p in parts if p.role == "ask"]
    rank = {role: i for i, role in enumerate(BRIEFING_ORDER)}
    briefing = sorted(
        (p for p in parts if p.role != "ask"), key=lambda p: rank.get(p.role, len(rank))
    )
    ask = (
        GameAsk(text=asks[-1].text, entity_ids=[i for i in asks[-1].entity_ids if i in refs])
        if asks
        else GameAsk(text=the_ask(q) or q.stem)
    )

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
                steps=drawn(game_flow(as_flow(steps[i]).model_dump())) if steps else GameFlow(),
            )
        )

    card = GameCard(
        id=str(doc["_id"]),
        section=doc.get("section") or "",
        assessment_type=doc.get("assessment_type") or "",
        kind=kind_of(doc),
        scenario=place["scenario"],
        stage=place["stage"],
        objectives=objectives_of(objectives),
        difficulty=difficulty_of(objectives),
        requirements=list(resolution.answer_requirements) if resolution else [],
        icon=drawing.question,
        beat=place["beat"],
        question=(doc.get("prompt") or {}).get("question") or "",
        stem=place["stem"],
        pick_count=len(correct_indices(doc)),
        briefing=briefing,
        ask=ask,
        cast=cast,
        actions=actions,
        tools=tools,
        map=drawn(flow_of(doc, decomposition)),
    )

    correct = correct_indices(doc)
    misconceptions = (
        misconceptions_of(objectives, count, correct) if resolution else [""] * count
    )
    lines = (
        {"win": "", "fail": ""} if hold.is_disabled("story") else outcomes_of(doc, story)
    )
    played = {} if hold.is_disabled("playout") else _playouts(decomposition, count)
    outcomes = (
        [
            GameOutcome(
                index=o.index,
                verdict=o.verdict,
                impact=o.impact,
                consequence=o.consequence,
                misconception=misconceptions[o.index],
                reason=o.reason,
                gaps=list(o.gaps),
                supported_requirements=list(o.supported_requirements),
                beats=list(played[o.index].beats) if played else [],
                finding=played[o.index].finding if played else "",
                next_move=played[o.index].next_move if played else "",
            )
            for o in resolution.options
        ]
        if resolution
        else [
            GameOutcome(
                index=i,
                verdict="correct" if i in correct else "incorrect",
                impact="success" if i in correct else "failure",
                beats=list(played[i].beats) if played else [],
                finding=played[i].finding if played else "",
                next_move=played[i].next_move if played else "",
            )
            for i in range(count)
        ]
    )
    key = GameCardKey(
        correct=correct[0],
        correct_indices=correct,
        review=to_review(doc),
        outcomes=outcomes,
        rule=resolution.rule if resolution else "",
        answer_requirements=list(resolution.answer_requirements) if resolution else [],
        win=lines["win"],
        fail=lines["fail"],
        resolution_flow=drawn(game_flow(resolution.flow.model_dump())) if resolution else GameFlow(),
        analogy=_shown_payoff(decomposition, briefing),
        # Left out while the keywords step is switched off (`hold.DISABLED`); the stored
        # phrases stay on the decomposition record.
        highlights=[] if hold.is_disabled("highlights") else read_highlights(decomposition),
        explainer=_explainer(doc, case, explainer),
    )
    # Without a payoff, keywords or an explainer the key is dumped as before they existed,
    # so the documents of questions without them keep their input key (`key_of`).
    empty = {name for name in ("analogy", "highlights") if not getattr(key, name)}
    if not key.explainer.tests:
        empty.add("explainer")
    key_dump = key.model_dump(exclude=empty or None)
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
        # The guide is made from the key for the rounds that ask for it (`card_service.guided`).
        "public": card.model_dump(exclude={"guide"}),
        "key": key_dump,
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
    composed, _ = compose(
        doc, objectives, story, decomposition, catalog, links, case, explainer
    )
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
    composed, lacks = compose(
        doc, objectives, story, decomposition, catalog, links, case, explainer
    )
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

