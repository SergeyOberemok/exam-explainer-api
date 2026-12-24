"""The briefing (no model call): the question as the semantic parts a player reads
before answering, built in code from the stored decomposition.

Its own step, so a change to how the briefing is chosen is tried with a dry run
(`preview.py`, `scripts/run_pipeline.py --stages briefing --dry-run --show`, the
evaluation page) and applied with `POST /examination/briefing/backfill` (mode
`briefing`: briefing, compose) without asking the model for a decomposition again.
Bump `CODE_VERSION` when the rules below change: the input key is the decomposition and
the key-free question, so the backfill then rebuilds every briefing.

What it reads is `decompose.scenario_view` (no answer option and no entity only an
answer names), so it may be shown before answering; a part that gives an answer away
(`leaks.leak`) is dropped, and so is one that says again what an earlier part said
(`_repeats`). The ask, the question's own words, is always the last part. A goal that
is the exam task itself ("Choose a change to the evaluation", `is_task_goal`) and a
condition that only says how many answers to pick ("Exactly two changes must be
selected", `is_answer_count`) are never candidates: the ask already says both.

Which facts make it: the facts the question turns on keep their place, in this order:
the first problem, the first goal, every explicit condition of the question itself (an
observed state the answers compete over, such as a stop reason, is often recorded as
one), the second problem, with a scenario paragraph the current states the question
itself gives, a fact naming a value the question states (`stated_values`: a quoted name,
an identifier such as `max_tokens`, a flag, a number) that no other part names, then
the conditions only the scenario paragraph gives, and its context. A paragraph is shared by several
questions, so most of its conditions do not matter to this one; protected like the
others, they pushed out the deciding fact (a timestamp above the cached catalog, for
"replies must be under 150 words"). Where a fact comes from is read from its evidence,
which quotes the question word for word (`_from_stem`). Then the rest in reading order,
up to `FILL_PARTS` (one more when a condition is protected and one more for a second
problem, so they push out no current state); only protected facts take the briefing past that, up to `MAX_PARTS` with the
ask. A condition that copies one earlier fact has that fact
protected in its place, in its own words; otherwise it is checked for repeats against
what is shown in the end (a near-copy of a shown part gives way), never against a fact
that was left out. A stated value only a scenario event carries is shown through that
event, as a current state.

The question's background (`background.py`: how the components it names work, written
key-free by a model) follows as `background` parts, after the facts and before the
goal: they are always shown, outside `FILL_PARTS` and `MAX_PARTS`, so they never push
out a scenario fact; one that leaks or repeats a part shown is dropped. They enter the
input key only when there are some, so a question without a background keeps the key it
had before the step existed.

The question's analogy (`analogy.py`: an everyday situation mirroring the problem,
written key-free, stopping before any remedy) follows as one `analogy` part, after the
background and before the goal, under the same terms: outside the caps, dropped when it
leaks, in the input key only when there is one.
"""

import json
import re
from typing import NamedTuple

from claude_exam.api.content.leaks import answer_only, leak
from claude_exam.api.content.question_view import (
    KeyFreeQuestion,
    key_free,
    names_value,
    stated_values,
    the_ask,
)
from claude_exam.api.content.schemas import (
    Analogy,
    Background,
    DecompositionRecord,
    QuestionDecomposition,
    SemanticPart,
)
from claude_exam.api.content.source import scenario_view
from claude_exam.api.content.stored import read_analogy, read_background, read_decomposition
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.core.text import content_words, normalize
from claude_exam.api.pipeline.draft import DryCall, need
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step import Step, code_step, on_decomposition, on_record
from claude_exam.api.pipeline.step_key import step_key

# Bump when the rules change what is built from the same decomposition.
CODE_VERSION = "6"
# The ask included.
MAX_PARTS = 8
# Facts that are not protected fill the briefing up to this many (the ask not counted);
# only protected facts take it beyond, up to `MAX_PARTS`.
FILL_PARTS = 5

# A goal that is the exam task itself ("Choose a change to the evaluation", "A routing
# implementation is chosen", "Identify the two findings the review should flag"): it
# restates the ask, which is always shown, and pushes out a scenario fact. About 430
# of the bank's goals were of this kind (2026-12-19). Only wording about picking an
# answer counts: a state the scenario wants ("A cheaper model is selected for simple
# requests", "Identify fraudulent claims within 2 seconds") stays a goal.
_ANSWER_NOUN = (
    r"(?:changes?|designs?|fix(?:es)?|configurations?|approach(?:es)?|strateg(?:y|ies)|plans?"
    r"|ways?|mechanisms?|implementations?|handling|decisions?|actions?|controls?|corrections?"
    r"|options?|answers?|solutions?|methods?|choices?|statements?|findings?|steps?|commands?"
    r"|explanations?|diagnos[ie]s|tasks?|phases?|fault|origin)"
)
_TASK_GOAL = re.compile(
    # An imperative to pick: "Choose ...", "Decide what the team should do first".
    r"^\s*(?:choose|select|pick|decide|recommend)\b"
    # "Identify" / "determine" what to answer: a question word, or the answer it names
    # ("Identify the two accurate statements", "Identify the command she should run").
    r"|^\s*(?:identify|determine)\s+(?:which|what|where|how|whether|why|when)\b"
    rf"|^\s*(?:identify|determine)\s+the\s+(?:\w+\s+){{0,2}}?{_ANSWER_NOUN}\b"
    # A passive pick whose subject is an answer ("A hook design is chosen", "Two controls
    # are chosen to implement"), or a count of picks ("Two decisions chosen ...").
    rf"|^\s*(?:an?|the|one|two|three|four)?\s*(?:[\w-]+\s+){{0,3}}?{_ANSWER_NOUN}"
    r"(?:\s+[\w-]+){0,6}?\s+(?:(?:is|are)\s+)?(?:chosen|selected|picked)\b"
    r"|\btakes?\s+the\s+(?:right|correct|best)\s+action\b"
    r"|\bin\s+the\s+most\s+appropriate\s+way\b",
    re.IGNORECASE,
)
# A condition that only says how many answers to pick ("Exactly two changes must be
# selected"): it is the multi-select's instruction, not the scenario.
_ANSWER_COUNT = re.compile(
    r"\bexactly\s+(?:one|two|three|four|\d+)\b[^.]*\b(?:selected|chosen|picked)\b",
    re.IGNORECASE,
)


def is_task_goal(text: str) -> bool:
    """Whether a goal is the exam task (choosing an answer) rather than the state the
    scenario wants."""
    return bool(_TASK_GOAL.search(text))


def is_answer_count(text: str) -> bool:
    """Whether a condition only states how many answers the question asks for."""
    return bool(_ANSWER_COUNT.search(text))


def _mentioned(text: str, entities: list) -> list[str]:
    """The ids of the entities `text` names (by name or alias, as `names_entity`)."""
    normalized = normalize(text)
    return [
        e.id
        for e in entities
        if any(len(normalize(t)) >= 4 and normalize(t) in normalized for t in (e.name, *e.aliases))
    ]


def _words(text: str) -> set[str]:
    """The content words of `text`, a plural counted as its singular ("servers")."""
    return {
        w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in content_words(text)
    }


def _repeats(text: str, earlier: list[str], spread: bool = True) -> bool:
    """Whether `text` says again what the earlier parts said (the model often states
    the same fact as context, a current state and a symptom): against one earlier part,
    at least three of the content words of the shorter one, and three quarters of
    them, are in the other; against all of them together (a fact spread over the
    context and a current state), three quarters of its own words, at least three, were
    already shown (only with `spread`)."""
    a = _words(text)
    for one in earlier:
        b = _words(one)
        shared = len(a & b)
        if shared >= 3 and shared >= 0.75 * min(len(a), len(b)):
            return True
    if not spread:
        return False
    shown = set().union(*(_words(t) for t in earlier)) if earlier else set()
    shared = len(a & shown)
    return shared >= 3 and shared >= 0.75 * len(a)


def restates(text: str, earlier: list[str]) -> bool:
    """Whether a background fact says nothing new: three quarters of its own content
    words, at least three, are in one earlier text. Measured on the fact alone, unlike
    `_repeats`: a fact names the components a short stem or ask names, and adds how
    they work, so a short earlier text must not set the bar. Used by the background
    step's gate (`background.py`) and when its facts join the briefing."""
    a = _words(text)
    return any(len(a & _words(one)) >= max(3, 0.75 * len(a)) for one in earlier)


class _Fact:
    """One candidate part: its role, text, place in reading order, kind and evidence (the
    question's words it quotes, "" without any)."""

    def __init__(self, role: str, text: str, place: int, kind: str, evidence: str = "") -> None:
        self.role, self.text, self.place, self.kind = role, text.strip(), place, kind
        self.evidence = evidence or ""


def _from_stem(fact: _Fact, paragraph: str, stem: str) -> bool:
    """Whether the question itself gives the fact, not only the scenario paragraph
    before it: by where its evidence is quoted from, else (no quote, or one found in
    neither) by which of the two holds more of its words. Always true without a
    paragraph."""
    if not paragraph.strip():
        return True
    quote = normalize(fact.evidence)
    if quote:
        if quote in normalize(stem):
            return True
        if quote in normalize(paragraph):
            return False
    words = _words(fact.text)
    return len(words & _words(stem)) > len(words & _words(paragraph))


def _candidates(view: QuestionDecomposition) -> list[_Fact]:
    """The facts a briefing may show, in reading order: the context, the current state,
    the scenario's events (only as the carrier of a stated value), the symptoms, the
    consequences, the goals and the explicit conditions."""
    found: list[tuple[str, str, str, str]] = []
    if view.context.description.strip():
        found.append(("context", view.context.description, "context", ""))
    found += [("current_state", f.text, "current_state", f.evidence) for f in view.context.current_state]
    found += [
        ("current_state", e.name, "event", e.evidence)
        for e in sorted(
            (e for e in view.events if e.source_status == "explicit" and e.sequence is not None),
            key=lambda e: e.sequence,
        )
    ]
    found += [("problem", f.text, "problem", f.evidence) for f in view.problem.symptoms]
    found += [("consequence", f.text, "consequence", f.evidence) for f in view.problem.consequences]
    found += [
        ("goal", f.text, "goal", f.evidence) for f in view.context.desired_state if not is_task_goal(f.text)
    ]
    found += [
        ("constraint", c.description, "condition", c.evidence)
        for c in view.conditions
        if c.source_status == "explicit" and not is_answer_count(c.description)
    ]
    return [_Fact(role, text, i, kind, evidence) for i, (role, text, kind, evidence) in enumerate(found)]


class _Asked(NamedTuple):
    """The question a briefing is chosen for: what it asks and the values it states."""

    question: KeyFreeQuestion
    ask: str
    values: list[str]

    def from_stem(self, fact: _Fact) -> bool:
        return _from_stem(fact, self.question.paragraph, self.question.stem)

    def adds_value(self, text: str, earlier: list[str]) -> bool:
        """It names a stated value that none of `earlier` (and not the ask) names: then it
        is no repeat, whatever words it shares ("Job extracts fields from 18,000
        descriptions" after "A publisher extracts fields from descriptions")."""
        return any(
            names_value(text, v) and not any(names_value(t, v) for t in [self.ask, *earlier])
            for v in self.values
        )

    def uncovered(self, chosen: list[_Fact]) -> list[str]:
        """The stated values neither the ask nor a chosen fact names."""
        shown = [self.ask, *(f.text for f in chosen)]
        return [v for v in self.values if not any(names_value(t, v) for t in shown)]


class _Found(NamedTuple):
    """The facts that say something new, in reading order, and those with a claim to a place."""

    kept: list[_Fact]
    # Earlier facts a condition copies: they are protected in its place, in their words.
    promoted: list[_Fact]
    # The same for a condition only the scenario paragraph gives.
    promoted_aside: list[_Fact]
    # The problems in reading order; one that copies an earlier fact stands as that fact.
    problems: list[_Fact]

    @property
    def conditions(self) -> list[_Fact]:
        return [f for f in self.kept if f.kind == "condition"]


def _without_repeats(facts: list[_Fact], asked: _Asked) -> _Found:
    """`facts` without the events and without what repeats an earlier one."""
    found = _Found([], [], [], [])
    for fact in facts:
        if fact.kind == "event":
            continue
        earlier = [k.text for k in found.kept]
        if asked.adds_value(fact.text, earlier):
            found.kept.append(fact)
            if fact.kind == "problem":
                found.problems.append(fact)
            continue
        # A condition is protected: unless it is a copy of one earlier fact (which is
        # then protected instead), it is checked against what is finally shown, not
        # against an earlier fact that may give way (below).
        if fact.kind == "condition":
            if _repeats(fact.text, [asked.ask], spread=False):
                continue
            copied = next((k for k in found.kept if _repeats(fact.text, [k.text], spread=False)), None)
            if copied is None:
                found.kept.append(fact)
            else:
                (found.promoted if asked.from_stem(fact) else found.promoted_aside).append(copied)
            continue
        if fact.kind == "problem":
            copied = next((k for k in found.kept if _repeats(fact.text, [k.text], spread=False)), None)
            if copied is not None and copied.kind == "current_state":
                found.problems.append(copied)
        # A goal names what the earlier parts are about, so only a near-copy drops it;
        # one that restates the ask ("Choose the best way to fix this") says nothing.
        if not _repeats(fact.text, earlier, spread=fact.role != "goal") and not _repeats(
            fact.text, [asked.ask], spread=False
        ):
            found.kept.append(fact)
            if fact.kind == "problem":
                found.problems.append(fact)
    return found


def _protected(found: _Found, asked: _Asked) -> tuple[list[_Fact], list[_Fact]]:
    """The facts that keep their place, the most important first (the module doc gives the
    order), and the first of them: those the question itself gives, not only its paragraph."""
    conditions = found.conditions
    protected: list[_Fact] = []

    def protect(some: list[_Fact]) -> None:
        protected.extend(f for f in dict.fromkeys(some) if f not in protected)

    protect(found.problems[:1])
    protect([f for f in found.kept if f.kind == "goal"][:1])
    protect([f for f in conditions if asked.from_stem(f)])
    protect(found.promoted)
    protect(found.problems[:2])
    if asked.question.paragraph.strip():
        protect([f for f in found.kept if f.kind == "current_state" and asked.from_stem(f)])
    for value in asked.uncovered(protected):
        if value not in asked.uncovered(protected):
            continue
        carrier = next((f for f in found.kept if f not in protected and names_value(f.text, value)), None)
        if carrier:
            protected.append(carrier)

    # What only the paragraph demands comes after everything the question itself says.
    core = list(protected)
    protect(conditions)
    protect(found.promoted_aside)
    if asked.question.paragraph.strip():
        protect([f for f in found.kept if f.kind == "context"])
    return protected, core


def _show_values(
    chosen: list[_Fact], facts: list[_Fact], core: list[_Fact], room: int, asked: _Asked
) -> None:
    """A stated value only an event carries ("Response ends at max_tokens") is shown
    through that event, in the place of the last part the question itself does not protect."""
    for value in asked.uncovered(chosen):
        if value not in asked.uncovered(chosen):
            continue
        event = next(
            (
                f
                for f in facts
                if f.kind == "event"
                and names_value(f.text, value)
                and not _repeats(f.text, [c.text for c in chosen])
            ),
            None,
        )
        if event is None:
            continue
        if len(chosen) >= room:
            spare = [c for c in chosen if c not in core]
            if not spare:
                continue
            chosen.remove(max(spare, key=lambda c: c.place))
        chosen.append(event)


def _drop_copies(chosen: list[_Fact], kept: list[_Fact], room: int, asked: _Asked) -> list[_Fact]:
    """Drops each chosen condition that is a near-copy of another part shown (it says
    nothing new) and gives its place to the next fact in reading order; the dropped ones."""
    said: list[_Fact] = []
    for fact in [c for c in chosen if c.kind == "condition"]:
        others = [c.text for c in chosen if c is not fact]
        if _repeats(fact.text, others, spread=False) and not asked.adds_value(fact.text, others):
            chosen.remove(fact)
            said.append(fact)
    # Their places go to the next facts in reading order.
    for fact in kept:
        if len(chosen) >= room or not said:
            break
        if fact not in chosen and fact not in said and fact.kind != "condition":
            chosen.append(fact)
    return said


def _select(
    decomposition: QuestionDecomposition, question: KeyFreeQuestion
) -> tuple[list[_Fact], str, list[str], list[_Fact]]:
    """The chosen facts (in reading order), the ask, the stated values and the explicit
    conditions of the question itself that were left out (not dropped as a repeat)."""
    # What an answer names (as the decomposition gate): a part that names the model's
    # own word for something is still the scenario.
    terms = answer_only(question, decomposition).narrow()
    view = scenario_view(decomposition, question)
    facts = [f for f in _candidates(view) if f.text and not leak(f.text, terms)]
    asked = _Asked(question, the_ask(question) or question.stem, stated_values(question))
    found = _without_repeats(facts, asked)
    protected, core = _protected(found, asked)
    # A condition is one fact more than the usual fill (it is often the observation the
    # answers compete over), so it does not push out the current state. The second problem
    # is one more, for the same reason.
    extra = bool(found.conditions or found.promoted or found.promoted_aside) + (
        len(dict.fromkeys(found.problems)) > 1
    )
    room = min(MAX_PARTS - 1, max(FILL_PARTS + extra, len(protected)))
    chosen = protected[:room]
    for fact in found.kept:
        if len(chosen) >= room:
            break
        if fact not in chosen:
            chosen.append(fact)
    _show_values(chosen, facts, core, room, asked)
    said = _drop_copies(chosen, found.kept, room, asked)
    chosen.sort(key=lambda f: f.place)
    left_out = [f for f in found.conditions if asked.from_stem(f) and f not in chosen and f not in said]
    return chosen, asked.ask, asked.values, left_out


def _analogy_part(
    analogy: Analogy | None,
    decomposition: QuestionDecomposition,
    question: KeyFreeQuestion,
) -> list[SemanticPart]:
    """The analogy as a briefing part ([] without one, or when it leaks: the wide set,
    as its gate); its entities are the ones its mapping names."""
    if analogy is None or not analogy.setup.strip():
        return []
    text = analogy.setup.strip()
    if leak(text, answer_only(question, decomposition)):
        return []
    ids = {e.id for e in scenario_view(decomposition, question).entities}
    named: list[str] = []
    for link in analogy.mapping:
        if link.entity_id in ids and link.entity_id not in named:
            named.append(link.entity_id)
    return [SemanticPart(role="analogy", text=text, entity_ids=named)]


def _background_parts(
    background: Background | None,
    decomposition: QuestionDecomposition,
    question: KeyFreeQuestion,
    shown: list[str],
) -> list[SemanticPart]:
    """The background facts a briefing shows after `shown` (the chosen facts and the
    ask): one that leaks (the wide set, as the background's gate) or repeats a part
    shown is dropped."""
    if background is None:
        return []
    view = scenario_view(decomposition, question)
    ids = {e.id for e in view.entities}
    terms = answer_only(question, decomposition)
    parts: list[SemanticPart] = []
    for fact in background.facts:
        text = fact.text.strip()
        if not text or leak(text, terms) or restates(text, shown):
            continue
        named = [i for i in fact.entity_ids if i in ids]
        named += [i for i in _mentioned(text, view.entities) if i not in named]
        parts.append(SemanticPart(role="background", text=text, entity_ids=named))
        shown = [*shown, text]
    return parts


def parts_from(
    decomposition: QuestionDecomposition,
    question: KeyFreeQuestion,
    background: Background | None = None,
    analogy: Analogy | None = None,
) -> list[SemanticPart]:
    """The briefing: the chosen facts (see the module doc) as semantic parts, each with
    the ids of the entities its text names, the background and the analogy before the
    goals, then the ask."""
    view = scenario_view(decomposition, question)
    chosen, ask, _, _ = _select(decomposition, question)
    facts = [
        SemanticPart(role=f.role, text=f.text, entity_ids=_mentioned(f.text, view.entities)) for f in chosen
    ]
    extra = _background_parts(background, decomposition, question, [ask, *(f.text for f in chosen)])
    extra += _analogy_part(analogy, decomposition, question)
    goals = next((i for i, p in enumerate(facts) if p.role == "goal"), len(facts))
    parts = [*facts[:goals], *extra, *facts[goals:]]
    parts.append(SemanticPart(role="ask", text=ask, entity_ids=_mentioned(ask, view.entities)))
    return parts


def briefing_warnings(decomposition: QuestionDecomposition, question: KeyFreeQuestion) -> list[str]:
    """Soft checks (the dry run, `pipeline_report.py`): a stated value or an explicit
    condition the briefing does not show."""
    chosen, ask, values, left_out = _select(decomposition, question)
    shown = [ask, *(f.text for f in chosen)]
    warnings = [
        f"briefing does not state {v!r}, which the question does"
        for v in values
        if not any(names_value(t, v) for t in shown)
    ]
    warnings += [f"briefing leaves out the condition {f.text!r}" for f in left_out]
    return warnings


def input_key(
    doc: dict,
    decomposition: QuestionDecomposition,
    background: Background | None = None,
    analogy: Analogy | None = None,
) -> str:
    """The input key of the briefing built from `decomposition` (`step_key.py`): the
    decomposition and the key-free question it is checked against, the background when
    it has facts and the analogy when it has a setup (without them, the key is the one
    from before those steps)."""
    q = key_free(doc)
    extra = (
        [json.dumps(background.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)]
        if background is not None and background.facts
        else []
    )
    if analogy is not None and analogy.setup.strip():
        extra.append(
            "analogy:" + json.dumps(analogy.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        )
    return step_key(
        CODE_VERSION,
        json.dumps(decomposition.model_dump(mode="json"), sort_keys=True, ensure_ascii=False),
        q.paragraph,
        q.stem,
        *q.answers,
        *extra,
    )


async def briefing_and_store(store: DecompositionRepository, doc: dict) -> DecompositionRecord:
    """Write the briefing of a decomposed question (404 without a current
    decomposition), conditional on the record not having been rewritten meanwhile."""
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    background = read_background(record)
    analogy = read_analogy(record)
    stored = await store.set_if_unchanged(
        record,
        {
            "parts": [p.model_dump() for p in parts_from(decomposition, key_free(doc), background, analogy)],
            "briefing_input_key": input_key(doc, decomposition, background, analogy),
        },
        conflict="decomposition changed while the briefing was built; retry",
    )
    return DecompositionRecord(**stored)


async def _dry(c: DryCall):
    need(c.result.decomposition, "a decomposition")
    c.result.parts = parts_from(c.result.decomposition, c.q, c.result.background, c.result.analogy)
    c.warnings.extend(briefing_warnings(c.result.decomposition, c.q))
    return


STEP = Step(
    "briefing",
    "decomposition",
    "briefing_input_key",
    result=on_record("parts"),
    expected=on_decomposition(
        lambda doc, r, found: input_key(
            doc,
            found,
            read_background(r.decomposition),
            read_analogy(r.decomposition),
        )
    ),
    run=code_step(briefing_and_store),
    needs="decompose",
    dry=_dry,
)
