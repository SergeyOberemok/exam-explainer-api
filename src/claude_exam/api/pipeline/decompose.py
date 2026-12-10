"""Question decomposition (a model call): stage 1 of
`docs/question_decomposition_decision_flow_spec.md`.

The model reads the ORIGINAL question and its answers, and nothing of the answer key
(no correct letter, feedback or explanation), and writes what the question means:
entities with their roles, events, relationships, the problem (symptoms, causes,
consequences), conditions, goals, the question's intent, and what each answer proposes,
without judging it. Because it never saw the key, everything here may be shown before the
player answers: `flow.py` builds the pre-answer flow from it, and its semantic parts
(`parts_from`) and visual entities (`entities.derive_entities`) are built from it in
code and stored with it. The model reads the question through `KeyFreeQuestion`
(`question_view.py`), which has no field for the key.

A reply must pass `decomposition_errors` before it is stored. These are the spec's
validation checklist, made into code: ids are unique and every reference resolves, every
`explicit` item quotes its evidence from the question word for word, no number appears
that the question does not have, and there is one answer option per answer. A failing
reply is sent back with its faults (`llm.ask.ask_validated`). Before the gate,
`drop_leaking_inferred` removes the scenario facts the model only inferred that give an
answer away (an explicit one quotes the question, so it is still refused): a model that
knows the fix tends to write it into an inferred desired state, and that item is not
needed.

Stored in `question_decomposition` (`semantic`, `parts`, `entities`, `semantic_ica`,
`text_hash`, `input_key`), one record per question. Writing it clears what was built
on the previous one (icons, flow, resolution).
"""

import logging

from pydantic import ValidationError

from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.entities import derive_entities
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.exam_terms import lost_numbers
from claude_exam.api.pipeline.leaks import (
    answer_only,
    answer_only_entities,
    leak,
    leak_errors,
    names_entity,
)
from claude_exam.api.pipeline.question_view import (
    KeyFreeQuestion,
    as_view,
    key_free,
    the_ask,
)
from claude_exam.api.pipeline.records import DecompositionRepository, matches
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.api.schemas.decomposition import (
    DecompositionRecord,
    QuestionDecomposition,
    SemanticPart,
)
from claude_exam.api.text import content_words, normalize

logger = logging.getLogger(__name__)

# Bump when the gates or the parsing change what is stored from the same reply (the
# prompts themselves are in the input keys, `step_key.py`), AND when `parts_from` or
# `entities.derive_entities` change: the parts and entities are built in code when the
# decomposition is stored, so no key of their own covers how they are built. Bumping it
# asks the model for every decomposition again. The flow and resolution's code versions
# live in `flow.py`.
CODE_VERSION = "3"
MAX_ATTEMPTS = 3
# A question is a short scenario; more means the model is listing nouns.
MAX_ENTITIES = 12
_SYSTEM_MESSAGE = """\
You are a question decomposition engine for an exam about Claude Code, the Claude Agent \
SDK, the Claude API, MCP, prompt engineering, tool use, context management and agent \
design. You convert one multiple-choice question into a structured scenario model that \
an app turns into icons, plain sentences and a flow diagram for a learner.

You are NOT told which answer is correct, and you must not try to decide it. The \
answers are candidates, not facts: describe what each one proposes, never whether it \
works.

HOW TO WORK
1. Read the whole question before extracting anything.
2. Identify the question's actual task (what the reader must choose, explain or \
identify), not just its subject. A question may describe false positives but ask for \
an architecture: the task is the architecture.
3. Entities: who and what takes part, each with one type:
   - actor: person, role, team or autonomous agent that performs an action
   - system: software or service that performs operations
   - object: item created, changed, inspected or acted upon
   - knowledge_source: rules or information used to judge (guidelines, policy, spec)
   - artifact: produced or consumed information (report, comment, finding)
   - external_service: a separate service or integration
   - concept: an important abstract idea (confidence, ambiguity)
   Do not make an actor of every noun: guidelines are a knowledge_source. The name is \
the short noun a diagram box shows (1 to 4 words, Title Case: "Developer", "Project \
Skill", "Refund Policy"), never a description ("Developer with stale behavior"). Put \
exact identifiers the text uses for it (paths, tool, command and setting names, \
other wordings) in aliases, copied exactly; keep a product or mode name as the name \
when the question is about it (Claude Code, plan mode). At most {{MAX_ENTITIES}} \
entities; include the things the answer options rely on.
4. Events: meaningful actions or state changes that happen NOW, named as verb phrases \
("Analyze pull request"), with who does them and on what, each with its place in the \
order (sequence 1, 2, ...). What should happen but does not yet (a step the question \
wants, such as routing to a human) is no event: it belongs in desired_state and goals.
5. Relationships connect entities, events and conditions by id. Use "causes" only when \
the question states or clearly establishes causality; otherwise "leads_to" or \
"associated_with" with source_status "inferred".
6. Keep separate: current_state (what happens now), the problem (symptoms = observable \
bad behavior; root_causes = why, if stated or inferable; consequences = the impact), \
and desired_state (what should happen). Do not take the first symptom for the root \
cause. Do not put a proposed solution into the current state. root_causes lists only \
causes the question STATES (explicit). When finding the cause is part of what the \
question asks, the answer options compete over it: leave root_causes empty and \
record the open cause in ambiguities_and_unknowns. Never use what you know about \
these products to fill in a cause, a check or a condition the question leaves open.
   Say each fact ONCE; the app shows these fields one after another as the learner's \
briefing, so a repeat reads as noise. Once never means leaving a fact out: every bad \
behavior or unknown the question states is still recorded (as a symptom), and every \
field is present:
   - context.description is the background in one sentence: who works with what, in \
which setting. It does not restate the request, the problem, the unknowns or the tools \
that current_state or the symptoms already give.
   - Group related facts into one: the tools and integrations an agent has are one \
current_state ("Agent has file, search and shell tools plus a ticketing MCP server"); \
several unknowns or failures the question lists together are one symptom ("Owners, \
schemas and retention rules of the tables are unknown"). Usually two or three \
current_state facts and one or two symptoms are enough; the request that starts the \
scenario is a current_state.
   - A fact goes into exactly one of current_state, problem.symptoms and conditions. \
Something nobody knows yet is a symptom (or a condition, when it limits what can be \
done), not also a current_state.
   - desired_state: first the outcome the scenario wants ("Comprehensive test coverage \
of the billing module"), not the choice the reader must make. Only when the question's \
last sentence uses a vague word for what is chosen ("Which approach fits best?") and \
an earlier sentence names it ("choose a task decomposition strategy"), add one more \
fact naming that choice in the question's words, without describing what a good \
choice would be. A last sentence that already says it ("What is the most effective way \
to fix this?") needs none.
7. Conditions: rules, criteria, constraints and uncertainty that change what happens. \
Never invent a threshold, number, owner or rule.
8. answer_options: one per answer, same order (A is index 0): the mechanism it \
proposes in a short neutral phrase, and the ids of the entities it relies on.
9. The answer options are proposals, not part of the scenario. context, current and \
desired state, problem, events, relationships, conditions and goals describe only \
what the SCENARIO and QUESTION say: nothing an answer proposes (a separate instance, \
a score, a new step, a setting) appears there. The answers feed only answer_options \
and the entities those rely on.
10. Record anything important the question leaves open in ambiguities_and_unknowns.

SOURCE STATUS - every entity, event, condition and fact says where it comes from:
- "explicit": directly stated. Then "evidence" MUST be a phrase copied word for word \
(3 to 15 words; no paraphrase) from the SCENARIO or QUESTION - for an entity an \
answer option relies on, from that ANSWER OPTION.
- "inferred": a reasonable interpretation needed to connect the scenario. evidence "".
- "unknown": cannot be determined from the question. evidence "".
Never present an inference as explicit.

IDS - entities e1, e2...; events ev1, ev2...; conditions c1, c2... Unique, and every \
reference (actor_id, target_id, input_ids, output_ids, source_id, target_id, \
affected_entities, entity_ids) must be an id that exists. Use null for an unknown \
actor_id, target_id or sequence, and [] for empty lists.

STYLE - short, concrete labels a diagram can show (at most about 8 words). Numbers \
only as the question gives them. Be compact: a few items per list, only what explains \
the question.

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, every field \
present ([] for an empty list), no markdown fences, no prose:
{{SKELETON}}\
"""


def _build_system_message() -> str:
    return _SYSTEM_MESSAGE.replace("{{MAX_ENTITIES}}", str(MAX_ENTITIES)).replace(
        "{{SKELETON}}", schema_skeleton(QuestionDecomposition)
    )


def source_parts(question: KeyFreeQuestion | dict) -> tuple[str, str, list[str]]:
    """The scenario paragraph, the question itself and the answers, cleaned (from the
    key-free view, so a record passed here is reduced to one first)."""
    q = as_view(question)
    return q.paragraph, q.stem, list(q.answers)


def _build_user_message(q: KeyFreeQuestion) -> str:
    paragraph, stem, answers = source_parts(q)
    parts = [f"Section: {q.section}"]
    if paragraph:
        shared = q.shared
        note = (
            " (background shared by several questions: take from it only what this "
            "question needs)"
            if shared
            else ""
        )
        parts.append(f"SCENARIO{note}:\n{paragraph}")
    choices = "\n".join(f"  {chr(65 + i)}. {a}" for i, a in enumerate(answers))
    parts += [
        f"QUESTION:\n{stem}",
        f"ANSWER OPTIONS (candidates, not facts - do not judge them):\n{choices}",
    ]
    return "\n\n".join(parts)


def _texts(decomposition: QuestionDecomposition) -> list[str]:
    """Every free-text field of a decomposition, for the number check."""
    d = decomposition
    facts = [
        *d.context.current_state,
        *d.context.desired_state,
        *d.problem.symptoms,
        *d.problem.root_causes,
        *d.problem.consequences,
        *d.goals_and_requirements.business_goals,
        *d.goals_and_requirements.behavioral_requirements,
        *d.goals_and_requirements.quality_requirements,
        *d.goals_and_requirements.constraints,
    ]
    return [
        d.question_summary,
        d.context.description,
        d.question_intent.question_task,
        d.question_intent.target_of_question,
        *d.question_intent.success_criteria,
        *(f.text for f in facts),
        *(e.name for e in d.entities),
        *(e.description for e in d.entities),
        *(e.name for e in d.events),
        *(c.description for c in d.conditions),
        *(o.mechanism for o in d.answer_options),
        *d.ambiguities_and_unknowns,
    ]


def invented_numbers(source: str, texts: list[str]) -> list[str]:
    """Numbers in `texts` that `source` does not contain."""
    return lost_numbers("\n".join(texts), source)


def decomposition_errors(doc: dict, parsed: dict) -> list[str]:
    """What makes a reply unusable, as sentences the model can act on (empty when it
    passes). See the module doc for the rules."""
    try:
        d = QuestionDecomposition.model_validate(parsed)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8]
        ]
    paragraph, stem, answers = source_parts(doc)
    source = "\n".join([paragraph, stem, *answers])
    haystack = normalize(source)
    errors: list[str] = []

    ids: dict[str, str] = {}
    for kind, items in (("entity", d.entities), ("event", d.events), ("condition", d.conditions)):
        for item in items:
            if item.id in ids:
                errors.append(f"id {item.id!r} is used twice ({ids[item.id]} and {kind})")
            ids[item.id] = kind
    entity_ids = {e.id for e in d.entities}

    def check_refs(where: str, refs: list[str | None], allowed: set[str]) -> None:
        missing = [r for r in refs if r and r not in allowed]
        if missing:
            errors.append(f"{where} refers to ids that do not exist: {', '.join(missing)}")

    for event in d.events:
        check_refs(
            f"event {event.id}",
            [event.actor_id, event.target_id, *event.input_ids, *event.output_ids],
            entity_ids,
        )
    for relationship in d.relationships:
        check_refs(
            f"relationship {relationship.source_id} {relationship.type}",
            [relationship.source_id, relationship.target_id],
            set(ids),
        )
    check_refs("problem.affected_entities", d.problem.affected_entities, entity_ids)
    for option in d.answer_options:
        check_refs(f"answer option {option.index}", option.entity_ids, entity_ids)

    if len(d.entities) > MAX_ENTITIES:
        errors.append(f"at most {MAX_ENTITIES} entities, got {len(d.entities)}")
    if sorted(o.index for o in d.answer_options) != list(range(len(answers))):
        errors.append(
            f"answer_options must have exactly one item per answer, with index 0 to "
            f"{len(answers) - 1}"
        )
    if not d.question_intent.question_task.strip():
        errors.append("question_intent.question_task must say what the question asks")

    # Only an entity may rest on an answer option; everything else describes the
    # scenario, and an answer's mechanism there would show it as a given fact.
    scenario = normalize("\n".join([paragraph, stem]))

    def check_evidence(where: str, status: str, evidence: str, entity: bool = False) -> None:
        if status != "explicit":
            return
        quote = normalize(evidence)
        if len(quote) < 3 or quote not in haystack:
            errors.append(
                f"{where} is explicit, so its evidence must be a phrase copied word for "
                f"word from the question (got {evidence!r}); copy it exactly or mark it "
                "inferred"
            )
        elif not entity and quote not in scenario:
            errors.append(
                f"{where} quotes an answer option ({evidence!r}): what the answers propose "
                "is not part of the scenario. Remove it, or describe only what the "
                "SCENARIO and QUESTION say"
            )

    for entity in d.entities:
        check_evidence(f"entity {entity.id}", entity.source_status, entity.evidence, entity=True)
    for event in d.events:
        check_evidence(f"event {event.id}", event.source_status, event.evidence)
    for condition in d.conditions:
        check_evidence(f"condition {condition.id}", condition.source_status, condition.evidence)
    groups = {
        "current_state": d.context.current_state,
        "desired_state": d.context.desired_state,
        "symptoms": d.problem.symptoms,
        "root_causes": d.problem.root_causes,
        "consequences": d.problem.consequences,
        "business_goals": d.goals_and_requirements.business_goals,
        "behavioral_requirements": d.goals_and_requirements.behavioral_requirements,
        "quality_requirements": d.goals_and_requirements.quality_requirements,
        "constraints": d.goals_and_requirements.constraints,
    }
    for name, facts in groups.items():
        for i, fact in enumerate(facts):
            check_evidence(f"{name}[{i}]", fact.source_status, fact.evidence)
    # An inferred cause is usually the answer, worked out from what the model knows: it
    # would show before answering what the question asks the player to find.
    for i, cause in enumerate(d.problem.root_causes):
        if cause.source_status != "explicit":
            errors.append(
                f"root_causes[{i}] is {cause.source_status}: list only causes the "
                "question states; an open cause belongs in ambiguities_and_unknowns"
            )

    # The scenario may not name what only an answer proposes, whatever its source
    # status: an inferred desired state "use a separate review instance" is the answer.
    # (`drop_leaking_inferred` removes such inferred facts before this gate runs.)
    # (Only entities an answer names: one no text names at all is the model's own word.)
    terms = answer_only(doc, d).narrow()
    scenario_texts = [
        ("context.description", d.context.description),
        *((f"{name}[{i}]", fact.text) for name, facts in groups.items() for i, fact in enumerate(facts)),
        *((f"event {e.id}", e.name) for e in d.events),
        *((f"condition {c.id}", c.description) for c in d.conditions),
    ]
    errors += leak_errors(
        scenario_texts,
        terms,
        "what the answers propose is not part of the scenario. Describe only what the "
        "SCENARIO and QUESTION say",
    )

    numbers = invented_numbers(source, _texts(d))
    if numbers:
        errors.append(
            f"these numbers are not in the question; remove them: {', '.join(numbers)}"
        )
    return errors


# The fact lists `drop_leaking_inferred` may thin out, as (object, field) paths in the
# reply. Not root causes: an inferred one is refused outright (`decomposition_errors`).
_DROPPABLE_FACTS = (
    ("context", "current_state"),
    ("context", "desired_state"),
    ("problem", "symptoms"),
    ("problem", "consequences"),
    ("goals_and_requirements", "business_goals"),
    ("goals_and_requirements", "behavioral_requirements"),
    ("goals_and_requirements", "quality_requirements"),
    ("goals_and_requirements", "constraints"),
)


def drop_leaking_inferred(doc: dict, parsed: dict) -> dict:
    """The reply without the inferred (not `explicit`) facts that give an answer away
    (`leaks.leak`, the narrow terms the gate uses), as `parts_from` drops a leaking part.
    A reply that does not validate is returned as it is, for the gate to name its faults.
    Pure: a reply with nothing to drop comes back unchanged, so what is stored from an
    accepted reply is the same as before this repair existed."""
    try:
        d = QuestionDecomposition.model_validate(parsed)
    except ValidationError:
        return parsed
    terms = answer_only(doc, d).narrow()
    for group, field in _DROPPABLE_FACTS:
        holder = parsed.get(group)
        facts = holder.get(field) if isinstance(holder, dict) else None
        if not isinstance(facts, list):
            continue
        kept = []
        for fact in facts:
            if (
                isinstance(fact, dict)
                and fact.get("source_status") != "explicit"
                and leak(str(fact.get("text") or ""), terms)
            ):
                logger.info("dropped inferred %s.%s %r: it gives an answer away", group, field, fact.get("text"))
                continue
            kept.append(fact)
        if len(kept) != len(facts):
            holder[field] = kept
    return parsed


def messages(q: KeyFreeQuestion) -> tuple[str, str]:
    """The (system, user) messages that decompose the question; 422 without answers."""
    if not q.answers:
        raise NotProcessable("question has no answers to decompose")
    return _build_system_message(), _build_user_message(q)


def input_key(doc: dict) -> str | None:
    """The input key of the decomposition of `doc` (`step_key.py`)."""
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(key_free(doc))))


async def decompose_item(
    llm: InterrogationService,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[QuestionDecomposition, CallMeta]:
    """Decompose one examination document (needs `prompt.question` and `prompt.answers`;
    the key is never read). 422 for a question without answers, 502 when the last reply
    still fails `decomposition_errors`."""
    system, user = messages(key_free(doc))
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what="decomposition",
        validate=lambda parsed: decomposition_errors(doc, parsed),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=QuestionDecomposition,
        label=doc.get("_id"),
        transform=lambda parsed: drop_leaking_inferred(doc, parsed),
    )
    return QuestionDecomposition.model_validate(parsed), meta


def scenario_view(
    decomposition: QuestionDecomposition, doc: KeyFreeQuestion | dict
) -> QuestionDecomposition:
    """The decomposition as the pre-answer flow may use it: without the answer options,
    the entities only they name (and the references to those), and the open questions
    and success criteria that name such an entity."""
    only = answer_only_entities(decomposition, doc)
    gone = {e.id for e in only}
    view = decomposition.model_copy(deep=True)
    view.answer_options = []
    view.entities = [e for e in view.entities if e.id not in gone]
    for event in view.events:
        event.actor_id = None if event.actor_id in gone else event.actor_id
        event.target_id = None if event.target_id in gone else event.target_id
        event.input_ids = [i for i in event.input_ids if i not in gone]
        event.output_ids = [i for i in event.output_ids if i not in gone]
    view.relationships = [
        r for r in view.relationships if r.source_id not in gone and r.target_id not in gone
    ]
    view.problem.affected_entities = [i for i in view.problem.affected_entities if i not in gone]
    view.ambiguities_and_unknowns = [
        a for a in view.ambiguities_and_unknowns if not names_entity(a, only)
    ]
    view.question_intent.success_criteria = [
        s for s in view.question_intent.success_criteria if not names_entity(s, only)
    ]
    return view


MAX_PARTS = 6


def _mentioned(text: str, entities: list) -> list[str]:
    """The ids of the entities `text` names (by name or alias, as `names_entity`)."""
    normalized = normalize(text)
    return [
        e.id
        for e in entities
        if any(len(normalize(t)) >= 4 and normalize(t) in normalized for t in (e.name, *e.aliases))
    ]


def parts_from(decomposition: QuestionDecomposition, question: KeyFreeQuestion) -> list[SemanticPart]:
    """The question as semantic parts, built in code from what may be shown before
    answering (`scenario_view`: no answer option and no entity only an answer names):
    the context, the current state, the symptoms, the consequences, the goals and the
    explicit conditions, in that order, then the question's own ask, word for word, as
    the last part. Each part names the ids of the entities its text mentions. A part
    that gives an answer away (`leaks.leak`) is dropped: built in code, it cannot be
    sent back, and so is one that repeats an earlier part (`_repeats`). At most
    `MAX_PARTS`: the ask always stays, the rest is cut from the end, except that the
    first goal is kept (it is what the ask usually refers to)."""
    view = scenario_view(decomposition, question)
    # What an answer names (as the decomposition gate): a part that names the model's
    # own word for something is still the scenario.
    terms = answer_only(question, decomposition).narrow()
    found: list[tuple[str, str]] = []
    if view.context.description.strip():
        found.append(("context", view.context.description))
    found += [("current_state", f.text) for f in view.context.current_state]
    found += [("problem", f.text) for f in view.problem.symptoms]
    found += [("consequence", f.text) for f in view.problem.consequences]
    found += [("goal", f.text) for f in view.context.desired_state]
    found += [
        ("constraint", c.description) for c in view.conditions if c.source_status == "explicit"
    ]
    ask = the_ask(question) or question.stem
    kept: list[tuple[str, str]] = []
    for role, text in found:
        text = text.strip()
        # A goal names what the earlier parts are about, so only a near-copy drops it;
        # one that restates the ask ("Choose the best way to fix this") says nothing.
        if (
            text
            and not leak(text, terms)
            and not _repeats(text, [t for _, t in kept], spread=role != "goal")
            and not _repeats(text, [ask], spread=False)
        ):
            kept.append((role, text))
    # When there are too many parts the cut is from the end, but the first problem (what
    # the question turns on) and the first goal (what the ask often points back at:
    # "Which design achieves this?") keep their place: they take the place of the last
    # other parts before them, and the order stays that of `found`.
    room = MAX_PARTS - 1
    must = [p for p in (next((p for p in kept if p[0] == r), None) for r in ("problem", "goal")) if p]
    chosen = list(must)
    for p in kept:
        if len(chosen) >= room:
            break
        if p not in chosen:
            chosen.append(p)
    chosen.sort(key=kept.index)
    parts = [
        SemanticPart(role=role, text=text, entity_ids=_mentioned(text, view.entities))
        for role, text in chosen
    ]
    parts.append(SemanticPart(role="ask", text=ask, entity_ids=_mentioned(ask, view.entities)))
    return parts


def _words(text: str) -> set[str]:
    """The content words of `text`, a plural counted as its singular ("servers")."""
    return {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in content_words(text)}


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


def has_flow(record: dict | None) -> bool:
    """Whether the record holds a flow. Writing a decomposition clears its flow, so a
    stored flow is always one of the stored decomposition."""
    return bool(record) and record.get("flow") is not None


def has_resolution(record: dict | None) -> bool:
    """Whether the record holds a resolution (one of its flow: writing a flow clears it)."""
    return bool(record) and record.get("resolution") is not None


# What a record holds of a play-out (`playout.py`) once the resolution it continues is
# gone: written with every decomposition, flow and resolution.
NO_PLAYOUT: dict = {"playout": None, "playout_ica": None, "playout_input_key": None}
# What a record holds of the answer steps (`option_flows.py`) once the decomposition
# they were drawn from is gone: written with every decomposition (only).
NO_OPTION_FLOWS: dict = {
    "option_flows": None,
    "option_flows_ica": None,
    "option_flows_input_key": None,
}


async def store_decomposition(
    store: DecompositionRepository,
    doc: dict,
    decomposition: QuestionDecomposition,
    meta: CallMeta,
) -> DecompositionRecord:
    """Upsert the decomposition of one question with its parts and entities (built
    from it in code); the icons, flow, answer steps, resolution and play-out of an earlier decomposition go
    with it (they reference its ids)."""
    q = key_free(doc)
    stored = await store.upsert(
        str(doc["_id"]),
        {
            "text_hash": text_hash(doc),
            "semantic": decomposition.model_dump(),
            "semantic_ica": meta.model_dump(),
            "parts": [p.model_dump() for p in parts_from(decomposition, q)],
            "entities": derive_entities(decomposition, q).model_dump(),
            "icons": None,
            "icons_ica": None,
            "icons_input_key": None,
            "input_key": input_key(doc),
            "flow": None,
            "flow_ica": None,
            "flow_input_key": None,
            "resolution": None,
            "resolution_ica": None,
            "resolution_input_key": None,
            **NO_PLAYOUT,
            **NO_OPTION_FLOWS,
        },
    )
    return DecompositionRecord(**stored)


async def decompose_and_store(
    llm: InterrogationService,
    store: DecompositionRepository,
    doc: dict,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> DecompositionRecord:
    decomposition, meta = await decompose_item(llm, doc, model_id, max_tokens)
    return await store_decomposition(store, doc, decomposition, meta)


def read_decomposition(record: dict | None, doc: dict) -> QuestionDecomposition | None:
    """The stored decomposition of a question when it is current, else None (a
    malformed one reads as None too)."""
    if not matches(record, doc):
        return None
    try:
        return QuestionDecomposition.model_validate(record.get("semantic"))
    except ValidationError:
        return None
