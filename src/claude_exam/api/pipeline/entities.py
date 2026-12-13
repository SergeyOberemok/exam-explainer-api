"""The visual entities of a question: who and what a diagram draws (no model call).

They are taken from the question's decomposition (`decompose.py`), which was written
without the answer key, so they may be shown before the player answers: its drawable
entities become the catalog, the question names all of them and each answer lists the
entities its answer option relies on first. `parse_entities` then grounds them in the
original wording (or its checked evidence), drops generic names and applies the limits.
Each entity keeps its decomposition id as `ref` (what a part's and a flow node's
`entity_ids` match). They carry no icons: the icon step (`icons.py`) stores its picks by
id in `icons` only, and derives these entities in memory for its fallbacks;
`with_picks` lays the picks over them for display (the evaluation page,
`run_pipeline.py --show`). The game does not read them: compose takes the cast and the
icons from the decomposition and `icons`.

Its own step (`entities`, no model call), stored on the decomposition record as
`entities` with `entities_input_key`; writing a decomposition clears them
(`decompose.NO_ENTITIES`). A change to how they are derived is tried with a dry run
(`scripts/run_pipeline.py ID --stages entities --dry-run --show`, the evaluation page)
and applied by bumping `CODE_VERSION` and running `POST /examination/entities/backfill`
(mode `entities`: entities, compose). The icons do not depend on the stored entities,
so they stay current; note that their fallbacks (`icons.parse_picks`) use
`derive_entities`, so a bump here changes the picks only of questions whose icons are
picked again.
"""

import json
import logging

from claude_exam.api.icon_catalog import KIND_FALLBACK, known
from claude_exam.api.llm.errors import ReplyRejected
from claude_exam.api.pipeline.decompose import read_decomposition
from claude_exam.api.pipeline.errors import MissingInput
from claude_exam.api.pipeline.question_view import KeyFreeQuestion, key_free
from claude_exam.api.pipeline.records import DecompositionRepository
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.text import normalize
from claude_exam.api.schemas.decomposition import (
    AnswerEntities,
    DecompositionRecord,
    PromptEntities,
    QuestionDecomposition,
    QuestionIcons,
    VisualEntity,
)

logger = logging.getLogger(__name__)

# Bump when the derivation changes what is built from the same decomposition; the
# entities backfill then rebuilds every question's entities (no model call).
CODE_VERSION = "1"

# Entity types a diagram draws, and the `VisualEntity.kind` each becomes. A `concept`
# is not drawn in the scene or named by the question, but an answer lists the ones its
# option relies on (see `ANSWER_KIND`).
VISUAL_KIND = {
    "actor": "actor",
    "system": "object",
    "object": "object",
    "knowledge_source": "object",
    "artifact": "object",
    "external_service": "object",
}

# What an answer card may also show: the concept its option proposes (a flag, a kind of
# state), which is usually the very thing that tells the answers apart.
ANSWER_KIND = {**VISUAL_KIND, "concept": "object"}

# A question is a short scenario; more than this means the model is listing nouns.
# Beyond the limits the reply is trimmed (in order), not rejected.
MAX_ENTITIES = 16
MAX_PER_ANSWER = 4
_KINDS = ("actor", "object", "action")
# One-word aliases that match too much text to identify a single entity.
_GENERIC_ALIASES = frozenset(
    {"refund", "policy", "tool", "tools", "message", "data", "system"}
)

# Entity names too generic to draw; references to them are dropped.
_GENERIC_NAMES = frozenset(
    {"tool", "tools", "tool set", "toolset", "data", "system", "information", "thing", "things"}
)


def _mentions(entity: VisualEntity, text: str) -> bool:
    """True when the entity's name or one of its aliases occurs in `text`."""
    text = text.lower()
    return any(t.lower() in text for t in (entity.name, *entity.aliases))


def parse_entities(
    parsed: dict,
    n_answers: int,
    texts: tuple[str, list[str]] | None = None,
    trusted: list[list[str]] | None = None,
    trusted_question: list[str] | None = None,
) -> PromptEntities:
    """
    Validate the model's reply and build the stored structure. The reply uses a
    catalog plus id references (keeps names consistent and the reply short); the
    stored form resolves them: `question: [entity]`, `answers: [{entities: [entity]}]`.
    Structural problems (bad kind, duplicate id, wrong answer count, wrong types)
    raise 502. Overflow is trimmed instead of failing the reply: entities beyond
    MAX_ENTITIES, references to ids that do not exist (or were trimmed), and more than
    MAX_PER_ANSWER entities on an answer.

    `texts` = (question text, answer texts). When given, a reference is also dropped (and logged) if the entity's name
    or aliases do not occur in that text, and aliases found nowhere in the question
    are pruned. Without it only the structure is checked.

    `trusted` = per answer, entity ids kept without the text check: the answer option's
    own entities from the decomposition, which was written from that very text (it
    names the mechanism, not always the entity words). Generic names are still dropped.

    `trusted_question` = entity ids the question names in other words: kept in the
    question's scene without the text check (see `derive_entities`).
    """

    def bad(msg: str) -> ReplyRejected:
        return ReplyRejected(f"Entity output rejected: {msg}")

    raw_entities = parsed.get("entities")
    if not isinstance(raw_entities, list):
        raise bad("'entities' must be a list")

    entities: dict[str, VisualEntity] = {}
    for raw in raw_entities:
        if not isinstance(raw, dict):
            raise bad("every entity must be an object")
        entity_id, name, kind = raw.get("id"), raw.get("name"), raw.get("kind")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise bad("entity 'id' must be a non-empty string")
        if entity_id in entities:
            raise bad(f"duplicate entity id {entity_id!r}")
        if not isinstance(name, str) or not name.strip():
            raise bad(f"entity {entity_id!r} needs a non-empty 'name'")
        if kind not in _KINDS:
            raise bad(f"entity {entity_id!r} has invalid kind {kind!r}")
        aliases = raw.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise bad(f"entity {entity_id!r} 'aliases' must be a list of strings")
        name = name.strip()
        # Aliases are other wordings: not the name itself, no repeats.
        clean_aliases = list(
            dict.fromkeys(
                a.strip()
                for a in aliases
                if a.strip() and a.strip().lower() != name.lower()
            )
        )
        ref = raw.get("ref") if isinstance(raw.get("ref"), str) else ""
        entities[entity_id] = VisualEntity(
            name=name, kind=kind, aliases=clean_aliases, ref=ref
        )
    entities = dict(list(entities.items())[:MAX_ENTITIES])

    if texts is not None:
        # Aliases must come from the text; judged against the whole question (the
        # name is kept even when only an alias occurs, e.g. "Main Agent" / "the agent").
        everything = "\n".join([texts[0], *texts[1]]).lower()
        for entity in entities.values():
            entity.aliases = [
                a
                for a in entity.aliases
                if a.lower() in everything and a.lower() not in _GENERIC_ALIASES
            ]

    def refs(
        value: object, where: str, text: str | None, trust: frozenset[str] = frozenset()
    ) -> list[VisualEntity]:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise bad(f"{where} must be a list of entity ids")
        # Unknown ids and repeats are dropped; order is kept. Each place gets its own
        # copy of the entity (the stored shape has no shared catalog).
        out = []
        for i in dict.fromkeys(value):
            if i not in entities:
                continue
            if entities[i].name.lower() in _GENERIC_NAMES:
                logger.info("dropped generic entity %r from %s", entities[i].name, where)
                continue
            if i not in trust and text is not None and not _mentions(entities[i], text):
                logger.info(
                    "dropped ungrounded entity %r from %s", entities[i].name, where
                )
                continue
            out.append(entities[i].model_copy())
        return out

    question_refs = refs(
        parsed.get("question_entities"),
        "'question_entities'",
        texts[0] if texts else None,
        frozenset(trusted_question or ()),
    )
    raw_answers = parsed.get("answers_entities")
    if not isinstance(raw_answers, list) or len(raw_answers) != n_answers:
        got = len(raw_answers) if isinstance(raw_answers, list) else type(raw_answers).__name__
        raise bad(f"'answers_entities' must be a list of {n_answers} lists, got {got}")
    answers = []
    for i, r in enumerate(raw_answers):
        text = texts[1][i] if texts and i < len(texts[1]) else None
        trust = frozenset(trusted[i]) if trusted and i < len(trusted) else frozenset()
        found = refs(r, f"'answers_entities[{i}]'", text, trust)
        answers.append(AnswerEntities(entities=found[:MAX_PER_ANSWER]))
    return PromptEntities(question=question_refs, answers=answers)


def _source_texts(question: KeyFreeQuestion) -> tuple[str, list[str]]:
    """The question's text and each answer's, for the grounding check in
    `parse_entities` (an entity is kept only where its name or an alias occurs)."""
    return question.question, list(question.answers)


def derive_entities(decomposition: QuestionDecomposition, question: KeyFreeQuestion) -> PromptEntities:
    """The visual entities of a question taken from its decomposition (see the module
    docstring). `question` is its key-free view: the answers count and ground them."""
    catalog = [
        {
            "id": e.id,
            "name": e.name,
            "kind": ANSWER_KIND[e.type],
            "aliases": e.aliases,
            "ref": e.id,
        }
        for e in decomposition.entities
        if e.type in ANSWER_KIND
    ]
    all_ids = [e["id"] for e in catalog]
    # The scene (what the question names) holds drawable entities only.
    ids = [e.id for e in decomposition.entities if e.type in VISUAL_KIND]
    options = {o.index: o.entity_ids for o in decomposition.answer_options}
    count = len(question.answers)
    # An option's own entities (concepts too) come first and are kept as they are; the
    # rest of the scene follows and has to occur in the answer's text.
    own = [list(dict.fromkeys(i for i in options.get(n, []) if i in all_ids)) for n in range(count)]
    answers = [list(dict.fromkeys([*own[n], *ids])) for n in range(count)]
    # An entity the decomposition calls by its own name ("Prose Summaries" for "returns
    # a prose summary") is still in the scene when its explicit evidence, a quote the
    # decomposition gate checked word for word, occurs in the question's text.
    text = normalize(question.question)
    grounded = [
        e.id
        for e in decomposition.entities
        if e.id in ids
        and e.source_status == "explicit"
        and len(normalize(e.evidence or "")) >= 4
        and normalize(e.evidence) in text
    ]
    reply = {"entities": catalog, "question_entities": ids, "answers_entities": answers}
    return parse_entities(
        reply, count, _source_texts(question), trusted=own, trusted_question=grounded
    )


def input_key(doc: dict, decomposition: QuestionDecomposition) -> str:
    """The input key of the entities built from `decomposition` (`step_key.py`): the
    decomposition and the key-free question that grounds them."""
    q = key_free(doc)
    return step_key(
        CODE_VERSION,
        json.dumps(decomposition.model_dump(mode="json"), sort_keys=True, ensure_ascii=False),
        q.paragraph,
        q.stem,
        *q.answers,
    )


def with_picks(entities: PromptEntities, icons: QuestionIcons | None) -> PromptEntities:
    """`entities` drawn with the icon step's picks, for display only (nothing stores
    the result): each entity its pick by `ref`, else its kind's fallback; the question
    and the answers their picks. Without picks (the icon step has not run) a copy
    without icons."""
    result = entities.model_copy(deep=True)
    if icons is None:
        return result
    for entity in [*result.question, *(e for a in result.answers for e in a.entities)]:
        entity.icon = known(icons.entities.get(entity.ref or "")) or KIND_FALLBACK[entity.kind]
    result.question_icon = known(icons.question)
    for i, answer in enumerate(result.answers):
        answer.icon = known(icons.answers[i]) if i < len(icons.answers) else None
    return result


def stored_entities(record: dict | None) -> PromptEntities:
    """The entities of a `question_decomposition` record (none when malformed)."""
    try:
        return PromptEntities.model_validate((record or {}).get("entities") or {})
    except ValueError:
        return PromptEntities()


async def entities_and_store(store: DecompositionRepository, doc: dict) -> DecompositionRecord:
    """Write the visual entities of a decomposed question (404 without a current
    decomposition), conditional on the record not having been rewritten meanwhile."""
    record = await store.current(doc)
    decomposition = read_decomposition(record, doc)
    if decomposition is None:
        raise MissingInput("question has no current decomposition")
    entities = derive_entities(decomposition, key_free(doc))
    stored = await store.set_if_unchanged(
        record,
        {"entities": entities.model_dump(), "entities_input_key": input_key(doc, decomposition)},
        conflict="decomposition changed while the entities were built; retry",
    )
    return DecompositionRecord(**stored)
