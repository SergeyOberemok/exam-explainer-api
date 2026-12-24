"""The entity catalog: which recurring thing a question's cast member or event is, and
every icon the game draws for a question (pure).

The decomposition names a question's entities in its own words and keeps its own ids
(`e*`, `ev*`): they anchor the briefing parts, the flows, the analogy and the leak gates.
What a member *is* across questions comes from the vault instead: `Wiki/entities.json`
(the catalog, curated with the search index) and `Wiki/entity_links.json` (each
question's members linked to a catalog key), pushed into `entity_catalog` and
`question_findings.entities` (`findings/`). `compose.py` asks this module for every icon,
so the same thing is drawn the same way in every card:

- a member: its link (while the decomposition still names it that way), else a whole-name
  match against the catalog's spellings, else nothing (`resolve`);
- its icon (`cast_icons`): a `claude` entity's one icon; a `scene` class's first icon no
  other catalog key of the card holds; an unlinked member keeps the icon the old icon
  step stored for it (or its type's fallback) unless a catalog key holds that one, then
  it moves along `icons.TYPE_ALTERNATES`;
- a flow node (`node_icons`) that draws a member (its icon is the one that member had
  before, the old pick or the type fallback) takes the member's icon now; a node drawing
  what happens (a verb icon) keeps it. Labels are never matched: they lead with their
  subject, so "Coordinator delegates" would turn into the coordinator;
- an action: its `action` class's icon, else the stored pick, else `ACTION_FALLBACK`;
- an answer: the stored pick (what the answer proposes), unless it was the icon of
  a component it names (`before`) whose icon changed: then that component's icon, as
  for a node. Without a stored pick (a question decomposed after the icon step was
  removed), its most distinctive catalog component's icon. Never another answer's icon
  when there is a way out;
- the question: the stored pick unless an answer card shows it, else a scene member's
  icon no answer shows, else `idea`.

The icons the old ICA icon step stored (`QuestionIcons`) are only read now, as the tier
before the type fallback, so no stored card loses its picture.
"""

import hashlib
import json
from collections.abc import Iterable
from typing import NamedTuple

from pydantic import ValidationError

from claude_exam.api.catalogs.icons import (
    ACTION_FALLBACK,
    KIND_FALLBACK,
    TYPE_ALTERNATES,
    TYPE_FALLBACK,
    known,
)
from claude_exam.api.content.entity_models import CatalogEntity, EntityCatalog, EntityLink
from claude_exam.api.content.leaks import answer_only_entities
from claude_exam.api.content.schemas import PromptEntities, QuestionIcons
from claude_exam.api.core.text import normalize

# What the question icon falls back to when nothing else fits.
QUESTION_FALLBACK = "idea"


class Catalog:
    """A catalog with its spellings indexed (built once per stored catalog)."""

    def __init__(self, catalog: EntityCatalog) -> None:
        self.entities = list(catalog.entities)
        self.by_key: dict[str, CatalogEntity] = {e.key: e for e in self.entities}
        self._by_name: dict[tuple[bool, str], CatalogEntity] = {}
        for entity in self.entities:
            is_action = entity.kind == "action"
            for spelling in (entity.name, *entity.aliases):
                self._by_name.setdefault((is_action, normalize(spelling)), entity)

    def match(self, name: str, action: bool = False) -> CatalogEntity | None:
        """The entity `name` is a whole spelling of: an `action` for an event, a `claude`
        or `scene` one for a cast member."""
        return self._by_name.get((action, normalize(name)))


EMPTY = Catalog(EntityCatalog())
_CACHE: dict[str, Catalog] = {}


def catalog_of(stored: dict | None) -> Catalog:
    """The catalog of a stored `entity_catalog` document (or a `EntityCatalog` dump);
    the empty one when there is none or it does not read. Cached by content."""
    if not stored or not stored.get("entities"):
        return EMPTY
    digest = hashlib.sha256(json.dumps(stored["entities"], sort_keys=True, default=str).encode()).hexdigest()
    if digest not in _CACHE:
        try:
            _CACHE[digest] = Catalog(EntityCatalog.model_validate({"entities": stored["entities"]}))
        except ValidationError:
            _CACHE[digest] = EMPTY
    return _CACHE[digest]


def links_of(stored: object) -> list[EntityLink]:
    """A question's stored links (`question_findings.entities`); [] when none read."""
    if not isinstance(stored, list):
        return []
    links = []
    for item in stored:
        try:
            links.append(EntityLink.model_validate(item))
        except ValidationError:
            continue
    return links


def resolve(
    catalog: Catalog, links: list[EntityLink], items: Iterable, action: bool = False
) -> dict[str, CatalogEntity]:
    """The catalog entity of each item (an object with `id` and `name`) that has one, by
    ref: its link while it still names it that way, else a whole-name match."""
    by_ref = {link.ref: link for link in links}
    found: dict[str, CatalogEntity] = {}
    for item in items:
        link = by_ref.get(item.id)
        entity = None
        if link is not None and normalize(link.name) == normalize(item.name):
            entity = catalog.by_key.get(link.key)
            if entity is not None and (entity.kind == "action") != action:
                entity = None
        if entity is None:
            entity = catalog.match(item.name, action)
        if entity is not None:
            found[item.id] = entity
    return found


def stored_picks(record: dict | None) -> QuestionIcons:
    """The icons the old icon step stored by id (empty when it never ran)."""
    try:
        return QuestionIcons.model_validate((record or {}).get("icons") or {})
    except ValidationError:
        return QuestionIcons()


def old_icon(entity, picks: QuestionIcons) -> str:
    """The icon a member had before the catalog: the stored pick, else its type's."""
    return known(picks.entities.get(entity.id)) or TYPE_FALLBACK.get(entity.type, KIND_FALLBACK["object"])


def cast_icons(entities: list, resolved: dict[str, CatalogEntity], picks: QuestionIcons) -> dict[str, str]:
    """The icon of every decomposition entity, by id (see the module docstring)."""
    icons: dict[str, str] = {}
    # icon -> the catalog key holding it in this card.
    held: dict[str, str] = {}
    claude = [e for e in entities if e.id in resolved and resolved[e.id].kind == "claude"]
    scene = [e for e in entities if e.id in resolved and resolved[e.id].kind != "claude"]
    for e in claude:
        icon = resolved[e.id].icons[0]
        icons[e.id] = icon
        held.setdefault(icon, resolved[e.id].key)
    for e in scene:
        key = resolved[e.id].key
        options = resolved[e.id].icons
        icon = next((i for i in options if held.get(i, key) == key), options[0])
        icons[e.id] = icon
        held.setdefault(icon, key)
    for e in entities:
        if e.id in icons:
            continue
        first = old_icon(e, picks)
        options = (first, *TYPE_ALTERNATES.get(e.type, ()))
        icons[e.id] = next((i for i in options if i not in held), first)
    return icons


def redrawn(icon: str, refs: list[str], icons: dict[str, str], before: dict[str, str]) -> str | None:
    """The icon of the member `icon` was drawing, when that member's icon changed: one of
    `refs` had `icon` before and has another now, and none of them still shows it (then
    the picture is still right). None otherwise."""
    if not icon or any(icons.get(r) == icon for r in refs):
        return None
    return next((icons[r] for r in refs if r in icons and before.get(r) == icon), None)


def node_icons(nodes: list, icons: dict[str, str], before: dict[str, str]) -> list:
    """The nodes with the icon of the member they draw (`redrawn` over its
    `entity_ids`). Other nodes (a verb icon) and the question node (the ask, not a
    member) are kept. Returns new node objects (pydantic copies)."""
    drawn = []
    for node in nodes:
        icon = None if node.is_question else redrawn(node.icon, node.entity_ids, icons, before)
        drawn.append(node.model_copy(update={"icon": icon}) if icon else node)
    return drawn


def action_icon(event, resolved: dict[str, CatalogEntity], picks: QuestionIcons) -> str:
    if event.id in resolved:
        return resolved[event.id].icons[0]
    return known(picks.actions.get(event.id)) or ACTION_FALLBACK


def answer_icons(
    components: list[list[str]],
    resolved: dict[str, CatalogEntity],
    icons: dict[str, str],
    picks: QuestionIcons,
    before: dict[str, str] | None = None,
) -> list[str]:
    """One icon per answer (`components[i]`: the cast refs answer i names; `before`
    each member's icon before the catalog)."""
    before = before or {}

    def keyed(ref: str) -> str:
        return resolved[ref].key if ref in resolved else ref

    spread: dict[str, int] = {}
    for refs in components:
        for k in {keyed(r) for r in refs}:
            spread[k] = spread.get(k, 0) + 1
    chosen: list[str] = []
    for i, refs in enumerate(components):
        stored = known(picks.answers[i] if i < len(picks.answers) else None) or ""
        ordered = sorted(refs, key=lambda r: spread[keyed(r)])  # stable: ties keep order
        candidates: list[str] = []
        # The pick drew a member whose icon changed: the member's icon now.
        drawn = redrawn(stored, refs, icons, before)
        if drawn:
            candidates.append(drawn)
        # No pick: a catalog component only this answer names tells its card apart.
        elif not stored and ordered and ordered[0] in resolved and spread[keyed(ordered[0])] == 1:
            candidates.append(icons[ordered[0]])
        candidates.append(stored)
        candidates += [icons[r] for r in ordered if r in resolved]
        candidates += [icons[r] for r in ordered if r in icons]
        candidates = [c for c in candidates if c]
        free = next((c for c in candidates if c not in chosen), None)
        chosen.append(free or (candidates[0] if candidates else ""))
    return chosen


def question_icon(
    picks: QuestionIcons,
    scene_refs: list[str],
    resolved: dict[str, CatalogEntity],
    icons: dict[str, str],
    answers: list[str],
) -> str:
    """The question's icon: never one an answer card shows when there is a way out."""
    shown = set(answers)
    stored = known(picks.question)
    if stored and stored not in shown:
        return stored
    linked = [icons[r] for r in scene_refs if r in resolved]
    rest = [icons[r] for r in scene_refs if r not in resolved and r in icons]
    for icon in (*linked, *rest):
        if icon not in shown:
            return icon
    return stored or QUESTION_FALLBACK


class Drawing(NamedTuple):
    """Every icon of one question, as compose draws them (`draw`)."""

    # The catalog entity of each cast member that has one, by ref.
    resolved: dict[str, CatalogEntity]
    # The icon of every cast member, and the one it had before the catalog, by ref.
    cast: dict[str, str]
    before: dict[str, str]
    # The cast refs each answer names, and each answer's icon.
    components: list[list[str]]
    answers: list[str]
    question: str


def draw(
    decomposition,
    q,
    answer_count: int,
    catalog: dict | None,
    links: list | None,
    record: dict | None,
) -> Drawing:
    """The icons of a question (`decomposition` a `QuestionDecomposition`, `q` the
    question or its key-free view, `record` its decomposition record, whose stored picks
    are the tier before the type fallback). Compose and the evaluation page both draw
    with this, so they show the same."""
    picks = stored_picks(record)
    resolved = resolve(catalog_of(catalog), links_of(links), decomposition.entities)
    cast = cast_icons(decomposition.entities, resolved, picks)
    before = {e.id: old_icon(e, picks) for e in decomposition.entities}
    proposals = {o.index: o for o in decomposition.answer_options}
    components = [
        [r for r in (proposals[i].entity_ids if i in proposals else []) if r in cast]
        for i in range(answer_count)
    ]
    answers = answer_icons(components, resolved, cast, picks, before)
    answer_only = {e.id for e in answer_only_entities(decomposition, q)}
    scene = [e.id for e in decomposition.entities if e.id not in answer_only]
    return Drawing(
        resolved,
        cast,
        before,
        components,
        answers,
        question_icon(picks, scene, resolved, cast, answers),
    )


def with_picks(entities: PromptEntities, icons: QuestionIcons | None) -> PromptEntities:
    """`entities` drawn with icons by id (`QuestionIcons`: the ones `content/entity_catalog.py`
    draws), for display only (nothing stores the result): each entity its icon by `ref`,
    else its kind's fallback; the question and the answers theirs. Without icons a copy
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
