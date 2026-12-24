"""What a checked improvement pass changes: the writes it needs and the report of them, from
the pass and what is stored. It only compares; `service.py` reads and writes."""

from dataclasses import dataclass, field

from claude_exam.api.findings import rules
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
)
from claude_exam.api.findings.schemas import FindingChange, PushedCapabilityMap, PushReport, VaultIteration

QUESTION_FIELDS = ("title", "tags")
PROBLEM_FIELDS = ("title", "summary", "question_ids", "see", "synthesis")


@dataclass(frozen=True)
class Stored:
    """What the database holds before a push."""

    findings: dict[str, dict]
    problems: dict[str, dict]
    # The colour slots given (None: colours are left alone).
    colours: dict[str, int] | None
    capability_map: dict | None
    entity_catalog: dict | None
    relations: dict | None


@dataclass(frozen=True)
class DocumentChange:
    """The new form of a one-document collection: "none" (the pass has none), "added",
    "changed" or "unchanged", and the fields to store (None: nothing to write)."""

    change: str = "none"
    write: dict | None = None

    @classmethod
    def of(cls, stored: dict | None, fields: dict | None, names: tuple[str, ...]) -> "DocumentChange":
        if fields is None:
            return cls()
        if stored is None:
            return cls("added", fields)
        if any(stored.get(n) != fields[n] for n in names):
            return cls("changed", fields)
        return cls("unchanged")


@dataclass
class ListChanges:
    """The changed documents of a list the pass holds whole (its questions or problems)."""

    changes: list[FindingChange] = field(default_factory=list)
    writes: list[tuple[str, dict]] = field(default_factory=list)
    # Documents that get another title: they give up the old one first.
    renamed: list[str] = field(default_factory=list)
    # Problems that only moved in the vault's list.
    reorders: list[tuple[str, int]] = field(default_factory=list)

    def add(self, ref: str, stored: dict | None, fields: dict, changed: list[str]) -> None:
        self.changes.append(
            FindingChange(
                ref=ref,
                title=fields["title"],
                change="added" if stored is None else "changed",
                fields=[] if stored is None else changed,
            )
        )
        if _renamed(stored, fields):
            self.renamed.append(ref)


@dataclass(frozen=True)
class PushPlan:
    """The writes of a push and its report."""

    questions: ListChanges
    problems: ListChanges
    # Stored problems the pass no longer lists.
    removed: list[str]
    # The pass's problem keys when one of them has no colour yet, else [].
    colour_keys: list[str]
    capability_map: DocumentChange
    entity_catalog: DocumentChange
    links: list[tuple[str, list[dict]]]
    relations: DocumentChange
    report: PushReport


def _changed(stored: dict | None, fields: dict, names: tuple[str, ...]) -> list[str]:
    if stored is None:
        return list(names)
    return [n for n in names if stored.get(n) != fields[n]]


def _renamed(stored: dict | None, fields: dict) -> bool:
    """A stored document whose title changes other than in case (a case change keeps
    its index entry, so it needs no freeing)."""
    old = (stored or {}).get("title")
    return isinstance(old, str) and old.lower() != fields["title"].lower()


def map_fields(cmap: PushedCapabilityMap, key_of_ref: dict[str, str]) -> dict:
    """The stored shape of a pushed map (`CapabilityMapRepository`), its refs as keys."""
    return {
        "root": cmap.root.strip(),
        "domains": [
            {
                "key": d.key,
                "title": d.title,
                "summary": d.summary,
                "order": order,
                "capabilities": [
                    {
                        "title": c.title,
                        "problem_keys": [rules.resolve_ref(key_of_ref, r) for r in c.problems],
                    }
                    for c in d.capabilities
                ],
            }
            for order, d in enumerate(cmap.domains)
        ],
        "relations": [{"source": r.source, "target": r.target, "label": r.label} for r in cmap.relations],
    }


def problem_keys(iteration: VaultIteration, stored: dict[str, dict]) -> list[str]:
    """The key of each pushed problem: its own, else the stored problem with its title
    that no other pushed problem claims (a vault that lost its keys), else a new one."""
    given = {p.key for p in iteration.problems if p.key}
    by_title = {d.get("title", "").lower(): k for k, d in stored.items() if k not in given}
    taken = given | set(stored)
    keys = []
    for p in iteration.problems:
        key = p.key or by_title.pop(p.title.lower(), None)
        if key is None:
            key = rules.key_of(p.title, taken)
        taken.add(key)
        keys.append(key)
    return keys


def refs_of(iteration: VaultIteration, keys: list[str]) -> dict[str, str]:
    """The key of each pushed problem by key and by lower-case title (how a capability map
    may name it)."""
    by_ref: dict[str, str] = {}
    for key, p in zip(keys, iteration.problems):
        by_ref[key] = key
        by_ref.setdefault(p.title.lower(), key)
    return by_ref


def _question_changes(iteration: VaultIteration, stored: dict[str, dict]) -> ListChanges:
    found = ListChanges()
    for q in iteration.questions:
        fields = {"title": q.title, "tags": q.tags}
        old = stored.get(q.question_id)
        changed = _changed(old, fields, QUESTION_FIELDS)
        if changed:
            found.add(q.question_id, old, fields, changed)
            found.writes.append((q.question_id, fields))
    return found


def _problem_changes(iteration: VaultIteration, keys: list[str], stored: dict[str, dict]) -> ListChanges:
    found = ListChanges()
    for order, (key, p) in enumerate(zip(keys, iteration.problems)):
        fields = {name: getattr(p, name) for name in PROBLEM_FIELDS}
        old = stored.get(key)
        changed = _changed(old, fields, PROBLEM_FIELDS)
        if changed:
            found.add(key, old, fields, changed)
            found.writes.append((key, {**fields, "order": order}))
        elif old.get("order") != order:
            found.reorders.append((key, order))
    return found


def _placed(capability_map: dict | None) -> list[str]:
    """The problem keys a map places, in its order."""
    return [
        key
        for domain in (capability_map or {}).get("domains") or []
        for capability in domain.get("capabilities") or []
        for key in capability.get("problem_keys") or []
    ]


def _link_writes(iteration: VaultIteration, stored: dict[str, dict]) -> list[tuple[str, list[dict]]]:
    """The questions whose entity links change; the pass replaces all of them, so a question
    it does not name loses its own."""
    if iteration.entity_links is None:
        return []
    pushed = {q.question_id: [link.model_dump() for link in q.entities] for q in iteration.entity_links}
    linked = {i for i, record in stored.items() if record.get("entities")}
    return sorted(
        (question_id, pushed.get(question_id, []))
        for question_id in set(pushed) | linked
        if (stored.get(question_id) or {}).get("entities", []) != pushed.get(question_id, [])
    )


def plan_push(
    iteration: VaultIteration,
    keys: list[str],
    key_of_ref: dict[str, str],
    stored: Stored,
    dry_run: bool,
) -> PushPlan:
    """What storing the checked `iteration` writes. `keys`: its problems' keys, in order."""
    pushed = set(keys)
    questions = _question_changes(iteration, stored.findings)
    problems = _problem_changes(iteration, keys, stored.problems)
    removed = [k for k in stored.problems if k not in pushed]
    problems.changes += [
        FindingChange(ref=k, title=stored.problems[k].get("title", ""), change="removed") for k in removed
    ]
    # A problem new to the colours gets the next slot, in the vault's order (the first
    # push after colours came in gives every problem its `order`, the colour it had).
    new_colours = {} if stored.colours is None else ProblemColourRepository.plan(keys, stored.colours)

    cmap = iteration.capability_map
    map_write = map_fields(cmap, key_of_ref) if cmap is not None else None
    placed = set(_placed(map_write))
    catalog = iteration.entity_catalog
    relations = iteration.relations
    stale_ends = {
        end
        for e in (stored.relations or {}).get("hubs") or []
        for end in (e.get("source"), e.get("target"))
        if end not in pushed
    }
    capability_map = DocumentChange.of(stored.capability_map, map_write, CapabilityMapRepository.FIELDS)
    entity_catalog = DocumentChange.of(
        stored.entity_catalog,
        {"entities": [e.model_dump() for e in catalog.entities]} if catalog is not None else None,
        EntityCatalogRepository.FIELDS,
    )
    relations_change = DocumentChange.of(
        stored.relations,
        {
            "hubs": [e.model_dump() for e in relations.hubs],
            "objectives": [e.model_dump() for e in relations.objectives],
        }
        if relations is not None
        else None,
        KnowledgeRelationRepository.FIELDS,
    )
    links = _link_writes(iteration, stored.findings)
    return PushPlan(
        questions=questions,
        problems=problems,
        removed=removed,
        colour_keys=keys if new_colours else [],
        capability_map=capability_map,
        entity_catalog=entity_catalog,
        links=links,
        relations=relations_change,
        report=PushReport(
            dry_run=dry_run,
            questions=questions.changes,
            problems=problems.changes,
            unchanged_questions=len(iteration.questions) - len(questions.writes),
            unchanged_problems=len(iteration.problems) - len(problems.writes),
            moved=len(problems.reorders),
            colours_assigned=len(new_colours),
            keys={p.title: key for key, p in zip(keys, iteration.problems)},
            capability_map=capability_map.change,
            unmapped=[p.title for key, p in zip(keys, iteration.problems) if key not in placed]
            if cmap is not None
            else [],
            map_stale=[k for k in _placed(stored.capability_map) if k not in pushed] if cmap is None else [],
            entity_catalog=entity_catalog.change,
            entity_links_changed=len(links),
            relations=relations_change.change,
            relations_stale=sorted(stale_ends) if relations is None else [],
        ),
    )
