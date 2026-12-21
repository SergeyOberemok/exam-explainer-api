"""What the API does with the vault's findings: read them, and take a whole improvement
pass of the vault (`push`, the one write path, run by `scripts/push_findings.py`).

A push is checked whole before anything is written, so a pass that breaks a rule
(`rules.py`, an unknown question, a title used twice) writes nothing. It writes only what
changed and reports it, so pushing the same pass again writes nothing. The vault holds
the pass whole: a stored problem it no longer lists is deleted. Titles may swap or be
handed on within a pass (renamed documents free their old titles first). A question note it does
not name keeps its stored findings (a held question has no note).

A pass may carry the capability map (`capability_map`): it is checked with the rest
(`rules.capability_map_faults`; its problem refs resolved to this pass's keys) and stored
last. A problem it places under no capability is reported (`unmapped`), not refused, so a
pass that adds a hub is not blocked; a pass without a map leaves the stored one alone, and
the keys it places that the pass no longer pushes are reported (`map_stale`).

A pass may carry the entity catalog (`entity_catalog`) and every question's entity links
(`entity_links`): checked with the rest (`rules.entity_catalog_faults`,
`rules.entity_link_faults`, against the pushed catalog or else the stored one) and stored
last. Links replace all stored links: a question the list does not name loses its own.
Either one None leaves what is stored. A changed catalog or link outdates the composed
game documents (`compose.key_of`), so a compose backfill follows the push.

A pass may carry the curated relations (`relations`, Wiki/relations.json): typed edges
between this pass's problem keys and between catalog objectives, checked with the rest
(`rules.relation_faults`) and stored whole, last. None leaves the stored ones, and the
hub keys they name that the pass no longer pushes are reported (`relations_stale`).
"""

from pymongo.errors import DuplicateKeyError

from claude_exam.api.findings import rules
from claude_exam.api.findings.errors import FindingInvalid, ProblemNotFound, TitleTaken
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.objective_catalog import OBJECTIVES
from claude_exam.api.questions.errors import QuestionNotFound
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.schemas.findings import (
    EntityCatalog,
    FindingChange,
    ProblemGroup,
    ProblemGroupList,
    ProblemRef,
    PushedCapabilityMap,
    PushReport,
    QuestionFindings,
    VaultIteration,
)

QUESTION_FIELDS = ("title", "tags")
PROBLEM_FIELDS = ("title", "summary", "question_ids", "see", "synthesis")


def to_problem(doc: dict) -> ProblemGroup:
    return ProblemGroup(
        key=doc["key"],
        title=doc.get("title", ""),
        summary=doc.get("summary", ""),
        question_ids=doc.get("question_ids", []),
        see=doc.get("see", []),
        synthesis=doc.get("synthesis", ""),
        updated_at=doc.get("updated_at"),
    )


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


def _changed(stored: dict | None, fields: dict, names: tuple[str, ...]) -> list[str]:
    if stored is None:
        return list(names)
    return [n for n in names if stored.get(n) != fields[n]]


def _renamed(stored: dict | None, fields: dict) -> bool:
    """A stored document whose title changes other than in case (a case change keeps
    its index entry, so it needs no freeing)."""
    old = (stored or {}).get("title")
    return isinstance(old, str) and old.lower() != fields["title"].lower()


class FindingsService:
    def __init__(
        self,
        questions: QuestionRepository,
        problems: ProblemRepository,
        findings: QuestionFindingsRepository,
        colours: ProblemColourRepository | None = None,
        capability_map: CapabilityMapRepository | None = None,
        entity_catalog: EntityCatalogRepository | None = None,
        relations: KnowledgeRelationRepository | None = None,
    ) -> None:
        self.questions = questions
        self.problems = problems
        self.findings = findings
        # Each problem's crate colour in the game; None leaves colours alone (tests that
        # don't look at them).
        self.colours = colours
        # None: a pass's map is checked but not stored (tests that don't look at it).
        self.capability_map = capability_map
        # None: a pass's catalog is checked but not stored (tests that don't look at it).
        self.entity_catalog = entity_catalog
        # None: a pass's relations are checked but not stored (tests that don't look).
        self.relations = relations

    # --- reads ------------------------------------------------------------------------

    async def question(self, question_id: str) -> QuestionFindings:
        """A question's findings (`QuestionNotFound` for an unknown id); a question no
        pass has named has no title and no tags."""
        if not await self.questions.exists(question_id):
            raise QuestionNotFound()
        record = await self.findings.get(question_id) or {}
        problems = await self.problems.with_question(question_id)
        return QuestionFindings(
            question_id=question_id,
            title=record.get("title"),
            tags=record.get("tags", []),
            problems=[ProblemRef(key=p["key"], title=p["title"]) for p in problems],
            updated_at=record.get("updated_at"),
        )

    async def problem_list(self) -> ProblemGroupList:
        items = [to_problem(d) for d in await self.problems.all()]
        return ProblemGroupList(items=items, total=len(items))

    async def problem(self, key: str) -> ProblemGroup:
        doc = await self.problems.get(key)
        if doc is None:
            raise ProblemNotFound()
        return to_problem(doc)

    # --- the push ---------------------------------------------------------------------

    async def push(self, iteration: VaultIteration, dry_run: bool = False) -> PushReport:
        """Store one improvement pass of the vault (see the module docstring).
        `FindingInvalid` (nothing written) when it breaks a rule."""
        stored_findings = await self.findings.all()
        stored_problems = {p["key"]: p for p in await self.problems.all()}
        faults = await self._faults(iteration, stored_findings)
        keys = self._keys(iteration, stored_problems)
        cmap = iteration.capability_map
        key_of_ref: dict[str, str] = {}
        for key, p in zip(keys, iteration.problems):
            key_of_ref[key] = key
            key_of_ref.setdefault(p.title.lower(), key)
        if cmap is not None:
            faults += rules.capability_map_faults(cmap, key_of_ref)
        stored_catalog = await self.entity_catalog.get() if self.entity_catalog is not None else None
        catalog = iteration.entity_catalog
        if catalog is not None:
            faults += rules.entity_catalog_faults(catalog)
        if iteration.entity_links is not None:
            against = catalog or EntityCatalog.model_validate(
                {"entities": (stored_catalog or {}).get("entities") or []}
            )
            linked_ids = [q.question_id for q in iteration.entity_links]
            known_linked = await self.questions.existing_ids(list(dict.fromkeys(linked_ids)))
            faults += rules.entity_link_faults(iteration.entity_links, against, set(known_linked))
        if iteration.relations is not None:
            hub_questions = {k: set(p.question_ids) for k, p in zip(keys, iteration.problems)}
            faults += rules.relation_faults(
                iteration.relations, hub_questions, {o.key for o in OBJECTIVES}
            )
        if faults:
            raise FindingInvalid(faults)
        relations_change, relations_write, relations_stale = await self._relations_plan(
            iteration, set(keys)
        )
        map_change, map_write, unmapped, map_stale = "none", None, [], []
        if cmap is None and self.capability_map is not None:
            stored_map = await self.capability_map.get()
            pushed = set(keys)
            map_stale = [
                k
                for d in (stored_map or {}).get("domains") or []
                for c in d.get("capabilities") or []
                for k in c.get("problem_keys") or []
                if k not in pushed
            ]
        if cmap is not None:
            map_write = map_fields(cmap, key_of_ref)
            placed = {k for d in map_write["domains"] for c in d["capabilities"] for k in c["problem_keys"]}
            unmapped = [p.title for key, p in zip(keys, iteration.problems) if key not in placed]
            stored_map = await self.capability_map.get() if self.capability_map is not None else None
            if stored_map is None:
                map_change = "added"
            elif any(stored_map.get(f) != map_write[f] for f in CapabilityMapRepository.FIELDS):
                map_change = "changed"
            else:
                map_change = "unchanged"

        question_changes, question_writes = [], []
        for q in iteration.questions:
            fields = {"title": q.title, "tags": q.tags}
            stored = stored_findings.get(q.question_id)
            changed = _changed(stored, fields, QUESTION_FIELDS)
            if changed:
                question_changes.append(
                    FindingChange(
                        ref=q.question_id,
                        title=q.title,
                        change="added" if stored is None else "changed",
                        fields=[] if stored is None else changed,
                    )
                )
                question_writes.append((q.question_id, fields))

        problem_changes, problem_writes, reorders = [], [], []
        for order, (key, p) in enumerate(zip(keys, iteration.problems)):
            fields = {
                "title": p.title,
                "summary": p.summary,
                "question_ids": p.question_ids,
                "see": p.see,
                "synthesis": p.synthesis,
            }
            stored = stored_problems.get(key)
            changed = _changed(stored, fields, PROBLEM_FIELDS)
            if changed:
                problem_changes.append(
                    FindingChange(
                        ref=key,
                        title=p.title,
                        change="added" if stored is None else "changed",
                        fields=[] if stored is None else changed,
                    )
                )
                problem_writes.append((key, {**fields, "order": order}))
            elif stored.get("order") != order:
                reorders.append((key, order))
        removed = [k for k in stored_problems if k not in set(keys)]
        # A problem new to the colours gets the next slot, in the vault's order (the first
        # push after colours came in gives every problem its `order`, the colour it had).
        given = await self.colours.all() if self.colours is not None else None
        new_colours = {} if given is None else ProblemColourRepository.plan(keys, given)
        problem_changes += [
            FindingChange(ref=k, title=stored_problems[k].get("title", ""), change="removed")
            for k in removed
        ]

        catalog_change, catalog_write = "none", None
        if catalog is not None:
            catalog_write = [e.model_dump() for e in catalog.entities]
            if stored_catalog is None:
                catalog_change = "added"
            elif stored_catalog.get("entities") != catalog_write:
                catalog_change = "changed"
            else:
                catalog_change = "unchanged"
        link_writes: list[tuple[str, list[dict]]] = []
        if iteration.entity_links is not None:
            pushed_links = {
                q.question_id: [link.model_dump() for link in q.entities]
                for q in iteration.entity_links
            }
            for question_id in set(pushed_links) | {
                i for i, r in stored_findings.items() if r.get("entities")
            }:
                new = pushed_links.get(question_id, [])
                if (stored_findings.get(question_id) or {}).get("entities", []) != new:
                    link_writes.append((question_id, new))
            link_writes.sort()

        if not dry_run:
            # Titles are unique (without case), so a pass may swap two or hand one on: the
            # renamed documents give up their old titles first, then take the new ones. A
            # push cut off in between leaves them without a title; the next one sets it.
            renamed_problems = [k for k, f in problem_writes if _renamed(stored_problems.get(k), f)]
            renamed_questions = [i for i, f in question_writes if _renamed(stored_findings.get(i), f)]
            try:
                await self.problems.delete(removed)
                await self.problems.clear_titles(renamed_problems)
                await self.findings.clear_titles(renamed_questions)
                for key, fields in problem_writes:
                    await self.problems.upsert(key, fields)
                for key, order in reorders:
                    await self.problems.set_order(key, order)
                for question_id, fields in question_writes:
                    await self.findings.upsert(question_id, fields)
            except DuplicateKeyError as exc:
                raise TitleTaken() from exc
            if new_colours:
                await self.colours.assign(keys)
            if map_change in ("added", "changed") and self.capability_map is not None:
                await self.capability_map.replace(map_write)
            if catalog_change in ("added", "changed") and self.entity_catalog is not None:
                await self.entity_catalog.replace(catalog_write)
            for question_id, links in link_writes:
                await self.findings.set_links(question_id, links)
            if relations_change in ("added", "changed") and self.relations is not None:
                await self.relations.replace(relations_write)

        return PushReport(
            dry_run=dry_run,
            questions=question_changes,
            problems=problem_changes,
            unchanged_questions=len(iteration.questions) - len(question_writes),
            unchanged_problems=len(iteration.problems) - len(problem_writes),
            moved=len(reorders),
            colours_assigned=len(new_colours),
            keys={p.title: key for key, p in zip(keys, iteration.problems)},
            capability_map=map_change,
            unmapped=unmapped,
            map_stale=map_stale,
            entity_catalog=catalog_change,
            entity_links_changed=len(link_writes),
            relations=relations_change,
            relations_stale=relations_stale,
        )

    async def _relations_plan(
        self, iteration: VaultIteration, pushed: set[str]
    ) -> tuple[str, dict | None, list[str]]:
        """What the push does to the relations: (change, the stored shape to write,
        the stale hub keys a pass without relations leaves stored)."""
        stored = await self.relations.get() if self.relations is not None else None
        if iteration.relations is None:
            stale = sorted({
                k
                for e in (stored or {}).get("hubs") or []
                for k in (e.get("source"), e.get("target"))
                if k not in pushed
            })
            return "none", None, stale
        write = {
            "hubs": [e.model_dump() for e in iteration.relations.hubs],
            "objectives": [e.model_dump() for e in iteration.relations.objectives],
        }
        if stored is None:
            return "added", write, []
        if any(stored.get(f) != write[f] for f in KnowledgeRelationRepository.FIELDS):
            return "changed", write, []
        return "unchanged", write, []

    async def _faults(self, iteration: VaultIteration, stored: dict[str, dict]) -> list[str]:
        faults: list[str] = []
        reserved = rules.reserved_titles()
        ids = [q.question_id for q in iteration.questions]
        ids += [i for p in iteration.problems for i in p.question_ids]
        known = await self.questions.existing_ids(list(dict.fromkeys(ids)))
        problem_titles = {p.title.lower() for p in iteration.problems}

        seen_ids: set[str] = set()
        titles: dict[str, str] = {}
        for q in iteration.questions:
            where = f"question {q.question_id}"
            if q.question_id in seen_ids:
                faults.append(f"{where}: listed twice")
            seen_ids.add(q.question_id)
            if q.question_id not in known:
                faults.append(f"{where}: the bank has no such question")
            faults += [f"{where}: title {q.title!r} {f}" for f in rules.title_faults(q.title)]
            faults += [f"{where}: {f}" for f in rules.tag_faults(q.tags)]
            low = q.title.lower()
            if low in titles:
                faults.append(f"{where}: title {q.title!r} is also question {titles[low]}'s")
            titles.setdefault(low, q.question_id)
            if low in reserved:
                faults.append(f"{where}: title {q.title!r} is the name of a wiki page")
            if low in problem_titles:
                faults.append(f"{where}: title {q.title!r} is also a problem's")
        for question_id, record in stored.items():
            low = (record.get("title") or "").lower()
            if question_id not in seen_ids and low in titles:
                faults.append(
                    f"question {titles[low]}: title {record['title']!r} is stored for "
                    f"question {question_id}"
                )

        seen_titles: set[str] = set()
        seen_keys: set[str] = set()
        for p in iteration.problems:
            where = f"problem {p.title!r}"
            faults += [f"{where}: title {f}" for f in rules.title_faults(p.title)]
            if p.title.lower() in seen_titles:
                faults.append(f"{where}: title used twice")
            seen_titles.add(p.title.lower())
            if p.title.lower() in reserved:
                faults.append(f"{where}: title is the name of a wiki page")
            if p.key is not None:
                if p.key in seen_keys:
                    faults.append(f"{where}: key {p.key!r} used twice")
                seen_keys.add(p.key)
            if not p.question_ids:
                faults.append(f"{where}: lists no question")
            if len(set(p.question_ids)) != len(p.question_ids):
                faults.append(f"{where}: a question is listed twice")
            faults += [
                f"{where}: the bank has no question {i}" for i in p.question_ids if i not in known
            ]
            if any(not s.strip() for s in p.see):
                faults.append(f"{where}: an empty 'see' page")
        return faults

    @staticmethod
    def _keys(iteration: VaultIteration, stored: dict[str, dict]) -> list[str]:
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
