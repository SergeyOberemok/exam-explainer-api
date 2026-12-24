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

The parts: `push_check.py` (what is wrong with the pass), `push_plan.py` (what it changes),
and `FindingsService.push`, which reads what is stored and makes the writes.
"""

from pymongo.errors import DuplicateKeyError

from claude_exam.api.findings.errors import FindingInvalid, ProblemNotFound, TitleTaken
from claude_exam.api.findings.push_check import pass_faults
from claude_exam.api.findings.push_plan import PushPlan, Stored, plan_push, problem_keys, refs_of
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.findings.schemas import (
    ProblemGroup,
    ProblemGroupList,
    ProblemRef,
    PushReport,
    QuestionFindings,
    VaultIteration,
)
from claude_exam.api.questions.errors import QuestionNotFound
from claude_exam.api.questions.repository import QuestionRepository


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
        stored = await self._stored()
        keys = problem_keys(iteration, stored.problems)
        key_of_ref = refs_of(iteration, keys)
        known = await self.questions.existing_ids(_named_ids(iteration))
        faults = pass_faults(iteration, stored.findings, stored.entity_catalog, set(known), keys, key_of_ref)
        if faults:
            raise FindingInvalid(faults)
        plan = plan_push(iteration, keys, key_of_ref, stored, dry_run)
        if not dry_run:
            await self._write(plan)
        return plan.report

    async def _stored(self) -> Stored:
        return Stored(
            findings=await self.findings.all(),
            problems={p["key"]: p for p in await self.problems.all()},
            colours=await self.colours.all() if self.colours is not None else None,
            capability_map=await self.capability_map.get() if self.capability_map is not None else None,
            entity_catalog=await self.entity_catalog.get() if self.entity_catalog is not None else None,
            relations=await self.relations.get() if self.relations is not None else None,
        )

    async def _write(self, plan: PushPlan) -> None:
        # Titles are unique (without case), so a pass may swap two or hand one on: the
        # renamed documents give up their old titles first, then take the new ones. A
        # push cut off in between leaves them without a title; the next one sets it.
        try:
            await self.problems.delete(plan.removed)
            await self.problems.clear_titles(plan.problems.renamed)
            await self.findings.clear_titles(plan.questions.renamed)
            for key, fields in plan.problems.writes:
                await self.problems.upsert(key, fields)
            for key, order in plan.problems.reorders:
                await self.problems.set_order(key, order)
            for question_id, fields in plan.questions.writes:
                await self.findings.upsert(question_id, fields)
        except DuplicateKeyError as exc:
            raise TitleTaken() from exc
        if plan.colour_keys and self.colours is not None:
            await self.colours.assign(plan.colour_keys)
        if plan.capability_map.write is not None and self.capability_map is not None:
            await self.capability_map.replace(plan.capability_map.write)
        if plan.entity_catalog.write is not None and self.entity_catalog is not None:
            await self.entity_catalog.replace(plan.entity_catalog.write)
        for question_id, links in plan.links:
            await self.findings.set_links(question_id, links)
        if plan.relations.write is not None and self.relations is not None:
            await self.relations.replace(plan.relations.write)


def _named_ids(iteration: VaultIteration) -> list[str]:
    """The questions the pass names, each once."""
    ids = [q.question_id for q in iteration.questions]
    ids += [i for p in iteration.problems for i in p.question_ids]
    ids += [q.question_id for q in iteration.entity_links or []]
    return list(dict.fromkeys(ids))
