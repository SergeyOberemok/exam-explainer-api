"""Finding and comparing notes through the index: search, similar, groups, distances."""

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from claude_exam.rag import distances as rag_distances
from claude_exam.rag import search as rag_search
from claude_exam.rag.embed import EmbedError
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.models import (
    DistancesResult,
    GroupOut,
    GroupsResult,
    HitOut,
    SearchResult,
    SimilarResult,
)
from claude_exam.vault_mcp.tools.params import READ, Chapter, Kind, Objective, SectionKind, WrongOnly


def register(mcp: MCPServer, guard: IndexGuard) -> None:
    @mcp.tool(title="Search the vault", annotations=READ)
    def search(
        query: Annotated[str, Field(min_length=2, description="A question, topic or pasted text.")],
        kind: Kind = None,
        chapter: Chapter = None,
        objective: Objective = None,
        section_kind: SectionKind = None,
        wrong_only: WrongOnly = False,
        mode: Annotated[
            Literal["hybrid", "vector", "text"],
            Field(description="hybrid (keywords and meaning), vector (meaning) or text (keywords)."),
        ] = "hybrid",
        limit: Annotated[int, Field(ge=1, le=50)] = 8,
        chunks: Annotated[bool, Field(description="One hit per matching chunk instead of per note.")] = False,
        full: Annotated[bool, Field(description="The whole chunk text instead of a snippet.")] = False,
    ) -> SearchResult:
        """Find the notes (or chunks) of the vault that match a question or topic.

        One hit per note by default: its best chunk, with how many of its chunks matched.
        Read a hit whole with get_note(path)."""
        with guard.lock:
            prepared = guard.prepare()
            warnings = prepared.warnings
            used = mode
            if used != "text" and prepared.rebuild:
                warnings.append(
                    f"the index was built with another model ({prepared.rebuild}): keyword search only"
                )
                used = "text"

            def run(m: str):
                return rag_search.search(
                    guard.index,
                    guard.embedder,
                    query,
                    kind=kind,
                    chapter=chapter,
                    objective=objective,
                    section_kind=section_kind,
                    wrong_only=wrong_only,
                    limit=limit,
                    mode=m,
                    per_note=not chunks,
                    full=full,
                )

            try:
                hits = run(used)
            except EmbedError as exc:
                warnings.append(f"keyword search only, the query was not embedded: {exc}")
                used = "text"
                hits = run(used)
        return SearchResult(
            hits=[HitOut.of(h) for h in hits],
            mode_used=used,
            index=prepared.info,
            warnings=warnings,
        )

    @mcp.tool(title="Notes similar to a note", annotations=READ)
    def similar(
        ref: Annotated[
            str,
            Field(description="A note's path, question id or title, or a chunk id from search."),
        ],
        kind: Kind = None,
        section_kind: SectionKind = None,
        wrong_only: WrongOnly = False,
        limit: Annotated[int, Field(ge=1, le=50)] = 8,
    ) -> SimilarResult:
        """The notes nearest in meaning to a note (by the mean of its chunks), or the
        chunks nearest to a chunk. section_kind / wrong_only decide which chunks are
        compared on both sides (e.g. wrong_only: near-duplicate wrong answers); kind only
        which notes come back. Uses stored vectors: works without Ollama."""
        with guard.lock:
            prepared = guard.prepare()
            try:
                hits = rag_search.similar(
                    guard.index,
                    ref,
                    kind=kind,
                    section_kind=section_kind,
                    wrong_only=wrong_only,
                    limit=limit,
                )
            except LookupError as exc:
                raise ToolError(str(exc)) from exc
        return SimilarResult(
            hits=[HitOut.of(h) for h in hits],
            index=prepared.info,
            warnings=prepared.warnings,
        )

    @mcp.tool(title="Cluster notes or chunks", annotations=READ)
    def groups(
        level: Annotated[
            Literal["note", "chunk"],
            Field(description="Cluster whole notes, or chunks (e.g. misconceptions)."),
        ] = "note",
        kind: Kind = None,
        chapter: Chapter = None,
        objective: Objective = None,
        section_kind: SectionKind = None,
        wrong_only: WrongOnly = False,
        threshold: Annotated[
            float | None,
            Field(
                ge=-1,
                le=1,
                description="Mean similarity a group keeps; unset: mean + 1.5 std of the pairs.",
            ),
        ] = None,
        min_size: Annotated[int, Field(ge=2)] = 2,
        min_notes: Annotated[int, Field(ge=1, description="Keep only groups spanning this many notes.")] = 1,
        stats_only: Annotated[
            bool, Field(description="Only the similarity spread, to choose a threshold.")
        ] = False,
    ) -> GroupsResult:
        """Clusters by meaning, for analysis across questions. Useful settings:
        level="chunk", section_kind="misconception", min_notes=2: wrong-answer beliefs
        that recur across questions; kind="question": questions by topic across chapters;
        level="chunk", wrong_only=True, threshold≈0.78: near-duplicate questions."""
        with guard.lock:
            prepared = guard.prepare()
            found, stats = rag_search.groups(
                guard.index,
                level=level,
                kind=kind,
                chapter=chapter,
                objective=objective,
                section_kind=section_kind,
                wrong_only=wrong_only,
                threshold=threshold,
                min_size=min_size,
                min_notes=min_notes,
            )
        return GroupsResult(
            groups=[]
            if stats_only
            else [
                GroupOut(
                    size=g.size,
                    cohesion=g.cohesion,
                    members=[HitOut.of(h) for h in g.members],
                )
                for g in found
            ],
            stats={k: float(v) for k, v in stats.items()},
            index=prepared.info,
            warnings=prepared.warnings,
        )

    @mcp.tool(title="How near groups are", annotations=READ)
    def distances(
        by: Annotated[
            Literal["problem", "capability", "domain", "category", "objective", "chapter", "entity"],
            Field(
                description="problem: hubs of Wiki/problems.json over their questions; "
                "domain / capability: the capability map over its hubs; category, "
                "objective (main), chapter: over question notes; entity: the cards' cast "
                "members (section_kind 'action': their actions) by the catalog entity "
                "they are drawn as (Wiki/entities.json), placements for undrawn ones."
            ),
        ] = "problem",
        section_kind: SectionKind = None,
        wrong_only: WrongOnly = False,
        group: Annotated[str | None, Field(description="Only what concerns this group (its title).")] = None,
        nearest: Annotated[int, Field(ge=1, le=10)] = 3,
        limit: Annotated[int, Field(ge=1, le=200, description="Most misfits and pairs returned.")] = 30,
    ) -> DistancesResult:
        """How near or far apart the vault's groups are: each group's cohesion and nearest
        groups, members nearer another group than their own (with themselves left out of
        their own: `misfits`), the closest group pairs (merge or contrast candidates) and
        the nearest groups of each ungrouped item (`no_close_group` when none is close).
        section_kind="case" or "answer" compares by the problem posed; "option" or
        "misconception" by shared distractors. Suggestions only: read before acting."""
        with guard.lock:
            prepared = guard.prepare()
            try:
                report = rag_distances.distances(
                    guard.index,
                    guard.vault,
                    by=by,
                    section_kind=section_kind,
                    wrong_only=wrong_only,
                    group=group,
                    nearest=nearest,
                    limit=limit,
                )
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
        return DistancesResult(**report.as_dict(), index=prepared.info, warnings=prepared.warnings)
