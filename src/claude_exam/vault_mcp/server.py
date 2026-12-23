"""The `claude-exam-vault` MCP server: retrieval over the study vault
(`../claude-exam-questions`) through the vault index (`claude_exam.rag`), plus reading
notes whole and, with `allow_writes`, the edits the vault allows by hand.

Retrieval only: no model is asked here; the calling Claude reads and reasons. Built by
`build_server` so that tests can give it a made-up vault and embedder.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from claude_exam.rag import distances as rag_distances
from claude_exam.rag import search as rag_search
from claude_exam.rag.embed import Embedder, EmbedError
from claude_exam.rag.indexer import status_report
from claude_exam.rag.notes import parse_note
from claude_exam.rag.store import VaultIndex
from claude_exam.vault_mcp import graph_view, notes_io
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.models import (
    CatalogOut,
    ChapterOut,
    DistancesResult,
    GroupOut,
    GroupsResult,
    HitOut,
    IndexStatus,
    NoteOut,
    ObjectiveOut,
    RawOut,
    ReindexResult,
    SearchResult,
    SimilarResult,
)

INSTRUCTIONS = """\
The study vault of a Claude certification exam question bank, and of the game built on it
(a story: one company, a chapter per exam scenario, five stages per chapter).

Kinds of notes: `question` (one per exam question: scenario, question, answers, the key
and explanation, why each wrong answer is wrong with its misconception, and the game
play-through: briefing, map, strategies played out, resolution, win/fail lines),
`objective` and `chapter` pages, `problem` (a hub for one problem that recurs across
chapters, listing the questions that pose it), `story`, `synthesis` (analyses written
over the questions), `campaign` (a section played as one story: its path and the links
between its questions), `overview` and `index`.

Use `search` first (hybrid keyword + meaning, one hit per note), then `get_note` on a
hit's `path` to read it (`sections` keeps only some headings, e.g. ["Play-through"]).
`similar` finds the notes nearest to one; `groups` clusters notes or wrong-answer
beliefs across questions; `distances` measures how near the problem hubs, capability-map
domains, categories, objectives or chapters are (cohesion, misfits, closest pairs, where
ungrouped items would go); `catalog` lists chapters, stages and objectives with counts
(their titles are the `chapter` / `objective` filters). `graph` shows the curated
relations around a hub or objective (or a summary), a hub's nearest unrelated hubs and
its place on each chapter route, or a question's links to other questions (the doors the
game offers, with their reasons); `route` walks one chapter's problem hubs in the order the
game serves them (what each needs first, then learning tier, then stage), or sums up all
chapters' routes.
`get_raw` gives one question as
structured JSON, as exported from the database (key, objectives, story, and the game
play-through under `game`).

Question notes and their exports hold the answer key. Each response's `index` says whether the index is
behind the vault; `warnings` say when a search fell back to keywords only.
"""

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Kind = Annotated[
    str | None,
    Field(
        description="question, objective, chapter, problem, story, campaign, synthesis, overview or index"
    ),
]
SectionKind = Annotated[
    str | None,
    Field(
        description="Chunk kind: case, answer, option, misconception, explainer (the question in "
        "simple words), playthrough, "
        "resolution, notes, overview, section or synthesis; entity or action for the "
        "cards' cast members and actions (left out unless asked for)"
    ),
]
WrongOnly = Annotated[
    bool, Field(description="Only wrong answer options (their text, why wrong, misconception).")
]
Chapter = Annotated[str | None, Field(description="A chapter title, as `catalog` lists.")]
Objective = Annotated[
    str | None, Field(description="An objective title, as `catalog` lists.")
]


def _catalog(vault: Path) -> CatalogOut:
    raw_path = vault / "raw" / "_catalog.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.is_file() else {}
    questions = [
        parse_note(p, notes_io.read_text(vault, p))
        for p in notes_io.note_paths(vault)
        if p.startswith("Questions/")
    ]
    per_chapter = Counter(q.chapter for q in questions if q.chapter)
    per_stage: dict[str, Counter] = {}
    for q in questions:
        if q.chapter:
            per_stage.setdefault(q.chapter, Counter())[q.stage or "?"] += 1
    per_objective = Counter(o for q in questions for o in q.objectives)

    chapters = [
        ChapterOut(
            key=s.get("key", ""),
            title=s.get("title", ""),
            district=s.get("district", ""),
            intro=s.get("intro", ""),
            questions=per_chapter.get(s.get("title", ""), 0),
            by_stage=dict(per_stage.get(s.get("title", ""), {})),
        )
        for s in raw.get("scenarios", [])
    ]
    known = {c.title for c in chapters}
    chapters += [
        ChapterOut(title=t, questions=n, by_stage=dict(per_stage[t]))
        for t, n in sorted(per_chapter.items())
        if t not in known
    ]
    objectives = [
        ObjectiveOut(
            key=o.get("key", ""),
            title=o.get("title", ""),
            section=o.get("section", ""),
            statement=o.get("statement", ""),
            questions=per_objective.get(o.get("title", ""), 0),
        )
        for o in raw.get("objectives", [])
    ]
    known = {o.title for o in objectives}
    objectives += [
        ObjectiveOut(title=t, questions=n)
        for t, n in sorted(per_objective.items())
        if t not in known
    ]
    return CatalogOut(
        company=raw.get("company", ""),
        company_intro=raw.get("company_intro", ""),
        stages=[
            {k: str(v) for k, v in s.items()} for s in raw.get("stages", [])
        ],
        chapters=chapters,
        objectives=objectives,
        categories=dict(sorted(Counter(q.category for q in questions).items())),
        questions=len(questions),
    )


def _note_out(vault: Path, relpath: str, sections: list[str] | None = None) -> NoteOut:
    note, meta = notes_io.read_note(vault, relpath)
    try:
        body = notes_io.select_sections(note.body, sections) if sections else note.body
    except notes_io.NoteError as exc:
        raise ToolError(str(exc)) from exc
    return NoteOut(
        path=note.path,
        note_id=note.note_id,
        kind=note.kind,
        title=note.title,
        frontmatter=meta,
        headings=notes_io.headings(note.body),
        markdown=body.strip() + "\n",
    )


def _resolve(vault: Path, ref: str) -> str:
    try:
        return notes_io.resolve_note(vault, ref)
    except notes_io.NoteError as exc:
        raise ToolError(str(exc)) from exc


def build_server(
    vault: Path,
    index: VaultIndex,
    embedder: Embedder,
    *,
    allow_writes: bool = False,
) -> MCPServer:
    guard = IndexGuard(vault, index, embedder, writes=allow_writes)
    mcp = MCPServer(
        "claude-exam-vault",
        log_level="WARNING",
        instructions=INSTRUCTIONS
        + (
            "\nThis server may write: `update_note` records the user's own rating, "
            "status or note on a question note (never invent them); `reindex` updates "
            "the index.\n"
            if allow_writes
            else ""
        ),
    )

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
        chunks: Annotated[
            bool, Field(description="One hit per matching chunk instead of per note.")
        ] = False,
        full: Annotated[
            bool, Field(description="The whole chunk text instead of a snippet.")
        ] = False,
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
                    f"the index was built with another model ({prepared.rebuild}): "
                    "keyword search only"
                )
                used = "text"

            def run(m: str):
                return rag_search.search(
                    index,
                    embedder,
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
                    index,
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
        min_notes: Annotated[
            int, Field(ge=1, description="Keep only groups spanning this many notes.")
        ] = 1,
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
                index,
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
        group: Annotated[
            str | None, Field(description="Only what concerns this group (its title).")
        ] = None,
        nearest: Annotated[int, Field(ge=1, le=10)] = 3,
        limit: Annotated[
            int, Field(ge=1, le=200, description="Most misfits and pairs returned.")
        ] = 30,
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
                    index,
                    vault,
                    by=by,
                    section_kind=section_kind,
                    wrong_only=wrong_only,
                    group=group,
                    nearest=nearest,
                    limit=limit,
                )
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
        return DistancesResult(
            **report.as_dict(), index=prepared.info, warnings=prepared.warnings
        )

    @mcp.tool(title="Read a note", annotations=READ)
    def get_note(
        ref: Annotated[
            str,
            Field(description="A vault path (from a hit), a question id, a chunk id or a title."),
        ],
        sections: Annotated[
            list[str] | None,
            Field(
                description="Only these headings with their subsections, e.g. "
                '["Question", "Answer"] or ["Play-through"]; `headings` lists them all.'
            ),
        ] = None,
    ) -> NoteOut:
        """One note of the vault: its properties (frontmatter) and markdown. Read from the
        file, so it is current even when the index is behind."""
        return _note_out(vault, _resolve(vault, ref), sections)

    @mcp.tool(title="Read a question's export", annotations=READ)
    def get_raw(
        ref: Annotated[
            str,
            Field(description="A question id, a chunk id, or a question note's path or title."),
        ],
        fields: Annotated[
            list[str] | None,
            Field(
                description='Only these top-level fields, e.g. ["game"] or ["answers", '
                '"correct_response"]; `keys` lists them all.'
            ),
        ] = None,
    ) -> RawOut:
        """One question as structured JSON, from the vault's `raw/` export of the database:
        the question with its key and feedback, objectives and misconceptions, the story and
        the game play-through (`game`, null when the question has none). Use get_note to read
        it as prose. Holds the answer key."""
        try:
            question_id, path, data = notes_io.read_raw(vault, ref)
            chosen = notes_io.select_fields(data, fields) if fields else data
        except notes_io.NoteError as exc:
            raise ToolError(str(exc)) from exc
        return RawOut(id=question_id, path=path, keys=list(data), data=chosen)

    @mcp.tool(title="The knowledge graph around a hub, objective or question", annotations=READ)
    def graph(
        ref: Annotated[
            str | None,
            Field(description="A problem hub or learning objective, by key or title, or a question, by id or note title; omit for a summary."),
        ] = None,
        reviewed_only: Annotated[
            bool, Field(description="Only reviewed relations (what the game may use).")
        ] = False,
    ) -> graph_view.GraphNodeOut | graph_view.GraphQuestionOut | graph_view.GraphSummaryOut:
        """The curated relations between problem hubs and between learning objectives
        (Wiki/relations.json, as the vault holds them, proposed ones included), seen from
        one hub or objective: each relation with its type, direction, why, status and
        evidence; a hub's nearest other hubs by the bank's own signals (confusions between
        their wrong answers, shared main objectives) and whether a relation joins them; its
        questions per chapter; its learning tier; its place on each chapter route. A question
        instead gives its links to other questions (the doors the game offers after an answer:
        type, line, why, the audit's verdict, whether the game serves it), the ones the audit
        dropped, its case (inputs and outputs), its explainer (the question in simple
        words, where written) and its place on a campaign: start here when a
        door in the game looks wrong. Without `ref`: counts by type and status,
        the objective tiers, any cycle, the hubs no relation touches, and the consistency
        findings (faults to fix before a push, warnings for the review), and the question links by type. The whys name fixes:
        study material, like the hubs' synthesis."""
        try:
            if ref:
                try:
                    return graph_view.node_view(vault, ref, reviewed_only)
                except graph_view.GraphRefError:
                    if question := graph_view.question_view(vault, ref):
                        return question
                    raise
            return graph_view.summary_view(vault, reviewed_only)
        except graph_view.GraphRefError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(title="A chapter's route through its problem hubs", annotations=READ)
    def route(
        chapter: Annotated[
            str | None,
            Field(description="A chapter, by key or title (as `catalog` lists); omit for every chapter in brief."),
        ] = None,
        reviewed_only: Annotated[
            bool,
            Field(description="True (default): the route the game serves; false: a preview with the proposed relations too."),
        ] = True,
    ) -> graph_view.RouteOut | graph_view.RoutesSummaryOut:
        """The memory palace's walk through a chapter (knowledge graph phase 4, the code
        behind the game's /v2/game/routes/{chapter}): its problem hubs as stations, in a
        topological order of the relations between them (REQUIRES and ADVANCED_OF put the
        target first, LEADS_TO the source), ties by learning tier, then stage, then vault
        order; each station's questions there, tier, stage and the other chapters that hold
        it; the relations joining two stations with their why; the chapter's questions in no
        hub. Without `chapter`: each route's size and first stations, the chapters with one
        station or none, the hubs on no route. Use it to plan a study order, or to check
        that a relation under review orders the walk as it should. The whys name fixes:
        study material."""
        try:
            if chapter:
                return graph_view.route_view(vault, chapter, reviewed_only)
            return graph_view.routes_summary(vault, reviewed_only)
        except graph_view.GraphRefError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(title="Chapters, stages and objectives", annotations=READ)
    def catalog() -> CatalogOut:
        """The story (company, the stages, the chapters in play order) and the learning
        objectives, with how many question notes each has: the values the chapter and
        objective filters take."""
        return _catalog(vault)

    @mcp.tool(title="Index status", annotations=READ)
    def index_status() -> IndexStatus:
        """What the index holds (files, chunks by kind), which model built it, and which
        vault files changed since."""
        with guard.lock:
            report = status_report(vault, index, embedder.model, embedder.dims)
        return IndexStatus(**report, writes=allow_writes)

    if not allow_writes:
        return mcp

    @mcp.tool(
        title="Record a rating, status or note",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    def update_note(
        ref: Annotated[str, Field(description="A question note's path, id or title.")],
        rating: Annotated[
            int | None,
            Field(ge=0, le=100, description="How well the user understands it, 0-100; overwrites."),
        ] = None,
        status: Annotated[
            Literal["new", "reviewed"] | None, Field(description="Review state.")
        ] = None,
        note: Annotated[
            str | None,
            Field(description="Appended as a dated bullet under `##### Notes`; earlier notes stay."),
        ] = None,
    ) -> NoteOut:
        """Record what the user said about a question note: a rating, a status, a note.
        Only values the user stated; never invent them. Changes only those lines of the
        file. Returns the note's properties and its Notes section."""
        relpath = _resolve(vault, ref)
        with guard.lock:
            try:
                notes_io.update_note(
                    vault, relpath, rating=rating, status=status, note=note
                )
            except notes_io.NoteError as exc:
                raise ToolError(str(exc)) from exc
        out = _note_out(vault, relpath)
        if "Notes" in out.headings:
            out.markdown = notes_io.select_sections(
                notes_io.read_note(vault, relpath)[0].body, ["Notes"]
            )
        else:
            out.markdown = ""
        return out

    @mcp.tool(
        title="Update the index",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    def reindex(
        rebuild: Annotated[
            bool, Field(description="Drop the index and embed everything again (slow).")
        ] = False,
        dry_run: Annotated[
            bool, Field(description="Only say what would change.")
        ] = False,
    ) -> ReindexResult:
        """Bring the index in line with the vault: embeds only the chunks whose text
        changed. Needed after a model change or a chunker bump, which reads do not do."""
        try:
            return ReindexResult(**guard.reindex(rebuild=rebuild, dry_run=dry_run))
        except EmbedError as exc:
            raise ToolError(str(exc)) from exc

    return mcp
