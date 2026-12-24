"""What the vault and its index hold, and (a server that may write) updating the index."""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from claude_exam.rag.embed import EmbedError
from claude_exam.rag.indexer import status_report
from claude_exam.rag.notes import parse_note
from claude_exam.vault_mcp import notes_io
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.models import (
    CatalogOut,
    ChapterOut,
    IndexStatus,
    ObjectiveOut,
    ReindexResult,
)
from claude_exam.vault_mcp.tools.params import READ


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
        ObjectiveOut(title=t, questions=n) for t, n in sorted(per_objective.items()) if t not in known
    ]
    return CatalogOut(
        company=raw.get("company", ""),
        company_intro=raw.get("company_intro", ""),
        stages=[{k: str(v) for k, v in s.items()} for s in raw.get("stages", [])],
        chapters=chapters,
        objectives=objectives,
        categories=dict(sorted(Counter(q.category for q in questions).items())),
        questions=len(questions),
    )


def register(mcp: MCPServer, guard: IndexGuard) -> None:
    @mcp.tool(title="Chapters, stages and objectives", annotations=READ)
    def catalog() -> CatalogOut:
        """The story (company, the stages, the chapters in play order) and the learning
        objectives, with how many question notes each has: the values the chapter and
        objective filters take."""
        return _catalog(guard.vault)

    @mcp.tool(title="Index status", annotations=READ)
    def index_status() -> IndexStatus:
        """What the index holds (files, chunks by kind), which model built it, and which
        vault files changed since."""
        with guard.lock:
            report = status_report(guard.vault, guard.index, guard.embedder.model, guard.embedder.dims)
        return IndexStatus(**report, writes=guard.writes)

    if not guard.writes:
        return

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
        dry_run: Annotated[bool, Field(description="Only say what would change.")] = False,
    ) -> ReindexResult:
        """Bring the index in line with the vault: embeds only the chunks whose text
        changed. Needed after a model change or a chunker bump, which reads do not do."""
        try:
            return ReindexResult(**guard.reindex(rebuild=rebuild, dry_run=dry_run))
        except EmbedError as exc:
            raise ToolError(str(exc)) from exc
