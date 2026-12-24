"""Reading one note or one question's export whole, and (a server that may write) recording
what the user said about a question."""

from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from claude_exam.vault_mcp import notes_io
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.models import (
    NoteOut,
    RawOut,
)
from claude_exam.vault_mcp.tools.params import READ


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


def register(mcp: MCPServer, guard: IndexGuard) -> None:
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
        return _note_out(guard.vault, _resolve(guard.vault, ref), sections)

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
            question_id, path, data = notes_io.read_raw(guard.vault, ref)
            chosen = notes_io.select_fields(data, fields) if fields else data
        except notes_io.NoteError as exc:
            raise ToolError(str(exc)) from exc
        return RawOut(id=question_id, path=path, keys=list(data), data=chosen)

    if not guard.writes:
        return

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
        status: Annotated[Literal["new", "reviewed"] | None, Field(description="Review state.")] = None,
        note: Annotated[
            str | None,
            Field(description="Appended as a dated bullet under `##### Notes`; earlier notes stay."),
        ] = None,
    ) -> NoteOut:
        """Record what the user said about a question note: a rating, a status, a note.
        Only values the user stated; never invent them. Changes only those lines of the
        file. Returns the note's properties and its Notes section."""
        relpath = _resolve(guard.vault, ref)
        with guard.lock:
            try:
                notes_io.update_note(guard.vault, relpath, rating=rating, status=status, note=note)
            except notes_io.NoteError as exc:
                raise ToolError(str(exc)) from exc
        out = _note_out(guard.vault, relpath)
        if "Notes" in out.headings:
            out.markdown = notes_io.select_sections(
                notes_io.read_note(guard.vault, relpath)[0].body, ["Notes"]
            )
        else:
            out.markdown = ""
        return out
