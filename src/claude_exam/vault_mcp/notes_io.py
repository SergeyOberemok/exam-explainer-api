"""Vault notes as files: finding one by id, path or title, reading it whole or by section,
and the few edits the vault allows by hand on a question note (`rating`, `status`, a
trailing `##### Notes` section; see the vault's `CLAUDE.md`).

`raw/<id>.json`, the export a question note is rendered from, is read here too.

Needs no index: a note can be read even when the index is behind or Ollama is down. The
edits change only their own lines, so every other byte of the file stays as it was, and
`import_raw.py --force` keeps all three (it keeps `rating`, `status` and the Notes).
"""

import json
import re
from datetime import date
from pathlib import Path

from claude_exam.rag.chunking import sections
from claude_exam.rag.notes import Note, in_scope, link_target, parse_note, split_frontmatter

STATUSES = ("new", "reviewed")
# The note's closing sections: deep headings (`#####`) that belong to no section above
# them, so a selected section ends where they start.
TRAILING = {"references", "notes"}

_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
# `[^\r\n]*`, not `.*`: a CRLF file keeps its `\r`.
_RATING = re.compile(r"^rating:[^\r\n]*", re.MULTILINE)
_STATUS = re.compile(r"^status:[^\r\n]*", re.MULTILINE)
_LEVEL = re.compile(r"^level:[^\r\n]*", re.MULTILINE)
_HEADING = re.compile(r"^#{1,6}[ \t]+\S", re.MULTILINE)
_NOTES_HEADING = re.compile(r"^#{1,6}[ \t]+Notes[ \t]*\r?$", re.MULTILINE)
# A question id as a file name in `raw/`: no separators, and never `_catalog` / `_problems`.
_RAW_ID = re.compile(r"[0-9A-Za-z][0-9A-Za-z_-]*")


class NoteError(LookupError):
    """A note that cannot be found, is ambiguous, or may not be changed this way."""


def note_paths(vault: Path) -> list[str]:
    """Vault-relative paths of the notes in scope (question notes, wiki pages, index)."""
    return sorted(
        rel
        for path in vault.rglob("*.md")
        if path.is_file() and in_scope(rel := path.relative_to(vault).as_posix())
    )


def read_text(vault: Path, relpath: str) -> str:
    return (vault / relpath).read_bytes().decode("utf-8")


def resolve_note(vault: Path, ref: str) -> str:
    """The vault path of the note `ref` names: a vault path (with or without `.md`), a
    question's `id`, a chunk id (`<note id>#...`, as search returns) or a title / file
    name (case-insensitive). Raises `NoteError`."""
    ref = ref.strip().replace("\\", "/")
    if not ref:
        raise NoteError("name a note: its path, id or title")
    paths = note_paths(vault)
    candidates = [ref, ref.split("#", 1)[0]]
    for candidate in candidates:
        for wanted in (candidate, candidate + ".md"):
            if wanted in paths:
                return wanted
        lower = {p.lower(): p for p in paths}
        for wanted in (candidate.lower(), candidate.lower() + ".md"):
            if wanted in lower:
                return lower[wanted]
    notes = [parse_note(p, read_text(vault, p)) for p in paths]
    for candidate in candidates:
        by_id = [n.path for n in notes if n.kind == "question" and n.note_id == candidate]
        if by_id:
            return by_id[0]
    key = ref.lower()
    found = sorted(
        {n.path for n in notes if key in (n.title.lower(), Path(n.path).stem.lower())}
    )
    if len(found) > 1:
        raise NoteError(
            f"{ref!r} is the title of {len(found)} notes; name one by path: "
            + ", ".join(found)
        )
    if found:
        return found[0]
    raise NoteError(f"no note in the vault is {ref!r} (a path, question id or title)")


def _flat(value: object) -> object:
    """Frontmatter values with wikilinks as their target names."""
    if isinstance(value, list):
        return [_flat(v) for v in value]
    if isinstance(value, dict):
        return {k: _flat(v) for k, v in value.items()}
    if isinstance(value, str):
        return link_target(value)
    if isinstance(value, (date,)):
        return value.isoformat()
    return value


def read_note(vault: Path, relpath: str) -> tuple[Note, dict]:
    text = read_text(vault, relpath).replace("\r\n", "\n")
    meta, _ = split_frontmatter(text)
    return parse_note(relpath, text), {k: _flat(v) for k, v in meta.items()}


def headings(body: str) -> list[str]:
    return [s.heading for s in sections(body) if s.level]


def select_sections(body: str, wanted: list[str]) -> str:
    """The sections whose heading is one of `wanted` (case-insensitive), each with the
    subsections under it, in note order. Raises `NoteError` for a heading the note lacks."""
    keys = {w.strip().lower() for w in wanted if w.strip()}
    cut = sections(body)
    present = {s.heading.lower() for s in cut if s.level}
    missing = sorted(keys - present)
    if missing:
        raise NoteError(
            f"the note has no section {', '.join(repr(m) for m in missing)}; it has: "
            + ", ".join(s.heading for s in cut if s.level)
        )
    out: list[str] = []
    open_level = 0  # the level of the section being copied, 0 when none
    for section in cut[1:]:
        trailing = section.heading.lower() in TRAILING
        if open_level and (section.level <= open_level or trailing):
            open_level = 0
        if not open_level and section.heading.lower() in keys:
            open_level = section.level
        if open_level:
            out.append(f"{'#' * section.level} {section.heading}")
            out.extend(section.lines)
    return "\n".join(out).strip() + "\n"


# The export a question note is rendered from


def _raw_path(vault: Path, question_id: str) -> str | None:
    relpath = f"raw/{question_id}.json"
    if _RAW_ID.fullmatch(question_id) and (vault / relpath).is_file():
        return relpath
    return None


def read_raw(vault: Path, ref: str) -> tuple[str, str, dict]:
    """The question id, vault path and content of the export of the question `ref` names:
    a question id or chunk id (no note needed), or a question note's path or title. Raises
    `NoteError`."""
    question_id = ref.strip().split("#", 1)[0]
    relpath = _raw_path(vault, question_id)
    if not relpath:
        note_path = resolve_note(vault, ref)
        note = parse_note(note_path, read_text(vault, note_path))
        if note.kind != "question":
            raise NoteError(f"{note_path} is not a question note; only questions have an export")
        question_id = note.note_id
        relpath = _raw_path(vault, question_id)
        if not relpath:
            raise NoteError(f"raw/ has no export of {note_path}")
    try:
        data = json.loads(read_text(vault, relpath))
    except ValueError as exc:
        raise NoteError(f"{relpath} is not valid JSON: {exc}") from exc
    return question_id, relpath, data


def select_fields(data: dict, wanted: list[str]) -> dict:
    """The top-level fields of an export named in `wanted`, in the export's order. Raises
    `NoteError` for a field it lacks."""
    keys = {w.strip() for w in wanted if w.strip()}
    missing = sorted(keys - set(data))
    if missing:
        raise NoteError(
            f"the export has no field {', '.join(repr(m) for m in missing)}; it has: "
            + ", ".join(data)
        )
    return {k: v for k, v in data.items() if k in keys}


# Edits (question notes only)


def _question(vault: Path, relpath: str) -> Path:
    if not relpath.startswith("Questions/"):
        raise NoteError(
            f"{relpath} is not a question note; only question notes take a rating, "
            "a status or notes"
        )
    path = (vault / relpath).resolve()
    if vault.resolve() not in path.parents:
        raise NoteError(f"{relpath} is outside the vault")
    return path


def _set_property(text: str, line: re.Pattern, value: str, after: re.Pattern) -> str:
    """Overwrite the frontmatter line `line` matches, or add it after the one `after`
    matches (else at the end of the frontmatter)."""
    fm = _FRONTMATTER.match(text)
    if not fm:
        raise NoteError("the note has no frontmatter")
    block = fm.group(1)
    newline = "\r\n" if "\r\n" in block else "\n"
    current = line.search(block)
    if current:
        block = block[: current.start()] + value + block[current.end() :]
    else:
        anchor = after.search(block)
        at = anchor.end() if anchor else len(block)
        block = block[:at] + newline + value + block[at:]
    return text[: fm.start(1)] + block + text[fm.end(1) :]


def set_rating(text: str, rating: int) -> str:
    if not 0 <= rating <= 100:
        raise NoteError(f"rating must be between 0 and 100, not {rating}")
    return _set_property(text, _RATING, f"rating: {rating}", _STATUS)


def set_status(text: str, status: str) -> str:
    if status not in STATUSES:
        raise NoteError(f"status must be one of {', '.join(STATUSES)}, not {status!r}")
    return _set_property(text, _STATUS, f"status: {status}", _LEVEL)


def append_note(text: str, note: str, today: str | None = None) -> str:
    """Add `- **<date>**: <note>` to the `Notes` section, creating it at the end of the
    note when there is none. Earlier notes are never changed."""
    line = " ".join(note.split())
    if not line:
        raise NoteError("the note is empty")
    newline = "\r\n" if "\r\n" in text else "\n"
    entry = f"- **{today or date.today().isoformat()}**: {line}"
    heading = _NOTES_HEADING.search(text)
    if not heading:
        return text.rstrip("\r\n") + f"{newline}{newline}##### Notes{newline}{entry}{newline}"
    following = _HEADING.search(text, heading.end())
    end = following.start() if following else len(text)
    section = text[heading.end() : end].rstrip("\r\n")
    tail = f"{newline}{newline}" if following else newline
    return text[: heading.end()] + section + newline + entry + tail + text[end:]


def update_note(
    vault: Path,
    relpath: str,
    *,
    rating: int | None = None,
    status: str | None = None,
    note: str | None = None,
    today: str | None = None,
) -> None:
    if rating is None and status is None and not (note or "").strip():
        raise NoteError("give at least one of rating, status or note")
    path = _question(vault, relpath)
    text = path.read_bytes().decode("utf-8")
    if rating is not None:
        text = set_rating(text, rating)
    if status is not None:
        text = set_status(text, status)
    if note and note.strip():
        text = append_note(text, note, today)
    path.write_bytes(text.encode("utf-8"))
