"""Bring the index in line with the vault, doing only what changed.

1. Hash every file in scope (`notes.scan_vault`). A file whose hash is the one stored is
   skipped, unless the chunker changed (`CHUNKER_VERSION`), which re-chunks every file.
2. Chunk the changed files. A question note keeps its `id` as `note_id`, so its chunk ids
   survive a rename or a move.
3. Reuse the stored vector of every chunk whose `chunk_hash` (model, dimensions, text) is
   already in the table; embed only the rest.
4. Write the chunks, delete the chunks the changed files no longer produce and every
   chunk of a file that is gone, then the file hashes (last: a run that dies before it is
   done again next time, with its vectors reused), and rebuild the full-text index.

A different model or dimensions than the index was built with drops it and starts over.
"""

import hashlib
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from claude_exam.rag.chunking import CHUNKER_VERSION, Chunk, chunk_note
from claude_exam.rag.embed import Embedder
from claude_exam.rag.notes import Note, read_note, scan_vault
from claude_exam.rag.store import VaultIndex

logger = logging.getLogger(__name__)


@dataclass
class SyncReport:
    files_seen: int = 0
    files_changed: list[str] = field(default_factory=list)
    files_removed: list[str] = field(default_factory=list)
    chunks_total: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    chunks_deleted: int = 0
    rebuilt: str = ""  # why everything was redone, if it was
    dry_run: bool = False
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.files_changed or self.files_removed)

    def as_dict(self) -> dict:
        return asdict(self) | {"changed": self.changed}


def chunk_hash(model: str, dims: int, text: str) -> str:
    return hashlib.sha256(f"{model}\n{dims}\n{text}".encode()).hexdigest()


def _row(note: Note, chunk: Chunk, digest: str, vector: list[float] | None) -> dict:
    return {
        "id": chunk.id,
        "note_id": note.note_id,
        "path": note.path,
        "kind": note.kind,
        "title": note.title,
        "section": chunk.section,
        "section_kind": chunk.section_kind,
        "option": chunk.option,
        "is_correct": chunk.is_correct,
        "chapter": note.chapter,
        "stage": note.stage,
        "objectives": note.objectives,
        "difficulty": note.difficulty,
        "category": note.category,
        "links": chunk.links,
        "text": chunk.text,
        "chunk_hash": digest,
        "vector": vector,
    }


def _meta_of(embedder: Embedder) -> dict[str, str]:
    return {
        "model": embedder.model,
        "dims": str(embedder.dims),
        "chunker_version": str(CHUNKER_VERSION),
    }


def outdated(meta: dict[str, str], model: str, dims: int) -> tuple[str, bool]:
    """What the next sync must redo for an index built as `meta`: `(rebuild reason,
    re-chunk every file)`. The reason is "" when the model and dimensions still match; an
    empty `meta` (a new index) needs no rebuild but every file chunked."""
    wanted = (model, str(dims))
    have = (meta.get("model"), meta.get("dims"))
    reason = ""
    if meta and have != wanted:
        reason = f"model {have[0]}/{have[1]} → {model}/{dims}"
    rechunk = bool(reason) or meta.get("chunker_version") != str(CHUNKER_VERSION)
    return reason, rechunk


def stale_files(vault: Path, index: VaultIndex) -> tuple[list[str], list[str]]:
    """`(changed or new, removed)` paths, comparing file hashes only (no parsing)."""
    current = scan_vault(vault)
    stored = {p: r["file_hash"] for p, r in index.file_rows().items()}
    changed = [p for p, h in current.items() if stored.get(p) != h]
    return changed, sorted(set(stored) - set(current))


@dataclass
class IndexState:
    """How far the index is behind the vault, without parsing or embedding anything."""

    rebuild: str  # why every vector must be made again ("" when the model still fits)
    rechunk: bool  # every file must be chunked again (a new index or chunker version)
    changed: list[str]
    removed: list[str]

    @property
    def pending(self) -> str:
        """What the next `sync` would do, in words; "" when the index is current."""
        if self.rebuild:
            return f"rebuild: {self.rebuild}"
        if self.rechunk:
            return "re-chunk every file (new index or chunker version)"
        if self.changed or self.removed:
            return "update the changed files"
        return ""


def index_state(vault: Path, index: VaultIndex, model: str, dims: int) -> IndexState:
    rebuild, rechunk = outdated(index.meta(), model, dims)
    changed, removed = stale_files(vault, index)
    return IndexState(rebuild, rechunk, changed, removed)


def status_report(vault: Path, index: VaultIndex, model: str, dims: int) -> dict:
    """What the index holds and what the next `sync` would redo (the CLI's `status`)."""
    state = index_state(vault, index, model, dims)
    rows = index.rows()
    return {
        "vault": str(vault),
        "index": str(index.path),
        "meta": index.meta(),
        "pending": state.pending,
        "settings": {"model": model, "dims": dims},
        "files": len(index.file_rows()),
        "chunks": len(rows),
        "by_kind": dict(Counter(r["kind"] for r in rows)),
        "by_section_kind": dict(Counter(r["section_kind"] for r in rows)),
        "changed_since": state.changed,
        "removed_since": state.removed,
    }


def _claim_ids(
    notes: list[Note], taken: dict[str, str], previous_files: dict[str, dict]
) -> list[str]:
    """Give each note id to one file; another file with the same id is indexed by its
    path (its `note_id` set to it), with a warning. `taken` already holds the ids of the
    unchanged files. Among the changed files, the one that held the id in the index before
    keeps it, so which copy keeps it never depends on path order (after a rebuild or a
    chunker bump every file is changed); a new id goes to the first file by path."""
    held_before = {
        r["note_id"]: path
        for path, r in previous_files.items()
        if r.get("note_id") and r["note_id"] != path
    }
    for note in notes:
        if note.note_id not in taken and held_before.get(note.note_id) == note.path:
            taken[note.note_id] = note.path
    warnings = []
    for note in notes:
        holder = taken.setdefault(note.note_id, note.path)
        if holder != note.path:
            warnings.append(
                f"{note.path}: id {note.note_id} is also {holder}; indexed by path"
            )
            note.note_id = note.path
    return warnings


def sync(
    vault: Path,
    index: VaultIndex,
    embedder: Embedder,
    rebuild: bool = False,
    dry_run: bool = False,
) -> SyncReport:
    started = time.monotonic()
    report = SyncReport(dry_run=dry_run)
    wanted = _meta_of(embedder)
    meta = index.meta()

    reason, rechunk_all = outdated(meta, embedder.model, embedder.dims)
    report.rebuilt = "asked" if rebuild else reason
    rechunk_all = rechunk_all or bool(report.rebuilt)
    # Who held which note id, read before a reset drops it (see `_claim_ids`).
    previous_files = index.file_rows()
    if report.rebuilt and not dry_run:
        index.reset()

    current = scan_vault(vault)
    stored_files = {} if report.rebuilt else previous_files
    report.files_seen = len(current)
    report.files_changed = [
        p
        for p, h in current.items()
        if rechunk_all or stored_files.get(p, {}).get("file_hash") != h
    ]
    report.files_removed = sorted(set(stored_files) - set(current))

    # Note ids that unchanged files hold: a changed file may not take one of them.
    changed_set = set(report.files_changed)
    taken = {
        r["note_id"]: p
        for p, r in stored_files.items()
        if p in current and p not in changed_set
    }

    existing = [] if report.rebuilt else index.rows()
    old_ids = {
        r["id"]
        for r in existing
        if r["path"] in changed_set or r["path"] in report.files_removed
    }
    # A renamed question note: its chunks are stored under the old path but keep their ids.

    notes = [read_note(vault, relpath) for relpath in report.files_changed]
    report.warnings.extend(_claim_ids(notes, taken, previous_files))

    produced: list[tuple[Note, Chunk, str]] = []
    file_rows = []
    for note in notes:
        relpath = note.path
        for chunk in chunk_note(note):
            produced.append(
                (note, chunk, chunk_hash(embedder.model, embedder.dims, chunk.text))
            )
        file_rows.append(
            {"path": relpath, "file_hash": current[relpath], "note_id": note.note_id}
        )

    new_ids = {c.id for _, c, _ in produced}
    stale_ids = old_ids - new_ids
    # Ids of chunks that changed files produce and that still exist under another path
    # (a moved note) are overwritten by the upsert, so nothing of the old path is left.
    reusable = (
        {} if report.rebuilt else index.vectors_by_hash(h for _, _, h in produced)
    )
    to_embed = [(n, c, h) for n, c, h in produced if h not in reusable]
    unique_texts = {h: c.text for _, c, h in to_embed}
    report.chunks_reused = len(produced) - len(to_embed)
    report.chunks_embedded = len(unique_texts)
    report.chunks_deleted = len(stale_ids)

    if dry_run:
        report.chunks_total = (
            len(existing) - len(stale_ids) + len(new_ids - {r["id"] for r in existing})
        )
        report.seconds = round(time.monotonic() - started, 2)
        return report

    if unique_texts:
        hashes = list(unique_texts)
        logger.info("embedding %d chunks with %s", len(hashes), embedder.model)
        vectors = embedder.embed_documents([unique_texts[h] for h in hashes])
        reusable.update(zip(hashes, vectors, strict=True))

    index.upsert_chunks([_row(n, c, h, reusable[h]) for n, c, h in produced])
    index.delete_chunks(stale_ids)
    index.save_files(file_rows)
    index.delete_files(report.files_removed)
    index.set_meta(wanted)
    if report.changed or not index.has_text_index():
        index.rebuild_text_index()
    report.chunks_total = index.count()
    report.seconds = round(time.monotonic() - started, 2)
    logger.info(
        "vault index: %d changed, %d removed, %d embedded, %d reused, %d deleted (%.1fs)",
        len(report.files_changed),
        len(report.files_removed),
        report.chunks_embedded,
        report.chunks_reused,
        report.chunks_deleted,
        report.seconds,
    )
    return report
