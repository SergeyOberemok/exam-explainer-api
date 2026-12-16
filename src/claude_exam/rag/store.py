"""The LanceDB tables behind the vault index; the only code that touches them.

- `chunks`: one row per chunk: where it comes from (`note_id`, `path`, `kind`, `title`,
  `section`, `section_kind`, `option`, `is_correct`), the note's filter fields
  (`chapter`, `stage`, `objectives`, `difficulty`, `category`), `links`, `text`,
  `chunk_hash` (model, dimensions and text: equal hash, reusable vector) and `vector`.
  A full-text index on `text` serves keyword and hybrid search.
- `files`: `path`, `file_hash`, `note_id` of every indexed file: what `indexer.sync`
  compares the vault with.
- `meta`: `key` / `value` pairs: the model, the dimensions and the chunker version the
  rows were made with.

A few hundred rows: vector search is exact (no ANN index) and diffs read whole tables.
"""

from collections.abc import Iterable
from pathlib import Path

import lancedb
import pyarrow as pa
from lancedb.index import FTS

CHUNKS = "chunks"
FILES = "files"
META = "meta"

FILES_SCHEMA = pa.schema(
    [
        pa.field("path", pa.string()),
        pa.field("file_hash", pa.string()),
        pa.field("note_id", pa.string()),
    ]
)
META_SCHEMA = pa.schema([pa.field("key", pa.string()), pa.field("value", pa.string())])

# Columns read when the vector is not needed.
INFO_COLUMNS = [
    "id",
    "note_id",
    "path",
    "kind",
    "title",
    "section",
    "section_kind",
    "option",
    "is_correct",
    "chapter",
    "stage",
    "objectives",
    "difficulty",
    "category",
    "links",
    "text",
    "chunk_hash",
]


def chunks_schema(dims: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("note_id", pa.string()),
            pa.field("path", pa.string()),
            pa.field("kind", pa.string()),
            pa.field("title", pa.string()),
            pa.field("section", pa.string()),
            pa.field("section_kind", pa.string()),
            pa.field("option", pa.string()),
            pa.field("is_correct", pa.bool_()),
            pa.field("chapter", pa.string()),
            pa.field("stage", pa.string()),
            pa.field("objectives", pa.list_(pa.string())),
            pa.field("difficulty", pa.int32()),
            pa.field("category", pa.string()),
            pa.field("links", pa.list_(pa.string())),
            pa.field("text", pa.string()),
            pa.field("chunk_hash", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dims)),
        ]
    )


def sql_str(value: str) -> str:
    """A SQL string literal: quotes doubled (titles contain apostrophes)."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_in(column: str, values: Iterable[str]) -> str:
    return f"{column} IN ({', '.join(sql_str(v) for v in values)})"


def where_of(
    kind: str | None = None,
    chapter: str | None = None,
    objective: str | None = None,
    section_kind: str | None = None,
    path: str | None = None,
    wrong_only: bool = False,
) -> str | None:
    """The filter of a search, `None` when there is none. Empty strings mean "any".
    The `entity` rows (cards' cast members and actions, from the raw exports) are left
    out unless asked for by `kind` or by their `section_kind` (`entity`, `action`)."""
    parts = []
    if kind:
        parts.append(f"kind = {sql_str(kind)}")
    elif section_kind not in ("entity", "action") and not path:
        parts.append("kind != 'entity'")
    if chapter:
        parts.append(f"chapter = {sql_str(chapter)}")
    if objective:
        parts.append(f"array_has(objectives, {sql_str(objective)})")
    if section_kind:
        parts.append(f"section_kind = {sql_str(section_kind)}")
    if path:
        parts.append(f"path = {sql_str(path)}")
    if wrong_only:
        parts.append("section_kind = 'option' AND is_correct = false")
    return " AND ".join(parts) or None


class VaultIndex:
    def __init__(self, path: Path, dims: int) -> None:
        self.path = Path(path)
        self.dims = dims
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.path))

    # tables

    def _table(self, name: str, schema: pa.Schema):
        if name in self._names():
            return self.db.open_table(name)
        return self.db.create_table(name, schema=schema)

    def _names(self) -> set[str]:
        return set(self.db.list_tables().tables)

    @property
    def chunks(self):
        return self._table(CHUNKS, chunks_schema(self.dims))

    @property
    def files(self):
        return self._table(FILES, FILES_SCHEMA)

    @property
    def meta_table(self):
        return self._table(META, META_SCHEMA)

    def reset(self) -> None:
        """Drop every table (a new model or dimensions: nothing can be reused)."""
        for name in (CHUNKS, FILES, META):
            if name in self._names():
                self.db.drop_table(name)

    # meta

    def meta(self) -> dict[str, str]:
        return {r["key"]: r["value"] for r in self.meta_table.to_arrow().to_pylist()}

    def set_meta(self, values: dict[str, str]) -> None:
        rows = [{"key": k, "value": str(v)} for k, v in values.items()]
        self.meta_table.merge_insert(
            "key"
        ).when_matched_update_all().when_not_matched_insert_all().execute(
            pa.Table.from_pylist(rows, schema=META_SCHEMA)
        )

    # files

    def file_rows(self) -> dict[str, dict]:
        return {r["path"]: r for r in self.files.to_arrow().to_pylist()}

    def save_files(self, rows: list[dict]) -> None:
        if rows:
            self.files.merge_insert(
                "path"
            ).when_matched_update_all().when_not_matched_insert_all().execute(
                pa.Table.from_pylist(rows, schema=FILES_SCHEMA)
            )

    def delete_files(self, paths: Iterable[str]) -> None:
        paths = list(paths)
        if paths:
            self.files.delete(sql_in("path", paths))

    # chunks

    def count(self) -> int:
        return self.chunks.count_rows()

    def rows(self, where: str | None = None, vectors: bool = False) -> list[dict]:
        """Every chunk row (matching `where`), with its vector when asked."""
        table = self.chunks
        query = table.search().select(INFO_COLUMNS + (["vector"] if vectors else []))
        if where:
            query = query.where(where)
        return query.limit(None).to_arrow().to_pylist()

    def vectors_by_hash(self, hashes: Iterable[str]) -> dict[str, list[float]]:
        hashes = list(set(hashes))
        found: dict[str, list[float]] = {}
        for start in range(0, len(hashes), 500):
            part = hashes[start : start + 500]
            for row in (
                self.chunks.search()
                .where(sql_in("chunk_hash", part))
                .select(["chunk_hash", "vector"])
                .limit(None)
                .to_arrow()
                .to_pylist()
            ):
                found.setdefault(row["chunk_hash"], row["vector"])
        return found

    def upsert_chunks(self, rows: list[dict]) -> None:
        if rows:
            self.chunks.merge_insert(
                "id"
            ).when_matched_update_all().when_not_matched_insert_all().execute(
                pa.Table.from_pylist(rows, schema=chunks_schema(self.dims))
            )

    def delete_chunks(self, ids: Iterable[str]) -> None:
        ids = list(ids)
        for start in range(0, len(ids), 500):
            self.chunks.delete(sql_in("id", ids[start : start + 500]))

    def rebuild_text_index(self) -> None:
        """The full-text index over `text`, built again (cheap at this size; rows written
        after the last build would otherwise be searched unindexed)."""
        table = self.chunks
        if table.count_rows():
            table.create_index(
                "text", config=FTS(stem=True, remove_stop_words=True), replace=True
            )

    def has_text_index(self) -> bool:
        return any("text" in (i.columns or []) for i in self.chunks.list_indices())
