"""Reading the vault index: `search` (hybrid keyword + vector), `similar` (nearest notes
or chunks to one) and `groups` (clusters of notes or chunks). Retrieval only: the
results are for Claude to read and reason over.

Hits are per note by default: the best chunk of each note, with how many of its chunks
matched, because a note is what a reader opens. `per_note=False` returns chunks.
"""

from dataclasses import asdict, dataclass, field

import numpy as np
from lancedb.rerankers import RRFReranker

from claude_exam.rag.embed import Embedder
from claude_exam.rag.store import VaultIndex, sql_str, where_of

SNIPPET_CHARS = 400
MODES = ("hybrid", "vector", "text")


@dataclass
class Hit:
    note_id: str
    path: str
    title: str
    kind: str
    section: str
    chunk_id: str
    score: float
    text: str
    chapter: str = ""
    objectives: list[str] = field(default_factory=list)
    option: str = ""
    is_correct: bool = False
    matches: int = 1  # chunks of this note among the results

    def as_dict(self) -> dict:
        return asdict(self)


def _body(text: str) -> str:
    """A chunk's text without its breadcrumb line."""
    head, _, rest = text.partition("\n\n")
    return rest or head


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    body = " ".join(_body(text).split())
    return body if len(body) <= limit else body[: limit - 1].rstrip() + "…"


def _hit(row: dict, score: float, full: bool = False) -> Hit:
    return Hit(
        note_id=row["note_id"],
        path=row["path"],
        title=row["title"],
        kind=row["kind"],
        section=row["section"],
        chunk_id=row["id"],
        score=round(float(score), 4),
        text=_body(row["text"]) if full else _snippet(row["text"]),
        chapter=row.get("chapter") or "",
        objectives=list(row.get("objectives") or []),
        option=row.get("option") or "",
        is_correct=bool(row.get("is_correct")),
    )


def _per_note(hits: list[Hit], limit: int) -> list[Hit]:
    best: dict[str, Hit] = {}
    for hit in hits:  # best first
        if hit.note_id in best:
            best[hit.note_id].matches += 1
        else:
            best[hit.note_id] = hit
    return list(best.values())[:limit]


def search(
    index: VaultIndex,
    embedder: Embedder,
    query: str,
    *,
    kind: str | None = None,
    chapter: str | None = None,
    objective: str | None = None,
    section_kind: str | None = None,
    wrong_only: bool = False,
    limit: int = 8,
    mode: str = "hybrid",
    per_note: bool = True,
    full: bool = False,
) -> list[Hit]:
    """The notes (or chunks) that best match `query`. `mode`: `hybrid` (keyword and
    vector ranks fused by reciprocal rank), `vector` or `text`. Scores are comparable only
    within one mode: cosine similarity for `vector`, BM25 for `text`, fused rank for
    `hybrid`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if index.count() == 0:
        return []
    where = where_of(kind, chapter, objective, section_kind, wrong_only=wrong_only)
    fetch = limit * 6 if per_note else limit
    table = index.chunks
    columns = [c for c in table.schema.names if c != "vector"]

    def run(builder, score: str | None):
        if where:
            builder = builder.where(where, prefilter=True)
        # A selection must name its score column (LanceDB stops adding it unasked); a
        # hybrid query has two, so it selects nothing and the vector is dropped here.
        if score:
            builder = builder.select(columns + [score])
        return [
            {k: v for k, v in r.items() if k != "vector"}
            for r in builder.limit(fetch).to_list()
        ]

    # The full-text index reads a query as plain words (no query syntax), so a pasted
    # fragment with "*", a stray quote or "field:" matches nothing there instead of
    # raising; in hybrid mode the vector side still ranks (pinned by a test).
    if mode == "text":
        rows = run(table.search(query, query_type="fts", fts_columns="text"), "_score")
        scored = [(r, r.get("_score", 0.0)) for r in rows]
    else:
        vector = embedder.embed_query(query)
        if mode == "hybrid":
            rows = run(
                table.search(
                    query_type="hybrid",
                    vector_column_name="vector",
                    fts_columns="text",
                )
                .vector(vector)
                .text(query)
                .rerank(RRFReranker()),
                None,
            )
            scored = [(r, r.get("_relevance_score", 0.0)) for r in rows]
        else:
            rows = run(
                table.search(vector, vector_column_name="vector").distance_type(
                    "cosine"
                ),
                "_distance",
            )
            scored = [(r, 1.0 - r.get("_distance", 1.0)) for r in rows]

    hits = [_hit(r, s, full) for r, s in scored]
    return _per_note(hits, limit) if per_note else hits[:limit]


# Vectors in memory: a few hundred rows, so plain numpy beats an index.


def _matrix(rows: list[dict]) -> np.ndarray:
    m = np.asarray([r["vector"] for r in rows], dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


@dataclass
class Item:
    """What `similar` and `groups` compare: a note (its chunks' mean vector) or a chunk."""

    key: str
    row: dict  # a representative chunk row (for a note: its first chunk)
    vector: np.ndarray


def _items(rows: list[dict], level: str) -> list[Item]:
    """The rows as items to compare. A note's mean leaves its `explainer` chunks out (unless
    they are all it has here): only some questions have one, and a mean with it would set
    those apart from the rest."""
    if not rows:
        return []
    matrix = _matrix(rows)
    if level == "chunk":
        return [Item(r["id"], r, matrix[i]) for i, r in enumerate(rows)]
    by_note: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_note.setdefault(r["note_id"], []).append(i)
    items = []
    for note_id, idx in by_note.items():
        idx = [i for i in idx if rows[i].get("section_kind") != "explainer"] or idx
        mean = matrix[idx].mean(axis=0)
        mean /= np.linalg.norm(mean) or 1.0
        items.append(Item(note_id, rows[idx[0]], mean))
    return items


def resolve(index: VaultIndex, ref: str) -> tuple[str, list[dict]]:
    """`("chunk" | "note", rows)` for a chunk id, note id, vault path or title
    (case-insensitive). Raises `LookupError`."""
    ref = ref.strip()
    rows = index.rows(f"id = {sql_str(ref)}", vectors=True)
    if rows:
        return "chunk", rows
    for column in ("note_id", "path"):
        rows = index.rows(f"{column} = {sql_str(ref)}", vectors=True)
        if rows:
            return "note", rows
    if not ref.endswith(".md"):
        rows = index.rows(f"path = {sql_str(ref + '.md')}", vectors=True)
        if rows:
            return "note", rows
    # A raw export carries its question's title too: a title names the note.
    rows = index.rows(f"lower(title) = {sql_str(ref.lower())} AND kind != 'entity'", vectors=True)
    paths = sorted({r["path"] for r in rows})
    if len(paths) > 1:
        raise LookupError(
            f"{ref!r} is the title of {len(paths)} notes; name one by path: "
            + ", ".join(paths)
        )
    if rows:
        return "note", rows
    raise LookupError(
        f"nothing in the index is {ref!r} (a chunk id, note id, vault path or title)"
    )


def similar(
    index: VaultIndex,
    ref: str,
    *,
    kind: str | None = None,
    section_kind: str | None = None,
    wrong_only: bool = False,
    limit: int = 8,
) -> list[Hit]:
    """The notes nearest to a note (by its mean vector), or the chunks nearest to a chunk.
    Itself is left out; so is, for a chunk, the rest of its note.

    `kind` narrows which notes are returned. `section_kind` and `wrong_only` also decide
    what a note is compared by: its mean over the chunks they keep, on both sides (with
    `wrong_only`, a note's wrong options against the other notes' wrong options)."""
    level, source = resolve(index, ref)
    if source[0]["kind"] == "entity" and not kind and not section_kind:
        # A cast member (or a raw export) is compared with the other members.
        if level == "chunk":
            section_kind = source[0]["section_kind"]
        else:
            kind = "entity"
    section_where = where_of(section_kind=section_kind, wrong_only=wrong_only)
    if level == "note" and section_where:
        note_id = source[0]["note_id"]
        source = index.rows(
            f"note_id = {sql_str(note_id)} AND ({section_where})", vectors=True
        )
        if not source:
            raise LookupError(f"{ref!r} has no chunks that pass the section filters")
    (target,) = _items(source, level)
    pool = index.rows(
        where_of(kind, section_kind=section_kind, wrong_only=wrong_only),
        vectors=True,
    )
    pool = [r for r in pool if r["note_id"] != target.row["note_id"]]
    if not pool:
        return []
    matrix = _matrix(pool)
    scores = matrix @ target.vector
    if level == "chunk":
        order = np.argsort(-scores)[:limit]
        return [_hit(pool[i], scores[i]) for i in order]
    items = _items(pool, "note")
    note_scores = np.asarray([item.vector @ target.vector for item in items])
    best_chunk: dict[str, int] = {}
    for i, r in enumerate(pool):  # the chunk of each note closest to the source
        j = best_chunk.get(r["note_id"])
        if j is None or scores[i] > scores[j]:
            best_chunk[r["note_id"]] = i
    order = np.argsort(-note_scores)[:limit]
    return [_hit(pool[best_chunk[items[i].key]], note_scores[i]) for i in order]


@dataclass
class Group:
    size: int
    cohesion: float  # mean similarity between its members
    representative: Hit  # the member closest to the others
    members: list[Hit]

    def as_dict(self) -> dict:
        return asdict(self)


def similarity_stats(vectors: np.ndarray) -> dict[str, float]:
    """Percentiles of the pairwise similarities, to choose a `groups` threshold."""
    n = len(vectors)
    if n < 2:
        return {}
    sims = (vectors @ vectors.T)[np.triu_indices(n, k=1)]
    return {
        "pairs": int(sims.size),
        "mean": round(float(sims.mean()), 4),
        "std": round(float(sims.std()), 4),
        **{
            f"p{p}": round(float(np.percentile(sims, p)), 4)
            for p in (50, 75, 90, 95, 99)
        },
    }


def average_linkage(vectors: np.ndarray, threshold: float) -> list[list[int]]:
    """Agglomerative clustering with average linkage on cosine similarity: merge the two
    clusters whose members are on average most similar, while that average is at least
    `threshold`. Unlike linking every pair above a threshold, a cluster does not grow by
    chaining one near neighbour after another.

    A merged-away cluster's row and column are set to -inf, so `sim` only ever holds
    active pairs. Each row's best partner is cached and only the rows a merge touched are
    scanned again, so a merge costs O(n) plus those rows instead of a full n×n pass."""
    n = len(vectors)
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    if n < 2:
        return list(clusters.values())
    sim = (vectors @ vectors.T).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    rows = np.arange(n)
    best = sim.argmax(axis=1)
    best_sim = sim[rows, best]
    for _ in range(n - 1):
        a = int(np.argmax(best_sim))
        if best_sim[a] < threshold:  # also -inf: one cluster left
            break
        b = int(best[a])
        na, nb = len(clusters[a]), len(clusters[b])
        # Lance-Williams update for average linkage (-inf stays -inf for merged rows).
        merged = (na * sim[a] + nb * sim[b]) / (na + nb)
        merged[a] = merged[b] = -np.inf
        sim[a, :] = merged
        sim[:, a] = merged
        sim[b, :] = -np.inf
        sim[:, b] = -np.inf
        clusters[a].extend(clusters.pop(b))
        best_sim[b] = -np.inf
        # Rows whose best partner was a or b must look again; the others can only
        # gain a (now merged) as their best.
        stale = np.flatnonzero((best == a) | (best == b))
        for i in np.append(stale, a):
            if i == b:
                continue
            best[i] = int(sim[i].argmax())
            best_sim[i] = sim[i, best[i]]
        better = sim[:, a] > best_sim
        best[better] = a
        best_sim[better] = sim[better, a]
    return list(clusters.values())


def groups(
    index: VaultIndex,
    *,
    level: str = "note",
    kind: str | None = None,
    chapter: str | None = None,
    objective: str | None = None,
    section_kind: str | None = None,
    wrong_only: bool = False,
    threshold: float | None = None,
    min_size: int = 2,
    min_notes: int = 1,
) -> tuple[list[Group], dict]:
    """Clusters of notes (`level="note"`) or chunks (`"chunk"`; with `wrong_only`, the
    wrong answers: misconceptions that recur across questions). `threshold` is the
    average similarity a cluster keeps; unset, it is the mean pairwise similarity plus
    1.5 standard deviations of the items compared, since Qwen3 similarities sit in a
    narrow band that differs per selection. `min_notes` keeps only groups that span that
    many notes (the wrong answers of one question are often alike); `min_size` is at least
    2. Returns the groups, largest and tightest first, and the stats with the threshold
    used."""
    if level not in ("note", "chunk"):
        raise ValueError("level must be note or chunk")
    min_size = max(min_size, 2)  # one item is not a group (and has no cohesion)
    rows = index.rows(
        where_of(kind, chapter, objective, section_kind, wrong_only=wrong_only),
        vectors=True,
    )
    items = _items(rows, level)
    if len(items) < 2:
        return [], {"items": len(items)}
    vectors = np.stack([item.vector for item in items])
    stats = similarity_stats(vectors)
    if threshold is None:
        threshold = round(stats["mean"] + 1.5 * stats["std"], 4)
    stats |= {"items": len(items), "threshold": threshold}
    found = []
    for members in average_linkage(vectors, threshold):
        if (
            len(members) < min_size
            or len({items[m].row["note_id"] for m in members}) < min_notes
        ):
            continue
        sub = vectors[members] @ vectors[members].T
        size = len(members)
        to_others = (sub.sum(axis=1) - 1) / (size - 1)
        cohesion = float((sub.sum() - size) / (size * (size - 1)))
        order = np.argsort(-to_others)
        hits = [_hit(items[members[i]].row, to_others[i]) for i in order]
        found.append(
            Group(
                size=size,
                cohesion=round(cohesion, 4),
                representative=hits[0],
                members=hits,
            )
        )
    found.sort(key=lambda g: (-g.size, -g.cohesion))
    stats["groups"] = len(found)
    stats["grouped"] = sum(g.size for g in found)
    return found, stats
