import pytest

pytest.importorskip("lancedb")

import numpy as np
from rag_fixtures import SUBAGENT, TOKEN, FakeEmbedder, make_vault

from claude_exam.rag import indexer
from claude_exam.rag.search import _items, average_linkage, groups, resolve, search, similar
from claude_exam.rag.store import VaultIndex, where_of


@pytest.fixture
def env(tmp_path):
    vault = make_vault(tmp_path / "vault")
    index = VaultIndex(tmp_path / "index", 64)
    embedder = FakeEmbedder()
    indexer.sync(vault, index, embedder)
    return index, embedder


@pytest.mark.parametrize("mode", ["hybrid", "vector", "text"])
def test_search_finds_the_matching_note(env, mode):
    index, embedder = env
    hits = search(
        index, embedder, "GITHUB_TOKEN commits never trigger CI workflow", mode=mode
    )
    assert hits and hits[0].note_id == TOKEN["id"]
    assert len({h.note_id for h in hits}) == len(hits)  # one hit per note


def test_search_filters(env):
    index, embedder = env
    hits = search(
        index, embedder, "subagent delegation prompt", kind="question", limit=10
    )
    assert {h.kind for h in hits} == {"question"}
    hits = search(index, embedder, "subagent", objective="Subagent context", limit=10)
    assert {h.note_id for h in hits} == {SUBAGENT["id"]}
    hits = search(index, embedder, "token", wrong_only=True, per_note=False, limit=10)
    assert hits and all(
        h.section.startswith("Option") and not h.is_correct for h in hits
    )
    # an apostrophe in a filter value is quoted, not a syntax error
    assert search(index, embedder, "anything", chapter="Claude's chapter") == []


def test_where_escapes_quotes():
    assert where_of(chapter="O'Neil") == "kind != 'entity' AND chapter = 'O''Neil'"
    # The cards' cast rows only when asked for.
    assert where_of() == "kind != 'entity'"
    assert where_of("entity") == "kind = 'entity'" and where_of(section_kind="action") == "section_kind = 'action'"


def test_resolve_and_similar(env):
    index, _ = env
    assert resolve(index, SUBAGENT["id"])[0] == "note"
    assert resolve(index, "Wiki/Objectives/Subagent context")[0] == "note"
    assert resolve(index, TOKEN["title"].lower())[0] == "note"
    with pytest.raises(LookupError):
        resolve(index, "nope")
    hits = similar(index, "Wiki/Synthesis/Subagents start with nothing.md", limit=3)
    assert (
        hits[0].path in ("Wiki/Objectives/Subagent context.md",)
        or hits[0].note_id == SUBAGENT["id"]
    )
    assert all(h.path != "Wiki/Synthesis/Subagents start with nothing.md" for h in hits)
    chunk_id = next(r["id"] for r in index.rows() if r["note_id"] == SUBAGENT["id"])
    assert all(h.note_id != SUBAGENT["id"] for h in similar(index, chunk_id))


@pytest.mark.parametrize("mode", ["hybrid", "text"])
@pytest.mark.parametrize(
    "query", ['"max_tokens', "*", "(foo", "-x", "title:x", '"', "a^2", "[x", "+a"]
)
def test_query_syntax_characters_do_not_raise(env, mode, query):
    index, embedder = env
    hits = search(index, embedder, query, mode=mode)
    assert isinstance(hits, list)
    if mode == "hybrid":
        assert hits  # the vector side still ranks


def test_resolve_refuses_a_title_shared_by_notes(tmp_path):
    vault = make_vault(tmp_path / "vault")
    shared = SUBAGENT["title"]
    (vault / "Wiki/Story").mkdir(parents=True)
    (vault / f"Wiki/Story/{shared}.md").write_text(
        f"# {shared}\n\nA story page with the same heading.\n", encoding="utf-8"
    )
    index = VaultIndex(tmp_path / "index", 64)
    indexer.sync(vault, index, FakeEmbedder())
    with pytest.raises(LookupError, match="title of 2 notes") as err:
        similar(index, shared)
    assert f"Wiki/Story/{shared}.md" in str(err.value)
    assert resolve(index, f"Wiki/Story/{shared}.md")[0] == "note"  # a path still works


def test_similar_compares_the_same_chunks_on_both_sides(env):
    index, _ = env
    hits = similar(index, SUBAGENT["id"], wrong_only=True)
    assert [h.note_id for h in hits] == [TOKEN["id"]]
    options = [
        r
        for r in index.rows(vectors=True)
        if r["section_kind"] == "option" and not r["is_correct"]
    ]
    mine, theirs = (
        np.mean([r["vector"] for r in options if r["note_id"] == nid], axis=0)
        for nid in (SUBAGENT["id"], TOKEN["id"])
    )
    expected = mine @ theirs / np.linalg.norm(mine) / np.linalg.norm(theirs)
    assert hits[0].score == pytest.approx(expected, abs=1e-3)
    with pytest.raises(LookupError, match="section filters"):
        similar(
            index, "Wiki/Synthesis/Subagents start with nothing.md", wrong_only=True
        )


def test_a_note_mean_leaves_the_explainer_out():
    rows = [
        {"id": "n#case", "note_id": "n", "section_kind": "case", "vector": [1.0, 0.0]},
        {"id": "n#explainer", "note_id": "n", "section_kind": "explainer", "vector": [0.0, 1.0]},
    ]
    assert _items(rows, "note")[0].vector.tolist() == [1.0, 0.0]
    assert _items(rows[1:], "note")[0].vector.tolist() == [0.0, 1.0]  # asked for alone


def test_groups_never_scores_a_single_item(env):
    index, _ = env
    found, _ = groups(index, level="chunk", threshold=1.01, min_size=1)
    assert found == []
    found, _ = groups(index, level="chunk", threshold=-1.0, min_size=1)
    assert all(np.isfinite(g.cohesion) and g.size >= 2 for g in found)


def _naive_average_linkage(vectors, threshold):
    """The plain O(n^3) version: every merge rescans every active pair."""
    clusters = [[i] for i in range(len(vectors))]
    sim = vectors @ vectors.T

    def link(x, y):
        return sim[np.ix_(x, y)].mean()

    while len(clusters) > 1:
        pairs = [
            (link(clusters[i], clusters[j]), i, j)
            for i in range(len(clusters))
            for j in range(i + 1, len(clusters))
        ]
        best, i, j = max(pairs)
        if best < threshold:
            break
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    return clusters


@pytest.mark.parametrize("seed", range(5))
def test_average_linkage_matches_the_plain_algorithm(seed):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(4, 16))
    vectors = np.concatenate([c + rng.normal(scale=0.6, size=(8, 16)) for c in centres])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for threshold in (0.2, 0.4, 0.6):
        fast = sorted(sorted(c) for c in average_linkage(vectors, threshold))
        slow = sorted(sorted(c) for c in _naive_average_linkage(vectors, threshold))
        assert fast == slow


def test_average_linkage_scales():
    import time

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(1500, 32))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    started = time.monotonic()
    clusters = average_linkage(vectors, threshold=-1.0)
    assert len(clusters) == 1 and time.monotonic() - started < 20


def test_average_linkage_does_not_chain():
    # a line of points, each close to the next: single linkage would chain them all
    angles = np.linspace(0, 1.2, 7)
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    clusters = average_linkage(vectors, threshold=0.95)
    assert len(clusters) > 1 and sum(len(c) for c in clusters) == 7
    two_blobs = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.14, 0.99]])
    two_blobs /= np.linalg.norm(two_blobs, axis=1, keepdims=True)
    assert sorted(sorted(c) for c in average_linkage(two_blobs, 0.9)) == [
        [0, 1],
        [2, 3],
    ]


def test_groups(env):
    index, _ = env
    found, stats = groups(index, level="chunk", threshold=-1.0)
    assert (
        stats["threshold"] == -1.0
        and len(found) == 1
        and found[0].size == stats["items"]
    )
    found, stats = groups(index, level="chunk", wrong_only=True, threshold=1.01)
    assert found == [] and stats["items"] == 2
    found, stats = groups(index, level="note")
    assert "p90" in stats and "threshold" in stats
    # the chunks of one note alone are not a group across notes
    found, _ = groups(
        index, level="chunk", kind="synthesis", threshold=-1.0, min_notes=2
    )
    assert found == []
    found, _ = groups(
        index, level="chunk", kind="question", threshold=-1.0, min_notes=2
    )
    assert len(found) == 1
