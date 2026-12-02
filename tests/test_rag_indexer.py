import pytest

pytest.importorskip("lancedb")

from rag_fixtures import SUBAGENT, TOKEN, FakeEmbedder, make_vault, question_note

from claude_exam.rag import chunking, indexer
from claude_exam.rag.store import VaultIndex

QDIR = "Questions/Agents and Workflows/"
QPATH = QDIR + SUBAGENT["title"] + ".md"


@pytest.fixture
def env(tmp_path):
    vault = make_vault(tmp_path / "vault")
    index = VaultIndex(tmp_path / "index", 64)
    return vault, index, FakeEmbedder()


def _ids(index, path=None):
    return {r["id"] for r in index.rows() if path is None or r["path"] == path}


def test_first_sync_indexes_scope_and_second_does_nothing(env):
    vault, index, embedder = env
    report = indexer.sync(vault, index, embedder)
    assert report.files_seen == 5
    assert report.chunks_embedded == report.chunks_total == index.count() > 0
    assert {r["path"] for r in index.rows()} == set(index.file_rows())
    assert index.has_text_index()
    assert index.meta() == {
        "model": "fake",
        "dims": "64",
        "chunker_version": str(chunking.CHUNKER_VERSION),
    }

    embedder.documents.clear()
    again = indexer.sync(vault, index, embedder)
    assert not again.changed and again.chunks_embedded == 0 and embedder.documents == []
    assert again.chunks_total == report.chunks_total


def test_editing_one_section_embeds_one_chunk(env):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    before = _ids(index)
    (vault / QPATH).write_text(
        question_note(SUBAGENT, rule="A subagent sees its delegation prompt only."),
        encoding="utf-8",
    )
    embedder.documents.clear()
    report = indexer.sync(vault, index, embedder)
    assert report.files_changed == [QPATH]
    assert report.chunks_embedded == 1 and len(embedder.documents) == 1
    assert "delegation prompt only" in embedder.documents[0]
    assert _ids(index) == before


def test_rename_keeps_ids_and_reembeds_only_that_note(env):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    old_ids = _ids(index, QPATH)
    new_title = "Delegation prompt carries the PR specifics"
    new_path = QDIR + new_title + ".md"
    (vault / QPATH).unlink()
    (vault / new_path).write_text(
        question_note(SUBAGENT, title=new_title), encoding="utf-8"
    )
    embedder.documents.clear()
    report = indexer.sync(vault, index, embedder)
    assert report.files_removed == [QPATH] and report.files_changed == [new_path]
    # the title is in every breadcrumb; a misconception chunk has none and is reused
    beliefs = {i for i in old_ids if "#misconception-" in i}
    assert beliefs and report.chunks_embedded == len(old_ids) - len(beliefs)
    assert report.chunks_reused == len(beliefs)
    assert all(new_title in text for text in embedder.documents)
    assert _ids(index, new_path) == old_ids and _ids(index, QPATH) == set()
    assert report.chunks_deleted == 0
    assert QPATH not in index.file_rows()


def test_move_without_rename_embeds_nothing(env):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    count = index.count()
    target = "Questions/Claude/" + SUBAGENT["title"] + ".md"
    (vault / QPATH).rename(vault / target)
    embedder.documents.clear()
    report = indexer.sync(vault, index, embedder)
    assert report.chunks_embedded == 0 and embedder.documents == []
    assert index.count() == count and _ids(index, QPATH) == set()


def test_delete_removes_rows(env):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    path = "Questions/Claude/" + TOKEN["title"] + ".md"
    gone = _ids(index, path)
    (vault / path).unlink()
    report = indexer.sync(vault, index, embedder)
    assert report.files_removed == [path] and report.chunks_deleted == len(gone) > 0
    assert _ids(index) & gone == set()


def test_chunker_version_rechunks_without_embedding(env, monkeypatch):
    vault, index, embedder = env
    first = indexer.sync(vault, index, embedder)
    monkeypatch.setattr(indexer, "CHUNKER_VERSION", chunking.CHUNKER_VERSION + 1)
    embedder.documents.clear()
    report = indexer.sync(vault, index, embedder)
    assert len(report.files_changed) == first.files_seen and report.chunks_embedded == 0
    assert index.meta()["chunker_version"] == str(chunking.CHUNKER_VERSION + 1)


def test_new_model_rebuilds(env):
    vault, index, _ = env
    indexer.sync(vault, index, FakeEmbedder("fake"))
    other = FakeEmbedder("other")
    report = indexer.sync(vault, index, other)
    assert report.rebuilt and report.chunks_embedded == report.chunks_total
    assert index.meta()["model"] == "other"


def test_duplicate_question_id_is_indexed_by_path(env):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    copy = "Questions/Claude/Copy.md"
    (vault / copy).write_text(question_note(SUBAGENT, title="Copy"), encoding="utf-8")
    report = indexer.sync(vault, index, embedder)
    assert report.warnings and copy in report.warnings[0]
    assert {r["note_id"] for r in index.rows() if r["path"] == copy} == {copy}
    assert _ids(index, QPATH)  # the original keeps its rows


@pytest.mark.parametrize("redo", ["chunker", "rebuild"])
def test_duplicate_id_stays_with_the_file_that_held_it(env, monkeypatch, redo):
    vault, index, embedder = env
    indexer.sync(vault, index, embedder)
    # a copy that sorts before the original by path
    copy = "Questions/A/Copy.md"
    (vault / copy).parent.mkdir(parents=True, exist_ok=True)
    (vault / copy).write_text(question_note(SUBAGENT, title="Copy"), encoding="utf-8")
    assert copy < QPATH
    indexer.sync(vault, index, embedder)
    before = _ids(index, QPATH)

    if redo == "chunker":
        monkeypatch.setattr(indexer, "CHUNKER_VERSION", chunking.CHUNKER_VERSION + 1)
        report = indexer.sync(vault, index, embedder)
    else:
        report = indexer.sync(vault, index, embedder, rebuild=True)
    assert report.warnings == [
        f"{copy}: id {SUBAGENT['id']} is also {QPATH}; indexed by path"
    ]
    assert _ids(index, QPATH) == before
    assert {r["note_id"] for r in index.rows() if r["path"] == copy} == {copy}


def test_outdated():
    version = str(chunking.CHUNKER_VERSION)
    meta = {"model": "m", "dims": "64", "chunker_version": version}
    assert indexer.outdated(meta, "m", 64) == ("", False)
    assert indexer.outdated(meta | {"chunker_version": "0"}, "m", 64) == ("", True)
    assert indexer.outdated(meta, "m", 32) == ("model m/64 → m/32", True)
    assert indexer.outdated({}, "m", 64) == ("", True)


def test_dry_run_writes_nothing(env):
    vault, index, embedder = env
    report = indexer.sync(vault, index, embedder, dry_run=True)
    assert report.chunks_embedded > 0 and embedder.documents == []
    assert index.count() == 0 and index.file_rows() == {}
