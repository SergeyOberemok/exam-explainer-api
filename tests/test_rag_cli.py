import json
from types import SimpleNamespace

import pytest

pytest.importorskip("lancedb")

from rag_fixtures import FakeEmbedder, make_vault

from claude_exam.rag import __main__ as cli
from claude_exam.rag import indexer
from claude_exam.rag.store import VaultIndex


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    """A vault indexed with model `fake` at 64 dims; `settings(...)` points the CLI at it."""
    vault = make_vault(tmp_path / "vault")
    path = tmp_path / "index"
    indexer.sync(vault, VaultIndex(path, 64), FakeEmbedder())

    def settings(model="fake", dims=64):
        stub = SimpleNamespace(
            vault=vault,
            index_path=path,
            ollama_url="http://127.0.0.1:9",  # nothing may be asked of it
            embed_model=model,
            embed_dims=dims,
            embed_batch=4,
            embed_timeout=1.0,
        )
        monkeypatch.setattr(cli, "get_rag_settings", lambda: stub)

    return settings


def _status(capsys) -> dict:
    assert cli.main(["status", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_status_reports_nothing_pending(indexed, capsys):
    indexed()
    data = _status(capsys)
    assert data["pending"] == "" and data["changed_since"] == []


def test_status_reports_a_rebuild_for_new_dims(indexed, capsys):
    indexed(dims=32)
    assert _status(capsys)["pending"] == "rebuild: model fake/64 → fake/32"


def test_status_reports_a_rechunk(indexed, capsys, monkeypatch):
    indexed()
    monkeypatch.setattr(indexer, "CHUNKER_VERSION", 0)
    assert _status(capsys)["pending"].startswith("re-chunk")


@pytest.mark.parametrize("model, dims", [("fake", 32), ("other", 64)])
def test_no_sync_refuses_an_index_of_another_model(indexed, capsys, model, dims):
    indexed(model=model, dims=dims)
    assert cli.main(["search", "--no-sync", "anything"]) == 1
    assert "needs a rebuild" in capsys.readouterr().err


def test_similar_on_a_shared_title_is_an_error_not_a_traceback(
    indexed, capsys, tmp_path
):
    indexed()
    story = tmp_path / "vault/Wiki/Story/Subagents start with nothing.md"
    story.parent.mkdir(parents=True)
    story.write_text("# Subagents start with nothing\n\nSame heading.\n", "utf-8")
    indexer.sync(tmp_path / "vault", VaultIndex(tmp_path / "index", 64), FakeEmbedder())
    code = cli.main(["similar", "--no-sync", "Subagents start with nothing"])
    assert code == 1 and "title of 2 notes" in capsys.readouterr().err
