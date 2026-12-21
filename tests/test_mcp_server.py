"""The `claude-exam-vault` MCP server, in memory over a made-up vault (`rag_fixtures`)."""

import json

import pytest

pytest.importorskip("lancedb")

from mcp import Client
from rag_fixtures import SUBAGENT, TOKEN, FakeEmbedder, make_vault

from claude_exam.rag import indexer
from claude_exam.rag.embed import EmbedError
from claude_exam.rag.store import VaultIndex
from claude_exam.vault_mcp import notes_io
from claude_exam.vault_mcp.server import build_server

TOKEN_PATH = f"Questions/Claude/{TOKEN['title']}.md"
SUBAGENT_PATH = f"Questions/Agents and Workflows/{SUBAGENT['title']}.md"
WRITE_TOOLS = {"update_note", "reindex"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


class DownEmbedder(FakeEmbedder):
    """Ollama stopped: stored vectors still work, nothing new can be embedded."""

    def embed_query(self, text, task=""):
        raise EmbedError("Ollama is not reachable")

    def embed_documents(self, texts):
        raise EmbedError("Ollama is not reachable")


@pytest.fixture
def vault(tmp_path):
    root = make_vault(tmp_path / "vault")
    (root / "raw" / "_catalog.json").write_text(
        json.dumps(
            {
                "company": "Copperline",
                "stages": [{"key": "incident", "title": "Incident"}],
                "scenarios": [
                    {"key": "dev-tools", "title": "Know the Legacy", "intro": "..."},
                    {"key": "ci", "title": "Guard the Pipeline"},
                ],
                "objectives": [
                    {"key": "subagent-context", "title": "Subagent context"},
                    {"key": "ci", "title": "Claude Code in CI"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def index(tmp_path, vault):
    index = VaultIndex(tmp_path / "index", 64)
    indexer.sync(vault, index, FakeEmbedder())
    return index


def client(vault, index, embedder=None, writes=False):
    server = build_server(vault, index, embedder or FakeEmbedder(), allow_writes=writes)
    return Client(server, raise_exceptions=True)


def files_table(index):
    return {p: r["file_hash"] for p, r in index.file_rows().items()}


@pytest.mark.anyio
@pytest.mark.parametrize("writes", [False, True])
async def test_write_tools_only_with_the_flag(vault, index, writes):
    async with client(vault, index, writes=writes) as c:
        names = {t.name for t in (await c.list_tools()).tools}
    reads = {"search", "similar", "groups", "get_note", "get_raw", "graph", "route", "catalog", "index_status"}
    assert reads <= names
    assert (WRITE_TOOLS <= names) is writes
    assert not (WRITE_TOOLS & names) or writes


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["hybrid", "vector", "text"])
async def test_search(vault, index, mode):
    async with client(vault, index) as c:
        result = await c.call_tool(
            "search",
            {"query": "GITHUB_TOKEN commits never trigger CI workflow", "mode": mode},
        )
    out = result.structured_content
    assert out["mode_used"] == mode
    assert out["hits"][0]["note_id"] == TOKEN["id"]
    assert out["hits"][0]["path"] == TOKEN_PATH
    assert out["index"]["pending"] == "" and out["warnings"] == []


@pytest.mark.anyio
async def test_search_filters(vault, index):
    async with client(vault, index) as c:
        out = (
            await c.call_tool(
                "search", {"query": "subagent", "objective": "Subagent context", "limit": 10}
            )
        ).structured_content
    assert {h["note_id"] for h in out["hits"]} == {SUBAGENT["id"]}


@pytest.mark.anyio
async def test_search_falls_back_to_keywords_without_ollama(vault, index):
    async with client(vault, index, DownEmbedder()) as c:
        out = (
            await c.call_tool("search", {"query": "GITHUB_TOKEN CI workflow"})
        ).structured_content
    assert out["mode_used"] == "text"
    assert out["hits"][0]["note_id"] == TOKEN["id"]
    assert "keyword search only" in out["warnings"][0]


@pytest.mark.anyio
async def test_search_uses_keywords_when_the_index_needs_a_rebuild(vault, index):
    embedder = FakeEmbedder(model="other")
    async with client(vault, index, embedder) as c:
        out = (
            await c.call_tool("search", {"query": "GITHUB_TOKEN CI workflow"})
        ).structured_content
    assert out["mode_used"] == "text"
    assert out["index"]["pending"].startswith("rebuild")
    assert embedder.queries == []


@pytest.mark.anyio
async def test_read_only_server_reports_but_never_writes_the_index(vault, index):
    note = vault / TOKEN_PATH
    note.write_text(note.read_text(encoding="utf-8") + "\nmore\n", encoding="utf-8")
    before = files_table(index)
    embedder = FakeEmbedder()
    async with client(vault, index, embedder) as c:
        out = (await c.call_tool("search", {"query": "GITHUB_TOKEN"})).structured_content
    assert out["index"] == {
        "pending": "update the changed files",
        "changed": 1,
        "removed": 0,
        "synced": False,
    }
    assert "behind the vault" in out["warnings"][0]
    assert files_table(index) == before
    assert embedder.documents == []


@pytest.mark.anyio
async def test_writes_server_syncs_changed_files_before_a_read(vault, index):
    note = vault / TOKEN_PATH
    note.write_text(note.read_text(encoding="utf-8") + "\nmore\n", encoding="utf-8")
    async with client(vault, index, writes=True) as c:
        out = (await c.call_tool("search", {"query": "GITHUB_TOKEN"})).structured_content
    assert out["index"]["synced"] is True and out["index"]["pending"] == ""
    assert out["warnings"] == []


@pytest.mark.anyio
async def test_writes_server_leaves_a_rebuild_to_reindex(vault, index):
    embedder = FakeEmbedder(model="other")
    async with client(vault, index, embedder, writes=True) as c:
        out = (await c.call_tool("search", {"query": "GITHUB_TOKEN"})).structured_content
        assert out["index"]["synced"] is False and embedder.documents == []
        report = (await c.call_tool("reindex", {})).structured_content
    assert report["rebuilt"].startswith("model")
    assert index.meta()["model"] == "other"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "ref",
    [
        TOKEN_PATH,
        TOKEN_PATH.removesuffix(".md"),
        TOKEN["id"],
        TOKEN["title"].upper(),
        f"{TOKEN['id']}#case#0",
    ],
)
async def test_get_note(vault, index, ref):
    async with client(vault, index) as c:
        out = (await c.call_tool("get_note", {"ref": ref})).structured_content
    assert out["path"] == TOKEN_PATH
    assert out["note_id"] == TOKEN["id"] and out["kind"] == "question"
    assert out["frontmatter"]["chapter"] == "Know the Legacy"
    assert out["frontmatter"]["objectives"] == ["Claude Code in CI"]
    assert "Play-through" in out["headings"]
    assert "### Question" in out["markdown"] and not out["markdown"].startswith("---")


@pytest.mark.anyio
async def test_get_note_sections(vault, index):
    async with client(vault, index) as c:
        out = (
            await c.call_tool("get_note", {"ref": TOKEN["id"], "sections": ["play-through"]})
        ).structured_content
        missing = await c.call_tool("get_note", {"ref": TOKEN["id"], "sections": ["Nope"]})
    md = out["markdown"]
    assert md.startswith("## Play-through")
    assert "### Briefing" in md and "### Resolution" in md  # subsections come along
    assert "### Question" not in md and "##### References" not in md
    assert missing.is_error and "Play-through" in missing.content[0].text


@pytest.mark.anyio
async def test_get_note_refuses_ambiguous_and_unknown_refs(vault, index):
    copy = vault / "Questions" / "Other" / f"{TOKEN['title']}.md"
    copy.parent.mkdir()
    copy.write_text("# x\n", encoding="utf-8")
    async with client(vault, index) as c:
        ambiguous = await c.call_tool("get_note", {"ref": TOKEN["title"].lower()})
        unknown = await c.call_tool("get_note", {"ref": "../../etc/passwd"})
    assert ambiguous.is_error and "name one by path" in ambiguous.content[0].text
    assert unknown.is_error and "no note in the vault" in unknown.content[0].text


@pytest.mark.anyio
async def test_catalog(vault, index):
    async with client(vault, index) as c:
        out = (await c.call_tool("catalog", {})).structured_content
    assert out["company"] == "Copperline" and out["questions"] == 2
    chapters = {ch["title"]: ch for ch in out["chapters"]}
    assert chapters["Know the Legacy"]["questions"] == 2
    assert chapters["Know the Legacy"]["by_stage"] == {"incident": 2}
    assert chapters["Guard the Pipeline"]["questions"] == 0
    objectives = {o["title"]: o["questions"] for o in out["objectives"]}
    assert objectives == {"Subagent context": 1, "Claude Code in CI": 1}


@pytest.mark.anyio
async def test_similar_and_groups(vault, index):
    async with client(vault, index, DownEmbedder()) as c:
        near = (
            await c.call_tool("similar", {"ref": SUBAGENT["title"], "kind": "question"})
        ).structured_content
        found = (
            await c.call_tool("groups", {"level": "chunk", "threshold": 0.0})
        ).structured_content
        unknown = await c.call_tool("similar", {"ref": "nothing like it"})
    assert [h["note_id"] for h in near["hits"]] == [TOKEN["id"]]
    assert found["groups"] and found["stats"]["threshold"] == 0.0
    assert unknown.is_error


@pytest.mark.anyio
async def test_distances(vault, index):
    (vault / "Wiki" / "problems.json").write_text(
        json.dumps(
            {
                "problems": [
                    {"title": "Subagents", "questions": [SUBAGENT["id"]]},
                    {"title": "Tokens", "questions": [TOKEN["id"]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    async with client(vault, index, DownEmbedder()) as c:
        out = (await c.call_tool("distances", {"by": "problem"})).structured_content
        one = (
            await c.call_tool("distances", {"by": "problem", "group": "Tokens"})
        ).structured_content
        unknown = await c.call_tool("distances", {"group": "nope"})
    assert out["by"] == "problem" and {g["group"] for g in out["groups"]} == {
        "Subagents",
        "Tokens",
    }
    assert out["pairs"][0]["score"] <= 1 and out["stats"]["grouped"] == 2
    assert [g["group"] for g in one["groups"]] == ["Tokens"]
    assert unknown.is_error


@pytest.mark.anyio
async def test_index_status(vault, index):
    async with client(vault, index) as c:
        out = (await c.call_tool("index_status", {})).structured_content
    assert out["files"] == 5 and out["pending"] == "" and out["writes"] is False


@pytest.mark.anyio
async def test_update_note_changes_only_its_lines(vault, index):
    path = vault / TOKEN_PATH
    before = path.read_bytes().decode("utf-8")
    async with client(vault, index, writes=True) as c:
        out = (
            await c.call_tool(
                "update_note",
                {"ref": TOKEN["id"], "rating": 70, "status": "reviewed", "note": "token  vs\npermissions"},
            )
        ).structured_content
        again = (
            await c.call_tool("update_note", {"ref": TOKEN["id"], "rating": 85, "note": "second"})
        ).structured_content
    after = path.read_bytes().decode("utf-8")
    # The edits keep the file's line endings (`write_text` gives CRLF on Windows).
    assert ("\r\n" in after) == ("\r\n" in before)
    before, after = before.replace("\r\n", "\n"), after.replace("\r\n", "\n")
    assert out["frontmatter"]["rating"] == 70 and out["frontmatter"]["status"] == "reviewed"
    assert again["frontmatter"]["rating"] == 85
    assert "token vs permissions" in again["markdown"] and "second" in again["markdown"]
    expected = before.replace("status: new\n", "status: reviewed\nrating: 85\n")
    assert after.startswith(expected.rstrip("\n"))
    tail = after[len(expected.rstrip("\n")) :]
    assert tail.startswith("\n\n##### Notes\n- **")
    assert tail.count("\n- **") == 2 and tail.endswith("second\n")


@pytest.mark.anyio
async def test_update_note_refusals(vault, index):
    async with client(vault, index, writes=True) as c:
        page = await c.call_tool("update_note", {"ref": "Subagent context", "rating": 50})
        empty = await c.call_tool("update_note", {"ref": TOKEN["id"]})
        too_high = await c.call_tool("update_note", {"ref": TOKEN["id"], "rating": 101})
    assert too_high.is_error
    assert page.is_error and "not a question note" in page.content[0].text
    assert empty.is_error and "at least one" in empty.content[0].text


def test_append_note_into_an_existing_notes_section_before_a_later_heading():
    text = "---\nid: x\n---\n# T\n\n##### Notes\n- **2026-01-01**: one\n\n## After\nkept\n"
    out = notes_io.append_note(text, "two", today="2026-12-02")
    assert out == (
        "---\nid: x\n---\n# T\n\n##### Notes\n- **2026-01-01**: one\n"
        "- **2026-12-02**: two\n\n## After\nkept\n"
    )


def test_properties_keep_crlf():
    text = "---\r\nid: x\r\nstatus: new\r\nrating: 1\r\n---\r\n# T\r\n"
    out = notes_io.set_status(notes_io.set_rating(text, 40), "reviewed")
    assert out == "---\r\nid: x\r\nstatus: reviewed\r\nrating: 40\r\n---\r\n# T\r\n"


def write_raw(vault, question_id):
    data = {"id": question_id, "answers": ["a", "b"], "game": {"rule": "r"}, "story": None}
    (vault / "raw" / f"{question_id}.json").write_text(json.dumps(data), encoding="utf-8")
    return data


@pytest.mark.anyio
@pytest.mark.parametrize(
    "ref", [TOKEN["id"], f"{TOKEN['id']}#case#0", TOKEN_PATH, TOKEN["title"]]
)
async def test_get_raw(vault, index, ref):
    data = write_raw(vault, TOKEN["id"])
    async with client(vault, index) as c:
        out = (await c.call_tool("get_raw", {"ref": ref})).structured_content
    assert out["id"] == TOKEN["id"]
    assert out["path"] == f"raw/{TOKEN['id']}.json"
    assert out["data"] == data and out["keys"] == list(data)


@pytest.mark.anyio
async def test_get_raw_fields(vault, index):
    data = write_raw(vault, TOKEN["id"])
    async with client(vault, index) as c:
        out = (
            await c.call_tool("get_raw", {"ref": TOKEN["id"], "fields": ["game", "story"]})
        ).structured_content
    assert out["data"] == {"game": data["game"], "story": None}
    assert out["keys"] == list(data)


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        (SUBAGENT["id"], "no export"),
        ("index.md", "not a question note"),
        ("_catalog", "no note"),
        ("../raw/_catalog", "no note"),
    ],
)
def test_read_raw_refuses(vault, ref, message):
    with pytest.raises(notes_io.NoteError, match=message):
        notes_io.read_raw(vault, ref)


def test_select_fields_names_a_missing_one(vault):
    with pytest.raises(notes_io.NoteError, match="'gam'"):
        notes_io.select_fields({"game": 1}, ["gam"])
