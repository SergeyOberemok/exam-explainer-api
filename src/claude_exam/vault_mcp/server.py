"""The `claude-exam-vault` MCP server: retrieval over the study vault
(`../claude-exam-questions`) through the vault index (`claude_exam.rag`), plus reading
notes whole and, with `allow_writes`, the edits the vault allows by hand.

Retrieval only: no model is asked here; the calling Claude reads and reasons. Built by
`build_server` so that tests can give it a made-up vault and embedder. The tools are in
`tools/`, one module per group.
"""

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from claude_exam.rag.embed import Embedder
from claude_exam.rag.store import VaultIndex
from claude_exam.vault_mcp.freshness import IndexGuard
from claude_exam.vault_mcp.tools import graph, notes, search, status

INSTRUCTIONS = """\
The study vault of a Claude certification exam question bank, and of the game built on it
(a story: one company, a chapter per exam scenario, five stages per chapter).

Kinds of notes: `question` (one per exam question: scenario, question, answers, the key
and explanation, why each wrong answer is wrong with its misconception, and the game
play-through: briefing, map, strategies played out, resolution, win/fail lines),
`objective` and `chapter` pages, `problem` (a hub for one problem that recurs across
chapters, listing the questions that pose it), `story`, `synthesis` (analyses written
over the questions), `campaign` (a section played as one story: its path and the links
between its questions), `overview` and `index`.

Use `search` first (hybrid keyword + meaning, one hit per note), then `get_note` on a
hit's `path` to read it (`sections` keeps only some headings, e.g. ["Play-through"]).
`similar` finds the notes nearest to one; `groups` clusters notes or wrong-answer
beliefs across questions; `distances` measures how near the problem hubs, capability-map
domains, categories, objectives or chapters are (cohesion, misfits, closest pairs, where
ungrouped items would go); `catalog` lists chapters, stages and objectives with counts
(their titles are the `chapter` / `objective` filters). `graph` shows the curated
relations around a hub or objective (or a summary), a hub's nearest unrelated hubs and
its place on each chapter route, or a question's links to other questions (the doors the
game offers, with their reasons); `route` walks one chapter's problem hubs in the order the
game serves them (what each needs first, then learning tier, then stage), or sums up all
chapters' routes.
`get_raw` gives one question as
structured JSON, as exported from the database (key, objectives, story, and the game
play-through under `game`).

Question notes and their exports hold the answer key. Each response's `index` says whether the index is
behind the vault; `warnings` say when a search fell back to keywords only.
"""


def build_server(
    vault: Path,
    index: VaultIndex,
    embedder: Embedder,
    *,
    allow_writes: bool = False,
) -> MCPServer:
    guard = IndexGuard(vault, index, embedder, writes=allow_writes)
    mcp = MCPServer(
        "claude-exam-vault",
        log_level="WARNING",
        instructions=INSTRUCTIONS
        + (
            "\nThis server may write: `update_note` records the user's own rating, "
            "status or note on a question note (never invent them); `reindex` updates "
            "the index.\n"
            if allow_writes
            else ""
        ),
    )
    for group in (search, notes, graph, status):
        group.register(mcp, guard)
    return mcp
