---
paths:
  - "src/claude_exam/rag/**"
  - "src/claude_exam/vault_mcp/**"
  - "src/claude_exam/mcp_server.py"
  - "tests/test_rag_*.py"
  - "tests/rag_fixtures.py"
  - "tests/test_mcp_server.py"
  - ".mcp.json"
---

## `src/claude_exam` and the `claude-exam-vault` MCP server

The MCP server serves the study vault (`../claude-exam-questions`, `RagSettings.vault`) through the vault search index (see "Vault search index"). Retrieval only: no model is asked inside the server, and the calling Claude reasons over what it returns.

- **Entry point**: `uv run --extra rag python -m claude_exam.mcp_server [--allow-writes]` (`mcp_server.py`, stdio). stdout carries the protocol, so logging goes to stderr and nothing prints. Without the `rag` extra it says so on stderr and exits 2.
- **Package** (`vault_mcp/`):
  - `server.py`: `build_server(vault, index, embedder, allow_writes)` is a factory, so tests pass a made-up vault and `FakeEmbedder`. It also holds the `INSTRUCTIONS`.
  - `tools/`: the tools by group (`search.py`, `notes.py`, `graph.py`, `status.py`), each with a `register(mcp, guard)`; `params.py` has the parameters they share. A fault the model can fix is a `ToolError`.
  - `models.py`: the Pydantic return models, which give structured output.
  - `freshness.py`: `IndexGuard`, which decides when to sync.
  - `notes_io.py`: reads notes from files, so it needs no index, and makes the byte-preserving edits.
- **Read tools** (`read_only_hint`):

  | Tool | What it does |
  | --- | --- |
  | `search` | `rag.search.search`. Falls back to `text` mode, with a warning, when the query cannot be embedded (Ollama down) or the index needs a rebuild. |
  | `similar` | Uses stored vectors, so it works without Ollama. |
  | `groups` | Clusters notes or chunks. |
  | `distances(by, section_kind?, group?)` | `rag.distances`: how near the vault's groupings are (problem hubs, capability-map domains or capabilities, categories, main objectives, chapters). Stored vectors only. |
  | `get_note(ref, sections?)` | Takes a path, a question `id`, a chunk id or a title. `sections` keeps only those headings with their subsections; `References` and `Notes` always end a section. Returns the frontmatter with wikilinks flattened. |
  | `get_raw(ref, fields?)` | A question's `raw/<id>.json` as structured data (the play-through under `game`), by id, chunk id, note path or title; `fields` keeps only some top-level keys. Needs no index; holds the answer key. |
  | `graph(ref?, reviewed_only?)` | `vault_mcp/graph_view.py` over `knowledge.vault.graph_inputs` (the vault's curation before a push): a hub or objective's curated relations with evidence, a hub's nearest hubs, its chapters, tier and place on each chapter route; or the summary with the consistency findings (`knowledge-graph.md`). |
  | `route(chapter?, reviewed_only=True)` | `knowledge.routes.chapter_routes`, the code behind `/v2/game/routes/{chapter}`, over the vault (chapters and stages in play order from `raw/_catalog.json`): a chapter's stations in walking order with tier, stage and other chapters (`also_in`), the links between them with `why` and `status`, questions in no hub; without `chapter`, every route in brief, thin chapters, hubs on no route. `reviewed_only=false` previews the proposals. |
  | `catalog` | `raw/_catalog.json` plus question counts per chapter, stage and objective, from the note frontmatter. |
  | `index_status` | `indexer.status_report`, shared with the CLI's `status`. |
- **With `--allow-writes`**:
  - `update_note(ref, rating?, status?, note?)` works on question notes only. It overwrites the frontmatter `rating` (0-100) or `status` (`new`/`reviewed`) line, and appends a dated bullet under `##### Notes`. Line endings are kept and nothing else changes. `import_raw.py --force` keeps all three.
  - `reindex(rebuild?, dry_run?)`.
- **Who writes the index**: one stdio server starts per Claude Code session.
  - The vault's `.mcp.json` passes `--allow-writes`; that server brings the index up to date before a read. It only does incremental updates: a rebuild or re-chunk is left to `reindex` or the CLI.
  - Every other server only reads the index and reports `index.pending` / `changed` / `removed` plus a warning. This repo's `.mcp.json` and the game's (`../exam-cards-game/.mcp.json`, `uv run --directory ../exam-explainer-api ...`) start read-only servers.
  - Why: Lance commits optimistically, and several processes writing one index can conflict. One `RLock` per process serialises index work, because mcp 2.x runs sync tools in worker threads.
- Tests: `tests/test_mcp_server.py` (an in-memory `mcp.Client` against `build_server`).


## Vault search index (`src/claude_exam/rag/`)

Retrieval over the study vault for Claude's analysis and grouping: an incremental indexer (hash → chunk → embed → LanceDB) plus hybrid search. It only retrieves; Claude does the reasoning over what it returns. It is behind the optional `rag` extra (`lancedb`, `numpy`), so the API image does without it: `uv run --extra rag python -m claude_exam.rag index [--rebuild] [--dry-run] | status | search "<q>" | similar <note> | groups | distances` (`--json` on all; `search`, `similar`, `groups` and `distances` update the index first unless `--no-sync`, which refuses an index built with another model or dimensions; `status` says what the next `index` would redo: a rebuild, a re-chunk, or the changed files). Settings are `rag/settings.py` `RagSettings` (environment or `.env`, without the API's database or ICA settings): `VAULT_PATH` (as `qlib.vault.default_vault()`; relative to the repository folder, never to the working directory), `RAG_INDEX_PATH` (default `<vault>/.rag/lancedb`, derived: delete it to rebuild), `OLLAMA_URL`, `EMBED_MODEL` (`qwen3-embedding:latest`, the 8B model), `EMBED_DIMS` (1024, a Matryoshka cut), `EMBED_BATCH`.

- **Scope and chunks** (`notes.py`, `chunking.py`, pure): the question notes, `Wiki/**` and `index.md` (not `raw/`, `log.md`, `Templates/` or dot folders). A question note gives `case` (scenario, beat, question, options), `answer` (with the explanation), one `option` per answer (its text, why wrong or right, the strategy played out, the misconception), one `misconception` per wrong answer (the belief alone, no breadcrumb and no `confused with`: in an `option` chunk the question's own title and scenario outweigh the belief, so `option` chunks cluster into near-duplicate questions while `misconception` chunks cluster into beliefs that recur across questions), `playthrough` (Mermaid dropped), `resolution` and, where written, `explainer` (the "In simple words" callout, taken out of the Question section so that `case` stays free of the answer; since version 7. A note's mean vector leaves it out, `search._items`, since only some questions have one); a wiki page one chunk per `##` section (its `###` sections when too long), `overview` before the first one, `synthesis` for `## Synthesis` and `Wiki/Synthesis/`. Callouts, wikilinks and the generated markers are flattened; each chunk starts with a `<Kind>: <title> › <section>` breadcrumb. Chunk ids are `<note_id>#<section>#<n>`, where a question's `note_id` is its frontmatter `id` (stable across renames) and a page's is its path. Frontmatter wikilinks (`chapter`, `objectives`) are stored as plain names for the filters.
- **Incremental** (`indexer.sync`): a file whose bytes hash (`files` table) is unchanged is skipped; a chunk whose `chunk_hash` (model, dims, text) is already stored reuses its vector, so editing one section embeds one chunk, moving a note embeds nothing, and renaming one re-embeds only its breadcrumbed chunks (its title is in each breadcrumb; its `misconception` chunks are reused) under the same ids. Chunks a changed file no longer produces and every chunk of a deleted file are removed; the file hashes are written last, so an interrupted run is redone. Bump `chunking.CHUNKER_VERSION` when the chunks change: every file is re-chunked, with vectors still reused for unchanged text. A different `EMBED_MODEL` or `EMBED_DIMS` drops the index and embeds everything again. A second question note with the same `id` is indexed by its path, with a warning; the file that held the id in the index keeps it, also through a rebuild or a chunker bump (`_claim_ids`), so path order never decides.
- **Embeddings** (`embed.py`): the `Embedder` protocol (provider-neutral, like `InterrogationService`); `OllamaEmbedder` posts to `/api/embed` with `dimensions` and normalises every vector. Qwen3-Embedding is asymmetric: queries carry `Instruct: <task>\nQuery:<text>` (`embed.query_text`), documents nothing.
- **Store** (`store.py` `VaultIndex`, the only code touching LanceDB): tables `chunks` (metadata, `text`, `vector`, a full-text index on `text` rebuilt after each change), `files`, `meta` (model, dims, chunker version). Exact vector search (a few hundred rows, no ANN index). Filters go through `where_of` / `sql_str`, which double single quotes; objectives are matched by `array_has(objectives, ...)`.
- **Reading** (`search.py`): `search` (hybrid by default: vector and BM25 ranks fused by `RRFReranker`; `vector` or `text` modes; one hit per note unless `per_note=False`); `similar` (the notes nearest to a note's mean vector, or the chunks nearest to a chunk; `--section-kind` / `--wrong-only` decide which chunks make the mean on both sides, `--kind` only which notes come back; a title two notes share is refused with their paths); `groups` (average-linkage agglomerative clustering in numpy, with each row's best partner cached so a merge rescans only the rows it touched; groups do not chain; at least 2 members; the default threshold is mean + 1.5 std of the pairwise similarities, since Qwen3's sit in a narrow band; `min_notes` keeps groups that span several notes; the stats show percentiles to choose `--threshold`). `distances.py` (`distances --by problem|capability|domain|category|objective|chapter [--group G]`) compares groupings the vault defines: hubs from `Wiki/problems.json` over their questions, domains and capabilities from `Wiki/capability_map.json` over their hubs (refs resolved like `qlib.problems.resolve_problem_ref`, pinned by a test), the rest over the index rows. Per group its cohesion and nearest groups; `misfits`, items nearer another group's centroid than to their own **with themselves left out of it** (else every member looks at home); the closest group `pairs` with shared members; and `placements` of ungrouped items (unmapped hubs for `domain`) with `no_close_group` when the best score is below the members' 10th percentile against their own group, so a hub whose domain is missing is not placed in the nearest wrong one. Larger groups have smoother centroids, so a small group's misfits and a big group's pull are both inflated: suggestions only. Generation stays with Claude; no local model is asked.
- The vault's `CLAUDE.md` (source `scripts/vault_skeleton/CLAUDE.md`) runs `index` as the last ingest step and starts queries and lint with `search` / `similar` / `groups`. The `claude-exam-vault` MCP server serves the same reads as tools (see `src/claude_exam/mcp_server.py` above).

Tests: `tests/test_rag_chunking.py`, `tests/test_rag_indexer.py`, `tests/test_rag_search.py`, `tests/test_rag_distances.py`, `tests/test_rag_cli.py` (a made-up vault and `FakeEmbedder` in `tests/rag_fixtures.py`; skipped without the extra).
