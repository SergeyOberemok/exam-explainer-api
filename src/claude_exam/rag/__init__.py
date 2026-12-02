"""Retrieval over the study vault (`../claude-exam-questions`).

An incremental indexer turns the vault's question notes and wiki pages into chunks,
embeds them locally with Ollama and keeps them in an embedded LanceDB table under
`<vault>/.rag/`. Search, nearest neighbours and grouping read that table. Nothing here
generates text: Claude reads what retrieval returns and does the analysis.

Pipeline: `notes` (a file → `Note`) → `chunking` (a note → `Chunk`s) → `embed`
(`Embedder`, `OllamaEmbedder`) → `store` (`VaultIndex`) → `indexer.sync` (what changed
since the last run) → `search` (`search`, `similar`, `groups`). CLI: `python -m
claude_exam.rag`. Needs the `rag` extra (`uv run --extra rag ...`).

MongoDB stays the source of truth; the vault is built from it, and this index is built
from the vault. Delete `<vault>/.rag/` to rebuild it from scratch.
"""
