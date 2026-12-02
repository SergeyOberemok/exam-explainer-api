"""Who updates the index, and when.

Several Claude Code sessions (the API repo, the game, the vault) each start their own
server over the same `.rag/lancedb`. Lance commits optimistically, so concurrent writers
from several processes can conflict, and a cold sync embeds every chunk with the 8B model,
which no tool call should do by surprise. So:

- a read-only server never writes the index: it reports how far behind it is;
- a server started with `--allow-writes` (the vault's) brings it up to date before a read,
  but only incrementally: a rebuild or re-chunk is left to the `reindex` tool or the CLI;
- an index built with another model or size cannot be compared with a query vector, so
  searches then run on keywords only.

One lock per process serialises index work: mcp 2.x runs sync tools in worker threads.
"""

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

from claude_exam.rag.embed import Embedder, EmbedError
from claude_exam.rag.indexer import IndexState, index_state, sync
from claude_exam.rag.store import VaultIndex
from claude_exam.vault_mcp.models import IndexInfo

logger = logging.getLogger(__name__)

UPDATE_HINT = (
    "update it from the vault's session (the reindex tool) or run "
    "`uv run --extra rag python -m claude_exam.rag index` in exam-explainer-api"
)


@dataclass
class Prepared:
    info: IndexInfo
    rebuild: str  # the index needs a rebuild: query vectors cannot be compared with it
    warnings: list[str] = field(default_factory=list)


class IndexGuard:
    def __init__(
        self, vault: Path, index: VaultIndex, embedder: Embedder, writes: bool
    ) -> None:
        self.vault = vault
        self.index = index
        self.embedder = embedder
        self.writes = writes
        self.lock = threading.RLock()

    def state(self) -> IndexState:
        return index_state(self.vault, self.index, self.embedder.model, self.embedder.dims)

    def prepare(self) -> Prepared:
        """The index's state before a read, after an incremental sync when this server
        may write. Call with `lock` held."""
        state = self.state()
        warnings: list[str] = []
        synced = False
        if self.writes and state.pending and not (state.rebuild or state.rechunk):
            try:
                report = sync(self.vault, self.index, self.embedder)
                warnings.extend(report.warnings)
                state = self.state()
                synced = True
            except EmbedError as exc:
                warnings.append(f"the index was not updated: {exc}")
        if state.pending and not synced:
            if self.index.count() == 0:
                warnings.append(f"the index is empty: {UPDATE_HINT}")
            else:
                warnings.append(
                    f"the index is behind the vault ({state.pending}; "
                    f"{len(state.changed)} changed, {len(state.removed)} removed), so "
                    f"results may miss recent edits: {UPDATE_HINT}"
                )
        info = IndexInfo(
            pending=state.pending,
            changed=len(state.changed),
            removed=len(state.removed),
            synced=synced,
        )
        return Prepared(info, state.rebuild, warnings)

    def reindex(self, rebuild: bool = False, dry_run: bool = False) -> dict:
        with self.lock:
            return sync(
                self.vault, self.index, self.embedder, rebuild=rebuild, dry_run=dry_run
            ).as_dict()
