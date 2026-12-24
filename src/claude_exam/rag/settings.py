from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from claude_exam.paths import REPO_ROOT

# The vault next to this repository, as in `scripts/qlib.vault.DEFAULT_VAULT`.
DEFAULT_VAULT = REPO_ROOT.parent / "claude-exam-questions"


def _resolve(value: str | Path | None, default: Path) -> Path:
    """A path from the settings: unset or empty means `default`; a relative path is taken
    from the repository folder, never from the working directory (an MCP server may run
    anywhere)."""
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value).strip()).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


class RagSettings(BaseSettings):
    """The vault index's settings, from the environment or `.env`. Kept apart from the
    API's `Settings` so the indexer needs no database or ICA settings."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    vault_path: str | None = None
    # Where the LanceDB files live; default `<vault>/.rag/lancedb`.
    rag_index_path: str | None = None
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "qwen3-embedding:latest"
    # Qwen3-Embedding is trained with Matryoshka dimensions: a shorter vector keeps most of
    # its quality. Changing the model or this value re-embeds the whole vault.
    embed_dims: int = 1024
    embed_batch: int = 16
    embed_timeout: float = 600.0

    @property
    def vault(self) -> Path:
        return _resolve(self.vault_path, DEFAULT_VAULT)

    @property
    def index_path(self) -> Path:
        return _resolve(self.rag_index_path, self.vault / ".rag" / "lancedb")


@lru_cache
def get_rag_settings() -> RagSettings:
    return RagSettings()
