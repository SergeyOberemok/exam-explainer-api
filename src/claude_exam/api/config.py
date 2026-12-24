import os
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from claude_exam.paths import REPO_ROOT


class PipelineSettings(BaseSettings):
    """What the pipeline reads at import, apart from `Settings`: none of it is required, so
    a script without a `.env` gets the defaults, and a wrong value fails loudly."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # Optional pipeline steps switched off (comma list; `pipeline.hold.OPTIONAL_STAGES`
    # only): no job runs them, the reports show them "off" and compose leaves out what
    # they stored. Their stored results stay. "" turns every step on. Default: the
    # steps whose results were barely read (2026-12-20; the frame step replaces the story
    # and the beat).
    pipeline_disabled_steps: str = "highlights,story,beat,resolve,playout"


class Settings(PipelineSettings):
    database_url: str
    # The model provider the pipeline asks (`llm.providers.build_llm`).
    llm_provider: Literal["ica"] = "ica"
    # Both are needed to ask ICA. Without them the API still starts and serves the game;
    # only what asks the model fails (503 `llm_not_configured`).
    ica_api_key: str | None = None
    ica_url: str | None = None
    ica_assistant: str | None = None
    # When set, the study routes (/questions, /examination, /ica, /v1/search/questions),
    # which return the answer key, require an `X-API-Key` header with this value.
    # The game routes stay open. Unset keeps every route open.
    api_key: str | None = None
    # Questions a pipeline job sends to ICA at the same time. Lower it when ICA
    # answers with rate limits; 1 processes one question after the other.
    pipeline_concurrency: int = 3
    # Logging of the `claude_exam` loggers (`logging_config.configure_logging`): stdout,
    # text lines or JSON lines.
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def database_url(override: str | None = None) -> str:
    """The database a script works on: `override` (its DATABASE_URL argument), else the
    `DATABASE_URL` environment variable, else the one in `.env`."""
    if override:
        return override
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    return get_settings().database_url
