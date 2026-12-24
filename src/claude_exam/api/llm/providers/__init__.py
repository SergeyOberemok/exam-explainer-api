"""Picks the model provider: the one place that names a concrete implementation."""

from claude_exam.api.core.config import Settings
from claude_exam.api.llm.errors import LlmNotConfigured
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.providers.ica.service import IcaInterrogationService
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ChatReply, ChatRequest


class NotConfigured:
    """The interrogation service of an API without provider settings: everything that needs
    no model works, and every model call says what is missing (`detail`; None: ICA's)."""

    def __init__(self, detail: str | None = None) -> None:
        self.detail = detail

    async def complete(self, request: ChatRequest) -> ChatReply:
        raise LlmNotConfigured(self.detail)

    async def aclose(self) -> None:
        pass


def ica_client(settings: Settings) -> IcaClient:
    """The raw ICA client; `LlmNotConfigured` without its address or key."""
    if not (settings.ica_url and settings.ica_api_key):
        raise LlmNotConfigured()
    return IcaClient(settings.ica_url, settings.ica_api_key)


def build_llm(settings: Settings) -> InterrogationService:
    """The interrogation service of `settings.llm_provider`. Add a provider by adding a
    package next to `ica/` and a branch here."""
    if settings.llm_provider == "ica":
        try:
            return IcaInterrogationService(ica_client(settings))
        except LlmNotConfigured:
            return NotConfigured()
    if settings.llm_provider == "claude":
        # The SDK is an optional extra, so it is imported only when it is asked for.
        try:
            from claude_exam.api.llm.providers.claude.service import ClaudeInterrogationService
        except ModuleNotFoundError as exc:
            if exc.name != "claude_agent_sdk":
                raise
            return NotConfigured("the Claude provider needs its SDK: uv sync --extra claude")
        return ClaudeInterrogationService()
    raise ValueError(f"unknown LLM provider {settings.llm_provider!r}")
