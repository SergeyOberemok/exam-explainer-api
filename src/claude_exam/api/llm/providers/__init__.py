"""Picks the model provider: the one place that names a concrete implementation."""

from claude_exam.api.core.config import Settings
from claude_exam.api.llm.errors import LlmNotConfigured
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.providers.ica.service import IcaInterrogationService
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ChatReply, ChatRequest


class NotConfigured:
    """The interrogation service of an API without provider settings: everything that needs
    no model works, and every model call says what is missing."""

    async def complete(self, request: ChatRequest) -> ChatReply:
        raise LlmNotConfigured()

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
    raise ValueError(f"unknown LLM provider {settings.llm_provider!r}")
