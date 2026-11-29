"""Picks the model provider: the one place that names a concrete implementation."""

from claude_exam.api.config import Settings
from claude_exam.api.llm.service import InterrogationService


def build_llm(settings: Settings) -> InterrogationService:
    """The interrogation service of `settings.llm_provider`. Add a provider by adding a
    package next to `ica/` and a branch here."""
    if settings.llm_provider == "ica":
        from claude_exam.api.llm.providers.ica.service import ica_service

        return ica_service(settings.ica_url, settings.ica_api_key)
    raise ValueError(f"unknown LLM provider {settings.llm_provider!r}")
