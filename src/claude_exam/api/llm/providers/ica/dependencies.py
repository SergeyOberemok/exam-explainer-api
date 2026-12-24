from typing import Annotated

from fastapi import Depends, Request

from claude_exam.api.llm.errors import LlmNotConfigured, ProviderNotIca
from claude_exam.api.llm.providers import NotConfigured
from claude_exam.api.llm.providers.ica.client import IcaClient


async def get_ica_client(request: Request) -> IcaClient:
    """The raw ICA client, for the `/ica` routes (assistants and agents are ICA-only).
    503 when the configured provider is not ICA, or has no settings."""
    client = getattr(request.app.state, "ica_client", None)
    if client is None:
        if isinstance(getattr(request.app.state, "llm", None), NotConfigured):
            raise LlmNotConfigured()
        raise ProviderNotIca()
    return client


IcaClientDep = Annotated[IcaClient, Depends(get_ica_client)]
