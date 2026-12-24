"""The `/ica` routes."""

from typing import Any, Literal

from pydantic import BaseModel


class IcaChatRequest(BaseModel):
    prompt: str
    assistant: str | None = None
    max_tokens: int | None = None


class IcaChatResponse(BaseModel):
    reply: str
    finish_reason: str | None
    total_tokens: int
    assistant_id: str


class IcaAssistant(BaseModel):
    id: str
    name: str
    model: str | None = None


class IcaHealth(BaseModel):
    """`GET /ica/health`: 200 when `ok`, 503 otherwise, with this body either way."""

    ok: bool
    status: Literal["ok", "key_rejected", "rate_limited", "timeout", "unreachable", "error"]
    upstream_status: int | None = None
    detail: str
    seconds: float


class IcaAgentList(BaseModel):
    items: list[dict[str, Any]]
