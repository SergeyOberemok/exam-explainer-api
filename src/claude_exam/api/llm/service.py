"""The abstract interrogation service: what the pipeline needs from a model provider."""

from typing import Protocol, runtime_checkable

from claude_exam.api.llm.types import ChatReply, ChatRequest


@runtime_checkable
class InterrogationService(Protocol):
    """Answers one `ChatRequest` with one `ChatReply`.

    An implementation raises the errors of `llm.errors` (`LlmRateLimited`, `LlmTimeout`,
    `LlmUnavailable`, ...), which a job retries by their status code; it never returns a
    provider's raw response. A protocol, not a base class: anything with these two
    methods is a service (the test fakes are)."""

    async def complete(self, request: ChatRequest) -> ChatReply: ...

    async def aclose(self) -> None: ...
