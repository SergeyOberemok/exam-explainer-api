"""The ICA implementation of `InterrogationService`.

What is ICA-specific about a pipeline call lives here:
- the OpenAI-shaped reply (`client.reply_of`: `choices[0].message.content`, `finish_reason`, `usage`);
- structured outputs: a `schema` is sent as a strict `json_schema` response format. ICA
  accepts it but honours it only as best effort (`scripts/probe_ica_schema.py`: one probe
  was followed by every model, a nested one was ignored by Sonnet, and Haiku once left out
  a required field). A model or gateway that refuses the format is asked again with
  `json_object`, and remembered for the life of this service; a `json_schema` reply that
  ends with `finish_reason` "tool_calls" (garbled, and repeated on a retry) is asked
  again with `json_object` for that call only;
- `THINKING_RESERVE` (in `IcaClient.chat_model`).
"""

import logging
from typing import Any, Protocol

from pydantic import BaseModel

from claude_exam.api.llm.providers.ica.client import reply_of
from claude_exam.api.llm.strict_schema import strict_schema
from claude_exam.api.llm.types import ChatReply, ChatRequest

logger = logging.getLogger(__name__)


class IcaChat(Protocol):
    """What the service needs of `IcaClient` (a test fake implements just this)."""

    async def chat_model(
        self,
        model_id: str,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        json_object: bool = False,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


def response_format(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": True,
            "schema": strict_schema(schema),
        },
    }


def _format_refused(exc: Exception) -> bool:
    detail = str(getattr(exc, "detail", "")).lower()
    return getattr(exc, "status_code", None) == 502 and any(
        word in detail for word in ("response_format", "json_schema", "output_format")
    )


def _garbled(data: dict[str, Any]) -> bool:
    """A `json_schema` reply that stopped as a tool call instead of an answer."""
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    return isinstance(first, dict) and first.get("finish_reason") == "tool_calls"


class IcaInterrogationService:
    """`InterrogationService` over the ICA chat-models endpoint."""

    def __init__(self, client: IcaChat) -> None:
        self.client = client
        # (model, schema name) pairs whose gateway refused a `json_schema` response
        # format: a refusal of one step's schema does not turn it off for the others.
        self._no_schema: set[tuple[str, str]] = set()

    async def aclose(self) -> None:
        aclose = getattr(self.client, "aclose", None)
        if aclose is not None:
            await aclose()

    async def complete(self, request: ChatRequest) -> ChatReply:
        data = None
        if request.schema is not None and (request.model, request.schema.__name__) not in self._no_schema:
            try:
                data = await self.client.chat_model(
                    request.model,
                    request.user,
                    system=request.system,
                    max_tokens=request.max_tokens,
                    response_format=response_format(request.schema),
                )
            except Exception as exc:
                if not _format_refused(exc):
                    raise
                logger.warning(
                    "%s refused the %s json_schema reply; using json_object from now on "
                    "for this model and schema: %s",
                    request.model,
                    request.schema.__name__,
                    str(getattr(exc, "detail", exc))[:300],
                )
                self._no_schema.add((request.model, request.schema.__name__))
            if data is not None and _garbled(data):
                # Seen with Sonnet: the gateway's structured output ends as a tool call
                # with tool markup inside the JSON. The same request gets the same reply,
                # so a retry does not help; this one call is asked again without the
                # schema (not remembered: other prompts come back fine).
                logger.warning(
                    "%s ended the %s json_schema reply with finish_reason='tool_calls'; "
                    "asking again with json_object",
                    request.model,
                    request.schema.__name__,
                )
                data = None
        if data is None:
            # `json_object` keeps fences and prose out of the reply; `extract_json` still
            # copes with them, for a gateway or model that ignores the flag.
            data = await self.client.chat_model(
                request.model,
                request.user,
                system=request.system,
                max_tokens=request.max_tokens,
                json_object=request.json_reply,
            )
        return reply_of(data, request.model)
