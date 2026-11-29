"""The ICA implementation of `InterrogationService`.

What is ICA-specific about a pipeline call lives here:
- the OpenAI-shaped reply (`choices[0].message.content`, `finish_reason`, `usage`);
- structured outputs: a `schema` is sent as a strict `json_schema` response format. ICA
  accepts it but honours it only as best effort (`scripts/probe_ica_schema.py`: one probe
  was followed by every model, a nested one was ignored by Sonnet, and Haiku once left out
  a required field). A model or gateway that refuses the format is asked again with
  `json_object`, and remembered for the life of this service;
- `THINKING_RESERVE` (in `IcaClient.chat_model`).
"""

import logging
from typing import Any, Protocol

from pydantic import BaseModel

from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.types import ChatReply, ChatRequest

logger = logging.getLogger(__name__)

# JSON-Schema keywords the structured-outputs grammar does not take; the code gates
# check those limits instead.
_UNSUPPORTED = frozenset(
    {
        "default",
        "title",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "maxItems",
        "uniqueItems",
        "examples",
    }
)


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


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema of `model` in the strict form structured outputs need: every
    object closed (`additionalProperties: false`) with all its properties required
    (an optional field stays nullable, so the model writes null), and no keyword the
    grammar does not support."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items() if k not in _UNSUPPORTED}
        if out.get("minItems", 0) > 1:
            out["minItems"] = 1
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out

    return walk(model.model_json_schema())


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


def _reply(data: dict[str, Any], model_id: str) -> ChatReply:
    choice = (data.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason")
    return ChatReply(
        text=(choice.get("message") or {}).get("content") or "",
        model_id=model_id,
        finish_reason=finish_reason,
        stopped_early=bool(finish_reason) and finish_reason != "stop",
        total_tokens=(data.get("usage") or {}).get("total_tokens", 0),
    )


class IcaInterrogationService:
    """`InterrogationService` over the ICA chat-models endpoint."""

    def __init__(self, client: IcaChat) -> None:
        self.client = client
        # Models whose gateway refused a `json_schema` response format.
        self._no_schema: set[str] = set()

    async def aclose(self) -> None:
        aclose = getattr(self.client, "aclose", None)
        if aclose is not None:
            await aclose()

    async def complete(self, request: ChatRequest) -> ChatReply:
        data = None
        if request.schema is not None and request.model not in self._no_schema:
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
                logger.warning("%s refused a json_schema reply; using json_object", request.model)
                self._no_schema.add(request.model)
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
        return _reply(data, request.model)


def ica_service(base_url: str, api_key: str) -> IcaInterrogationService:
    return IcaInterrogationService(IcaClient(base_url, api_key))
