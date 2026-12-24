"""The raw HTTP client of the IBM Consulting Advantage (ICA) gateway.

The pipeline does not use it directly: it goes through `IcaInterrogationService`
(`service.py`). The `/ica` routes use it for what only ICA has (assistants, agents).
"""

import logging
import re
import time
from typing import Any

import httpx

from claude_exam.api.llm.errors import (
    LlmNotFound,
    LlmRateLimited,
    LlmRejected,
    LlmTimeout,
    LlmUnavailable,
)
from claude_exam.api.llm.types import ChatReply

logger = logging.getLogger(__name__)

# The ICA gateway rejects non-browser user agents with HTTP 403.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
# Claude's extended thinking consumes max_tokens before the visible answer.
THINKING_RESERVE = 5000
# Statuses of a request the gateway refused for what it is; asking again changes nothing.
REFUSED_STATUSES = frozenset({400, 401, 403, 404, 405, 413, 422})
TIMEOUT_SECONDS = 300

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def reply_of(data: dict[str, Any], model_id: str) -> ChatReply:
    """An OpenAI-shaped ICA reply (`choices[0].message.content`, `finish_reason`,
    `usage`) as a `ChatReply`."""
    choice = (data.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason")
    return ChatReply(
        text=(choice.get("message") or {}).get("content") or "",
        model_id=model_id,
        finish_reason=finish_reason,
        stopped_early=bool(finish_reason) and finish_reason != "stop",
        total_tokens=(data.get("usage") or {}).get("total_tokens", 0),
    )


# Models that support extended thinking and need the token reserve.
_THINKING_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5"}


class IcaClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.strip().rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            timeout=TIMEOUT_SECONDS,
        )
        self._assistant_ids: dict[str, str] = {}
        # Separate cache for agent name → id lookups (agents ≠ assistants).
        self._agent_ids: dict[str, str] = {}

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.monotonic()
        try:
            response = await self._http.request(method, path, json=json)
        except httpx.TimeoutException as exc:
            logger.warning("ICA %s %s timed out after %.1fs", method, path, time.monotonic() - started)
            raise LlmTimeout("ICA request timed out") from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "ICA %s %s failed after %.1fs: %s: %s",
                method,
                path,
                time.monotonic() - started,
                type(exc).__name__,
                exc,
            )
            raise LlmUnavailable(f"ICA request failed: {exc}") from exc

        elapsed = time.monotonic() - started
        if response.is_error:
            logger.warning(
                "ICA %s %s -> %d in %.1fs: %s",
                method,
                path,
                response.status_code,
                elapsed,
                response.text[:500],
            )
            detail = f"ICA returned {response.status_code}: {response.text[:500]}"
            # ICA reports upstream model rate limits as HTTP 400 with a litellm RateLimitError body.
            if response.status_code == 429 or "RateLimitError" in response.text:
                error = LlmRateLimited(detail)
            elif response.status_code in REFUSED_STATUSES:
                error = LlmRejected(detail)
            else:
                error = LlmUnavailable(detail)
            error.upstream_status = response.status_code
            raise error
        logger.debug("ICA %s %s -> %d in %.1fs", method, path, response.status_code, elapsed)
        try:
            data = response.json()
        except ValueError:
            data = None
        # A gateway in between may answer 200 with a page of its own.
        if not isinstance(data, dict):
            logger.warning("ICA %s %s answered no JSON object: %s", method, path, response.text[:500])
            error = LlmUnavailable("ICA answered without a JSON object")
            error.upstream_status = response.status_code
            raise error
        return data

    async def list_assistants(self) -> list[dict[str, Any]]:
        return (await self._request("GET", "/assistants")).get("data", [])

    async def list_agents(self) -> list[dict[str, Any]]:
        return (await self._request("GET", "/agents")).get("data", [])

    async def resolve_assistant_id(self, name_or_id: str) -> str:
        if UUID_RE.match(name_or_id):
            return name_or_id
        key = name_or_id.lower()
        if key in self._assistant_ids:
            return self._assistant_ids[key]
        for assistant in await self.list_assistants():
            if assistant.get("name", "").lower() == key:
                self._assistant_ids[key] = assistant["id"]
                return assistant["id"]
        raise LlmNotFound(f"ICA assistant not found: {name_or_id!r}")

    async def resolve_agent_id(self, name_or_id: str) -> str:
        """Resolve an agent name or id to its id (cached per name)."""
        if UUID_RE.match(name_or_id):
            return name_or_id
        key = name_or_id.lower()
        if key in self._agent_ids:
            return self._agent_ids[key]
        for agent in await self.list_agents():
            if agent.get("name", "").lower() == key:
                self._agent_ids[key] = agent["id"]
                return agent["id"]
        raise LlmNotFound(f"ICA agent not found: {name_or_id!r}")

    async def chat(
        self,
        assistant_id: str,
        prompt: str,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> dict[str, Any]:
        # temperature/top_p are omitted on purpose: ICA's Claude only allows the default.
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": assistant_id,
            "messages": messages,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens + THINKING_RESERVE
        return await self._request("POST", "/assistants/chat/completions", json=payload)

    async def ask_assistant(self, name_or_id: str, prompt: str, max_tokens: int | None = None) -> ChatReply:
        """Ask an assistant (by name or id) one prompt; the reply's `model_id` is the
        assistant's id."""
        assistant_id = await self.resolve_assistant_id(name_or_id)
        return reply_of(await self.chat(assistant_id, prompt, max_tokens), assistant_id)

    async def agent_chat(self, agent_id: str, prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
        """POST /agents/chat/completions — same shape as assistant chat."""
        payload: dict[str, Any] = {
            "model": agent_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens + THINKING_RESERVE
        return await self._request("POST", "/agents/chat/completions", json=payload)

    async def chat_model(
        self,
        model_id: str,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        json_object: bool = False,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /chat-models/chat/completions — raw model, no assistant system prompt.
        With `json_object` the gateway is asked for a bare JSON object (no markdown
        fence, no prose around it); the prompt must still describe the object.
        `response_format` is sent as given (for example a strict `json_schema`) and
        takes precedence over `json_object`."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        elif json_object:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            # Only sonnet/opus use extended thinking and need the token reserve.
            reserve = THINKING_RESERVE if model_id in _THINKING_MODELS else 0
            payload["max_tokens"] = max_tokens + reserve
        sent_format = (payload.get("response_format") or {}).get("type", "text")
        started = time.monotonic()
        data = await self._request("POST", "/chat-models/chat/completions", json=payload)
        usage = data.get("usage") or {}
        logger.info(
            "ICA call model=%s format=%s schema=%s max_tokens=%s finish_reason=%s "
            "tokens(prompt/completion/total)=%s/%s/%s in %.1fs",
            model_id,
            sent_format,
            ((payload.get("response_format") or {}).get("json_schema") or {}).get("name", "-"),
            payload.get("max_tokens"),
            ((data.get("choices") or [{}])[0]).get("finish_reason"),
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
            time.monotonic() - started,
        )
        return data
