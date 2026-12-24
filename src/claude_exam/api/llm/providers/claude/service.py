"""The Claude implementation of `InterrogationService`: Claude Code on this machine, run by
the Claude Agent SDK with the login of its user (a claude.ai subscription).

For the owner's own work while ICA is down, not for serving others. What is specific to it:

- **Isolation.** Claude Code would add the project's CLAUDE.md, memory, hooks, skills, tools
  and MCP servers to a session, and the vault's server holds the answer key. `_options` turns
  all of it off, `_check_session` stops a session that still has any, and `verbatim_prompts`
  keeps an "@file" or a "/command" in a question from being expanded.
- **The subscription pays.** An API key or gateway address in the environment is blanked, and a
  session that reports a key is stopped.
- **Its own event loop.** `uvicorn --reload` runs a `SelectorEventLoop` on Windows, which
  cannot start a subprocess, so each call runs in a thread with a loop that can.
- **Usage limits.** Once a limit is reached, calls for that model fail at once until it resets.
"""

import asyncio
import json
import logging
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    CLINotFoundError,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    SystemMessage,
    query,
)

from claude_exam.api.core.logging_config import clip
from claude_exam.api.llm.errors import (
    LlmBadReply,
    LlmCutOff,
    LlmError,
    LlmNotConfigured,
    LlmRateLimited,
    LlmRejected,
    LlmTimeout,
    LlmUnavailable,
    LlmUsageLimit,
)
from claude_exam.api.llm.strict_schema import strict_schema
from claude_exam.api.llm.types import ChatReply, ChatRequest

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 300
# Thinking counts against the token limit before the visible answer (always on in Sonnet 5.6).
THINKING_RESERVE = 5000
# A reply with a schema is a call of the tool the SDK adds; a wrong one is asked for again.
SCHEMA_TURNS = 6
SCHEMA_TOOL = "StructuredOutput"
# What would send the call to another account or address than the login of Claude Code.
_BLANKED = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")

_NO_LOGIN = frozenset({"authentication_failed", "oauth_org_not_allowed", "account_on_hold"})
_REFUSED = frozenset({"invalid_request", "model_not_found", "billing_error"})
_REFUSED_STATUSES = frozenset({400, 402, 404, 413, 422})
_NO_USABLE_REPLY = frozenset({"error_max_structured_output_retries", "error_max_turns"})
_UNFINISHED = frozenset({"max_tokens", "refusal", "model_context_window_exceeded"})


@dataclass
class _Outcome:
    """What a session said about itself, as far as it got."""

    result: ResultMessage | None = None
    # `AssistantMessage.error`: a plain string, since the CLI sends more than the SDK's type.
    error: str | None = None
    limit: RateLimitInfo | None = None


def _options(request: ChatRequest, folder: Path) -> ClaudeAgentOptions:
    # A file, since Windows limits the length of a command line.
    system = folder / "system.md"
    system.write_text(request.system, encoding="utf-8")
    cwd = folder / "empty"
    cwd.mkdir()
    env = dict.fromkeys(_BLANKED, "") | {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    if request.max_tokens is not None:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(request.max_tokens + THINKING_RESERVE)
    schema = request.schema
    return ClaudeAgentOptions(
        model=request.model,
        system_prompt={"type": "file", "path": str(system)},
        output_format=None if schema is None else {"type": "json_schema", "schema": strict_schema(schema)},
        max_turns=1 if schema is None else SCHEMA_TURNS,
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        verbatim_prompts=True,
        cwd=cwd,
        env=env,
        extra_args={"no-session-persistence": None},
        stderr=lambda line: logger.debug("Claude Code: %s", clip(line, 500)),
    )


def _check_session(data: dict[str, Any]) -> None:
    """Stops a session that is not isolated or would bill an API key (its init message)."""
    tools = [t for t in data.get("tools") or [] if t != SCHEMA_TOOL]
    servers = [s.get("name") if isinstance(s, dict) else s for s in data.get("mcp_servers") or []]
    key = data.get("apiKeySource")
    logger.debug(
        "Claude session model=%s key=%s tools=%s mcp_servers=%s", data.get("model"), key, tools, servers
    )
    if tools or servers:
        raise LlmNotConfigured(f"the Claude session is not isolated (tools: {tools}, MCP servers: {servers})")
    if key not in (None, "none"):
        raise LlmNotConfigured(f"Claude Code would bill an API key ({key}), not the subscription")


def _error_of(outcome: _Outcome, exc: Exception | None) -> LlmError:
    """The failure of a session as one of the pipeline's errors."""
    result = outcome.result
    status = result.api_error_status if result else None
    said = (result.result or "; ".join(result.errors or [])) if result else ""
    detail = clip(said or str(exc or "") or "no result", 500)
    kind = outcome.error
    if isinstance(exc, CLINotFoundError):
        error: LlmError = LlmNotConfigured(f"Claude Code was not found: {detail}")
    elif kind in _NO_LOGIN or status in (401, 403):
        error = LlmNotConfigured(f"Claude Code has no valid login (run `claude auth login`): {detail}")
    elif kind == "rate_limit" or status == 429:
        limit = outcome.limit
        if limit is not None and limit.status == "rejected":
            error = _usage_limit(limit.resets_at)
        else:
            error = LlmRateLimited(f"Claude is rate limiting: {detail}")
    elif kind == "max_output_tokens":
        error = LlmCutOff(f"Claude's reply was cut off at the token limit: {detail}")
    elif kind in _REFUSED or status in _REFUSED_STATUSES:
        error = LlmRejected(f"Claude refused the request: {detail}")
    elif result is not None and result.subtype in _NO_USABLE_REPLY:
        error = LlmBadReply(f"Claude gave no reply of the asked shape ({result.subtype}): {detail}")
    else:
        error = LlmUnavailable(f"Claude failed: {detail}")
    error.upstream_status = status
    return error


def _usage_limit(resets_at: float | None) -> LlmUsageLimit:
    when = f"; it resets at {datetime.fromtimestamp(resets_at):%Y-%m-%d %H:%M}" if resets_at else ""
    return LlmUsageLimit(f"the usage limit of the Claude subscription is reached{when}")


async def _in_own_loop[T](work: Callable[[], Awaitable[T]]) -> T:
    """Runs `work()` in a thread, on a loop that can start subprocesses. Cancelling the caller
    cancels it there, so no session outlives the job that asked."""
    running: list[tuple[asyncio.AbstractEventLoop, asyncio.Task]] = []
    abandoned = False

    async def main() -> T | None:
        running.append((asyncio.get_running_loop(), asyncio.current_task()))
        if abandoned:
            return None
        try:
            return await work()
        except asyncio.CancelledError:
            return None  # nobody waits for it any more

    factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
    thread = asyncio.ensure_future(asyncio.to_thread(lambda: asyncio.run(main(), loop_factory=factory)))
    try:
        return await asyncio.shield(thread)
    except asyncio.CancelledError:
        abandoned = True
        for loop, task in running:
            with suppress(RuntimeError):  # it finished meanwhile and its loop is closed
                loop.call_soon_threadsafe(task.cancel)
        raise


class ClaudeInterrogationService:
    """`InterrogationService` over Claude Code: one session per request."""

    def __init__(self) -> None:
        # Model -> when its usage limit resets (Unix time).
        self._limited_until: dict[str, float] = {}

    async def aclose(self) -> None:
        pass

    async def complete(self, request: ChatRequest) -> ChatReply:
        until = self._limited_until.get(request.model, 0)
        if until > time.time():
            raise _usage_limit(until)
        started = time.monotonic()
        outcome = _Outcome()
        try:
            await _in_own_loop(lambda: self._session(request, outcome))
        except LlmError:
            raise
        except TimeoutError as exc:
            logger.warning("Claude call model=%s timed out after %ds", request.model, TIMEOUT_SECONDS)
            raise LlmTimeout("the Claude call timed out") from exc
        except (ClaudeSDKError, OSError) as exc:
            raise self._failed(request, outcome, exc) from exc
        result = outcome.result
        if result is None or result.is_error:
            raise self._failed(request, outcome, None)
        usage = result.usage or {}
        prompt = sum(
            usage.get(name) or 0
            for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        completion = usage.get("output_tokens") or 0
        logger.info(
            "Claude call model=%s schema=%s max_tokens=%s finish_reason=%s turns=%d "
            "tokens(prompt/completion/total)=%d/%d/%d in %.1fs",
            request.model,
            request.schema.__name__ if request.schema else "-",
            request.max_tokens,
            result.stop_reason,
            result.num_turns,
            prompt,
            completion,
            prompt + completion,
            time.monotonic() - started,
        )
        if result.structured_output is not None:
            text = json.dumps(result.structured_output, ensure_ascii=False)
        else:
            text = result.result or ""
        return ChatReply(
            text=text,
            model_id=request.model,
            finish_reason=result.stop_reason,
            stopped_early=result.stop_reason in _UNFINISHED,
            total_tokens=prompt + completion,
        )

    async def _session(self, request: ChatRequest, outcome: _Outcome) -> None:
        """Runs one session and notes in `outcome` what it reports."""
        # Windows may still hold the folder for a moment after the process ended.
        with TemporaryDirectory(prefix="claude-exam-", ignore_cleanup_errors=True) as folder:
            options = _options(request, Path(folder))
            async with (
                asyncio.timeout(TIMEOUT_SECONDS),
                aclosing(query(prompt=request.user, options=options)) as messages,
            ):
                async for message in messages:
                    if isinstance(message, SystemMessage) and message.subtype == "init":
                        _check_session(message.data)
                    elif isinstance(message, AssistantMessage) and message.error:
                        outcome.error = message.error
                    elif isinstance(message, RateLimitEvent):
                        outcome.limit = message.rate_limit_info
                    elif isinstance(message, ResultMessage):
                        outcome.result = message

    def _failed(self, request: ChatRequest, outcome: _Outcome, exc: Exception | None) -> LlmError:
        error = _error_of(outcome, exc)
        if isinstance(error, LlmUsageLimit) and outcome.limit and outcome.limit.resets_at:
            self._limited_until[request.model] = outcome.limit.resets_at
        logger.warning(
            "Claude call model=%s failed: %s: %s", request.model, type(error).__name__, error.detail
        )
        return error
