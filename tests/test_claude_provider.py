"""The Claude provider over a fake of the Agent SDK's `query`: no login, no subprocess."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

pytest.importorskip("claude_agent_sdk")

from claude_agent_sdk import (
    AssistantMessage,
    CLIConnectionError,
    CLINotFoundError,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    SystemMessage,
)

from claude_exam.api.core.config import Settings
from claude_exam.api.llm import errors
from claude_exam.api.llm.ask import ask_json
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.providers.claude import service
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ChatRequest

pytestmark = pytest.mark.anyio
MODEL = "claude-sonnet-5-6"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Shape(BaseModel):
    name: str


def init(**data):
    return SystemMessage("init", {"model": MODEL, "apiKeySource": "none", "tools": [], **data})


def result(**fields):
    base = {"subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": False}
    base |= {"num_turns": 1, "session_id": "s", "stop_reason": "end_turn"}
    base |= {"usage": {"input_tokens": 3, "cache_read_input_tokens": 4, "output_tokens": 5}}
    return ResultMessage(**(base | fields))


def said(error):
    return AssistantMessage(content=[], model=MODEL, error=error)


def limited(status="rejected", resets_at=None):
    return RateLimitEvent(RateLimitInfo(status=status, resets_at=resets_at), "u", "s")


@pytest.fixture
def sdk(monkeypatch):
    """Plays `sdk.script` (messages, or an exception to raise) for every call."""

    class Fake:
        script: list = []
        calls: list = []

        async def query(self, *, prompt, options):
            system = Path(options.system_prompt["path"]).read_text(encoding="utf-8")
            self.calls.append((prompt, system, options, list(Path(options.cwd).iterdir())))
            for item in self.script:
                if isinstance(item, Exception):
                    raise item
                yield item

    fake = Fake()
    fake.script, fake.calls = [], []
    monkeypatch.setattr(service, "query", fake.query)
    return fake


def ask(**fields):
    return ChatRequest(**({"model": MODEL, "system": "système", "user": "@CLAUDE.md"} | fields))


async def test_a_session_gets_the_two_messages_and_nothing_else(sdk, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-stray")
    sdk.script = [init(), result(result='{"a": 1}')]
    llm = build_llm(Settings(_env_file=None, database_url="mongodb://x/y", llm_provider="claude"))
    assert isinstance(llm, InterrogationService)
    reply = await llm.complete(ask(max_tokens=100))
    assert (reply.text, reply.finish_reason, reply.stopped_early) == ('{"a": 1}', "end_turn", False)
    assert (reply.model_id, reply.total_tokens) == (MODEL, 12)
    ((prompt, system, options, files),) = sdk.calls
    assert (prompt, system, files) == ("@CLAUDE.md", "système", [])
    assert (options.tools, options.setting_sources, options.mcp_servers) == ([], [], {})
    assert options.strict_mcp_config and options.verbatim_prompts
    assert "no-session-persistence" in options.extra_args
    assert options.env["ANTHROPIC_API_KEY"] == options.env["ANTHROPIC_BASE_URL"] == ""
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == str(100 + service.THINKING_RESERVE)
    assert options.output_format is None
    assert not Path(options.cwd).exists()


async def test_a_schema_is_asked_for_and_its_object_is_the_reply(sdk):
    sdk.script = [init(tools=["StructuredOutput"]), result(structured_output={"name": "é"}, result="Done.")]
    parsed, meta = await ask_json(
        service.ClaudeInterrogationService(), MODEL, "u", system="s", what="x", schema=Shape
    )
    assert parsed == {"name": "é"} and meta.model_id == MODEL
    sent = sdk.calls[0][2].output_format
    assert sent["type"] == "json_schema" and sent["schema"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "found, what",
    [
        ({"tools": ["Read"]}, "not isolated"),
        ({"mcp_servers": [{"name": "claude-exam-vault"}]}, "not isolated"),
        ({"apiKeySource": "ANTHROPIC_API_KEY"}, "API key"),
    ],
)
async def test_a_session_with_tools_servers_or_a_key_is_stopped(sdk, found, what):
    sdk.script = [init(**found), result(result="{}")]
    with pytest.raises(errors.LlmNotConfigured, match=what):
        await service.ClaudeInterrogationService().complete(ask())


FAILED = {"is_error": True, "result": "API Error"}


@pytest.mark.parametrize(
    "script, error, retried",
    [
        ([limited(), said("rate_limit"), result(**FAILED)], errors.LlmUsageLimit, False),
        ([result(**FAILED, api_error_status=429)], errors.LlmRateLimited, True),
        ([result(**FAILED, api_error_status=529)], errors.LlmUnavailable, True),
        ([CLIConnectionError("died")], errors.LlmUnavailable, True),
        ([], errors.LlmUnavailable, True),
        ([TimeoutError()], errors.LlmTimeout, True),
        ([said("authentication_failed"), result(**FAILED)], errors.LlmNotConfigured, False),
        ([CLINotFoundError()], errors.LlmNotConfigured, False),
        ([said("model_not_found"), result(**FAILED)], errors.LlmRejected, False),
        ([result(**FAILED, api_error_status=400)], errors.LlmRejected, False),
        ([said("max_output_tokens"), result(**FAILED)], errors.LlmCutOff, False),
        ([result(is_error=True, subtype="error_max_structured_output_retries")], errors.LlmBadReply, True),
    ],
)
async def test_failures_become_the_pipelines_errors(sdk, script, error, retried):
    sdk.script = script
    with pytest.raises(errors.LlmError) as failed:
        await service.ClaudeInterrogationService().complete(ask())
    assert type(failed.value) is error and failed.value.retryable is retried


async def test_a_reply_cut_off_at_the_token_limit_is_not_retried(sdk):
    sdk.script = [result(result='{"a": "b', stop_reason="max_tokens")]
    with pytest.raises(errors.LlmCutOff):
        await ask_json(service.ClaudeInterrogationService(), MODEL, "u", system="s", what="x")


async def test_after_a_usage_limit_nothing_is_started_until_it_resets(sdk):
    llm = service.ClaudeInterrogationService()
    sdk.script = [limited(resets_at=int(time.time()) + 3600), said("rate_limit"), result(**FAILED)]
    for _ in range(3):
        with pytest.raises(errors.LlmUsageLimit, match="resets at"):
            await llm.complete(ask())
    assert len(sdk.calls) == 1
    llm._limited_until[MODEL] = time.time() - 1
    sdk.script = [result(result="{}")]
    assert (await llm.complete(ask())).text == "{}"


async def test_the_log_has_the_call_but_neither_prompts_nor_keys(sdk, monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    caplog.set_level("DEBUG", logger="claude_exam")
    sdk.script = [init(), result(result="{}")]
    await service.ClaudeInterrogationService().complete(ask(user="the question", system="the rules"))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Claude call model=claude-sonnet-5-6" in text and "=7/5/12" in text
    assert not any(s in text for s in ("sk-secret", "the question", "the rules"))


async def test_cancelling_the_caller_ends_the_session(monkeypatch):
    started, ended = threading.Event(), threading.Event()

    async def endless(*, prompt, options):
        started.set()
        try:
            await asyncio.sleep(60)
            yield
        finally:
            ended.set()

    monkeypatch.setattr(service, "query", endless)
    call = asyncio.create_task(service.ClaudeInterrogationService().complete(ask()))
    assert await asyncio.to_thread(started.wait, 5)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert await asyncio.to_thread(ended.wait, 5)


def test_a_session_can_start_a_process_from_the_loop_of_uvicorns_reload():
    async def work():
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", "print(7)", stdout=-1)
        return (await process.communicate())[0].strip()

    async def main():
        return await service._in_own_loop(work)

    assert asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop) == b"7"


@pytest.mark.parametrize("provider, model", [("ica", "claude-sonnet-5-5"), ("claude", MODEL)])
def test_the_default_model_follows_the_provider(provider, model, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    code = (
        "import json; from claude_exam.api.llm.types import DEFAULT_MODEL; print(json.dumps(DEFAULT_MODEL))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == model
