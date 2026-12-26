"""The pipeline works with any `InterrogationService`, not only ICA's: a provider that has
only `complete` and its own stop reasons drives a whole job."""

import pytest

from claude_exam.api.llm.errors import LlmBadReply, LlmRejected
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ChatReply, ChatRequest
from claude_exam.api.pipeline import batch
from test_jobs import TAGGABLE, FakeMongo, ScriptedIca, in_chapter, run_job

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


class OtherProvider:
    """Not ICA: no `chat_model`, no OpenAI reply shape, an Anthropic-style stop reason.
    The replies come from the scripted ICA fake's content only."""

    def __init__(self, finish_reason: str = "end_turn", stopped_early: bool = False):
        self.script = ScriptedIca()
        self.requests: list[ChatRequest] = []
        self.finish_reason, self.stopped_early = finish_reason, stopped_early

    async def complete(self, request: ChatRequest) -> ChatReply:
        self.requests.append(request)
        raw = await self.script.chat_model(
            request.model, request.user, system=request.system, max_tokens=request.max_tokens
        )
        return ChatReply(
            text=raw["choices"][0]["message"]["content"],
            model_id=request.model,
            finish_reason=self.finish_reason,
            stopped_early=self.stopped_early,
            total_tokens=7,
        )

    async def aclose(self) -> None:
        pass


async def test_another_provider_drives_a_full_job_to_a_game_document():
    q = in_chapter(section=TAGGABLE)
    mongo, llm = FakeMongo([q]), OtherProvider()
    assert isinstance(llm, InterrogationService)
    job = await run_job(mongo, llm, [q["_id"]], "full")
    assert (job.status, job.succeeded, job.failed) == ("completed", 1, 0)
    assert llm.script.calls == [
        "objectives",
        "decompose",
        "background",
        "analogy",
        "frame",
        "flow",
        "option_flows",
    ]
    # The schema is passed as a type; how to honour it is the provider's business.
    assert any(r.schema is not None for r in llm.requests)
    db = mongo.get_default_database()
    game = await db["game_question"].find_one({"question_id": str(q["_id"])})
    assert game is not None and game["public"]["tools"]
    record = await db["question_objectives"].find_one({"question_id": str(q["_id"])})
    assert record["ica"] == {
        "model_id": record["ica"]["model_id"],
        "finish_reason": "end_turn",
        "total_tokens": 7,
        "attempts": 1,
        "input_tokens": None,
        "cached_tokens": None,
        "output_tokens": None,
        "rejected": [],
    }


async def test_a_call_records_the_tokens_and_the_faults_of_every_reply():
    from claude_exam.api.llm.ask import ask_validated

    class Say:
        replies = ["no JSON", '{"n": 1}', '{"n": 2}']

        async def complete(self, request):
            return ChatReply(
                self.replies.pop(0), "m", "stop", False, 10, input_tokens=8, cached_tokens=3, output_tokens=2
            )

    def validate(parsed):
        return [] if parsed["n"] == 2 else ["n must be 2"]

    parsed, meta = await ask_validated(Say(), "m", "u", system="s", what="x", validate=validate)
    assert parsed == {"n": 2} and meta.attempts == 3
    assert meta.rejected == [["no JSON object"], ["n must be 2"]]
    # The reply that was no JSON raised before its tokens were known here.
    assert (meta.total_tokens, meta.input_tokens, meta.cached_tokens, meta.output_tokens) == (20, 16, 6, 4)


async def test_a_reply_the_provider_marks_unfinished_is_a_bad_reply():
    from claude_exam.api.llm.ask import ask_json

    llm = OtherProvider(finish_reason="max_tokens", stopped_early=True)
    with pytest.raises(LlmBadReply) as exc:
        await ask_json(llm, "claude-sonnet-5-5", "x", system="learning objective", what="objectives")
    assert exc.value.status_code == 502 and "max_tokens" in exc.value.detail


@pytest.mark.parametrize(
    "status, body, error",
    [
        (401, "no", "LlmRejected"),
        (400, "bad", "LlmRejected"),
        (400, "RateLimitError", "LlmRateLimited"),
        (429, "", "LlmRateLimited"),
        (500, "", "LlmUnavailable"),
        (503, "", "LlmUnavailable"),
    ],
)
async def test_the_ica_client_marks_refused_requests_not_retryable(status, body, error):
    import httpx

    from claude_exam.api.llm import errors
    from claude_exam.api.llm.providers.ica.client import IcaClient

    client = IcaClient.__new__(IcaClient)
    client._http = httpx.AsyncClient(
        base_url="http://ica", transport=httpx.MockTransport(lambda r: httpx.Response(status, text=body))
    )
    with pytest.raises(errors.LlmError) as exc:
        await client._request("GET", "/x")
    assert type(exc.value) is getattr(errors, error)
    assert exc.value.retryable == (error != "LlmRejected")
    assert exc.value.status_code == (429 if error == "LlmRateLimited" else 502)


def test_extract_json_takes_the_first_object_when_more_follows():
    from claude_exam.api.llm.json_reply import extract_json

    assert extract_json('{"a": 1}\n{"a": 2}') == {"a": 1}
    assert extract_json('{"a": 1}\nHope this helps.') == {"a": 1}
    assert extract_json('Here: {"a": {"b": 1}} done {x}') == {"a": {"b": 1}}


async def test_ask_json_keeps_the_reply_text_on_a_failure():
    from claude_exam.api.llm.ask import ask_json
    from claude_exam.api.llm.errors import LlmBadReply, LlmCutOff
    from claude_exam.api.llm.types import ChatReply

    class Say:
        def __init__(self, text, finish="stop"):
            self.reply = ChatReply(
                text=text, model_id="m", finish_reason=finish, stopped_early=finish != "stop"
            )

        async def complete(self, request):
            return self.reply

    for llm, error in (
        (Say("not json at all"), LlmBadReply),
        (Say('{"cut": "of', "length"), LlmCutOff),
    ):
        with pytest.raises(error) as exc:
            await ask_json(llm, "m", "u", system="s", what="x")
        assert exc.value.reply == llm.reply.text


async def test_the_ica_client_logs_each_call_without_its_key(caplog):
    import httpx

    from claude_exam.api.llm.providers.ica.client import IcaClient

    secret = "sentinel-ica-key-123"
    caplog.set_level("DEBUG", logger="claude_exam")

    def answer(request):
        if "boom" in request.content.decode():
            return httpx.Response(400, text="x" * 2000)
        body = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
        }
        return httpx.Response(200, json=body)

    client = IcaClient("http://ica", secret)
    client._http = httpx.AsyncClient(
        base_url="http://ica",
        headers={"Authorization": f"Bearer {secret}"},
        transport=httpx.MockTransport(answer),
    )
    await client.chat_model("claude-sonnet-5-5", "hi", max_tokens=100, json_object=True)
    (call,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ICA call")]
    assert "model=claude-sonnet-5-5" in call and "format=json_object" in call
    assert "finish_reason=length" in call and "tokens(prompt/completion/total)=11/22/33" in call

    with pytest.raises(LlmRejected):
        await client.chat_model("claude-sonnet-5-5", "boom")
    (refused,) = [r.getMessage() for r in caplog.records if "-> 400" in r.getMessage()]
    assert len(refused) < 700  # the body is cut to 500 characters
    assert all(secret not in r.getMessage() for r in caplog.records)
