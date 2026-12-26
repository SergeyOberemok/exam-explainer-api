"""What goes into a model call and what comes back, whatever the provider."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from claude_exam.api.core.config import PipelineSettings

# Models a pipeline job or call may use (validated on the routes, listed by
# `GET /evaluate/options`). Stored records keep the id as a plain string.
ModelId = Literal["claude-sonnet-5-5", "claude-opus-5-5", "claude-sonnet-5-6"]
# The default of each provider (`Settings.llm_provider`).
DEFAULT_MODELS: dict[str, ModelId] = {"ica": "claude-sonnet-5-5", "claude": "claude-sonnet-5-6"}
# What a job, a call or the evaluation page uses when no model is named.
DEFAULT_MODEL: ModelId = DEFAULT_MODELS[PipelineSettings().llm_provider]


@dataclass(frozen=True)
class ChatRequest:
    """One system message and one user message, answered with one reply.

    `json_reply` asks for a bare JSON object (no fence, no prose around it); `schema` asks
    for a reply of that model's shape, as far as the provider supports it. Either way the
    prompt must still describe the object, and the caller still validates it."""

    model: str
    system: str
    user: str
    max_tokens: int | None = None
    json_reply: bool = True
    schema: type[BaseModel] | None = None


@dataclass(frozen=True)
class ChatReply:
    """The reply's text, normalized across providers."""

    text: str
    model_id: str
    # The provider's own stop reason, kept for the record.
    finish_reason: str | None
    # True when the model did not finish its reply (token limit, filter, ...).
    stopped_early: bool
    total_tokens: int = 0
    # Of the total: what was sent, how much of that came from the provider's cache, and what
    # came back (None: the provider does not say).
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None


class CallMeta(BaseModel):
    """Metadata of the model call(s) behind a stored result. Stored under the record's
    `ica`, `semantic_ica`, `icons_ica`, `flow_ica` or `frame_ica`
    field (names kept from before the provider was abstracted)."""

    model_id: str
    finish_reason: str | None
    total_tokens: int
    # Replies asked for (the first one plus repairs, `ask.ask_validated`).
    attempts: int = 1
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    # What its gate found wrong with each reply before the accepted one.
    rejected: list[list[str]] = []

    def with_tokens_of(self, calls: "list[CallMeta]") -> "CallMeta":
        """This call's record with the tokens of all `calls` (itself among them)."""
        names = ("total_tokens", "input_tokens", "cached_tokens", "output_tokens")
        given = {n: [v for c in calls if (v := getattr(c, n)) is not None] for n in names}
        return self.model_copy(update={n: sum(v) if v else None for n, v in given.items()})
