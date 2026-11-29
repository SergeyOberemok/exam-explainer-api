"""Failures of a model call, whatever the provider.

They are `ApiError`s, so a route renders them as `{"detail", "code"}` with their status,
and a job retries them by status code (`pipeline.batch.RETRIES_BY_STATUS`: 429, 502 and
504 are retried; anything else is not)."""

from claude_exam.api.errors import ApiError


class LlmError(ApiError):
    status_code = 502
    code = "llm_error"
    detail = "the model call failed"


class LlmTimeout(LlmError):
    status_code = 504
    code = "llm_timeout"
    detail = "the model call timed out"


class LlmUnavailable(LlmError):
    """The provider could not be reached or answered with an error."""

    status_code = 502
    code = "llm_unavailable"
    detail = "the model provider failed"


class LlmRateLimited(LlmError):
    status_code = 429
    code = "llm_rate_limited"
    detail = "the model provider is rate limiting"


class LlmBadReply(LlmError):
    """The model stopped before finishing, or its reply holds no JSON object."""

    status_code = 502
    code = "llm_bad_reply"
    detail = "the model reply could not be used"


class ReplyRejected(LlmError):
    """The reply still failed its step's gate after the last repair."""

    status_code = 502
    code = "llm_reply_rejected"
    detail = "the model reply was rejected"


class LlmNotFound(LlmError):
    """A provider resource (an assistant, an agent) that does not exist."""

    status_code = 404
    code = "llm_not_found"
    detail = "not found at the model provider"


class ProviderNotIca(ApiError):
    """An ICA-only route (`/ica`: assistants and agents) while another provider is set."""

    status_code = 503
    code = "provider_not_ica"
    detail = "the model provider is not ICA"


class NoAssistant(ApiError):
    status_code = 400
    code = "no_assistant"
    detail = "no assistant given and ICA_ASSISTANT is not set"
