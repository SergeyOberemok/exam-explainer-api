"""Failures of a model call, whatever the provider.

They are `ApiError`s, so a route renders them as `{"detail", "code"}` with their status,
and a job retries them by status code (`pipeline.batch.RETRIES_BY_STATUS`: 429, 502 and
504 are retried; anything else is not) unless the error sets `retryable = False`, which
keeps its status but is not tried again (a request the provider refused, a reply that
was cut off at the token limit)."""

from claude_exam.api.core.errors import ApiError


class LlmError(ApiError):
    status_code = 502
    code = "llm_error"
    detail = "the model call failed"
    # The provider's own HTTP status when it answered with an error (None when it was not
    # reached or the failure is about the reply). Not rendered; `/ica/health` reads it.
    upstream_status: int | None = None


class LlmTimeout(LlmError):
    status_code = 504
    code = "llm_timeout"
    detail = "the model call timed out"


class LlmUnavailable(LlmError):
    """The provider could not be reached or answered with an error."""

    status_code = 502
    code = "llm_unavailable"
    detail = "the model provider failed"


class LlmRejected(LlmUnavailable):
    """The provider refused the request itself (bad request, bad key, unknown route):
    the same call fails the same way, so a job does not retry it. Same status and code as
    `LlmUnavailable`, so clients see no change."""

    retryable = False


class LlmNotConfigured(LlmUnavailable):
    """The provider's address or key is not set: nothing can be asked until it is."""

    status_code = 503
    code = "llm_not_configured"
    detail = "the model provider is not configured (set ICA_URL and ICA_API_KEY)"
    retryable = False


class LlmRateLimited(LlmError):
    status_code = 429
    code = "llm_rate_limited"
    detail = "the model provider is rate limiting"


class LlmUsageLimit(LlmRateLimited):
    """The account's usage limit is reached: nothing is answered before it resets (hours),
    so a job does not retry. Same status and code as `LlmRateLimited`."""

    detail = "the usage limit of the model provider is reached"
    retryable = False


class LlmBadReply(LlmError):
    """The model stopped before finishing, or its reply holds no JSON object. A reply
    with no usable JSON may come out right the next time, so a job retries it."""

    status_code = 502
    code = "llm_bad_reply"
    detail = "the model reply could not be used"


class LlmNotJson(LlmBadReply):
    """A finished reply that cannot be parsed as a JSON object: `ask_validated` sends it
    back with the parser's complaint."""


class LlmCutOff(LlmBadReply):
    """The reply was cut off at the token limit (`finish_reason` "length" or "max_tokens"): asking again
    with the same limit repeats it, so a job does not retry. Same status and code as
    `LlmBadReply`."""

    retryable = False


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
