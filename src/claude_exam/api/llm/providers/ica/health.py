"""Whether ICA answers with the configured key, for `GET /ica/health`.

One authenticated call that asks no model (`GET /assistants`), so it costs nothing and
can be run before a backfill. The failure is sorted into what to do about it:

- `key_rejected`: ICA refused the key (401/403, or a 400 about authentication, which is
  how ICA reports an expired key). Renew `ICA_API_KEY` and restart the API.
- `rate_limited`: the key works but ICA is limiting; wait or lower `PIPELINE_CONCURRENCY`.
- `timeout` / `unreachable`: ICA did not answer, or could not be reached.
- `error`: ICA answered with another error.
"""

import time

from claude_exam.api.llm.errors import LlmError, LlmRateLimited, LlmTimeout
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.providers.ica.schemas import IcaHealth

KEY_STATUSES = frozenset({401, 403})


def classify(error: LlmError) -> str:
    if isinstance(error, LlmRateLimited):
        return "rate_limited"
    if isinstance(error, LlmTimeout):
        return "timeout"
    status = error.upstream_status
    if status is None:
        return "unreachable"
    if status in KEY_STATUSES or (status == 400 and "authentication" in error.detail.lower()):
        return "key_rejected"
    return "error"


async def check(ica: IcaClient) -> IcaHealth:
    started = time.monotonic()
    try:
        assistants = await ica.list_assistants()
    except LlmError as error:
        return IcaHealth(
            ok=False,
            status=classify(error),
            upstream_status=error.upstream_status,
            detail=error.detail,
            seconds=round(time.monotonic() - started, 2),
        )
    return IcaHealth(
        ok=True,
        status="ok",
        detail=f"{len(assistants)} assistant(s) visible",
        seconds=round(time.monotonic() - started, 2),
    )
