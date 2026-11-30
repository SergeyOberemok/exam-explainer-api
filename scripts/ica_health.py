"""Is ICA usable right now? One tiny call per model, and one for the key.

ICA has no health endpoint (none in the client; the OpenAPI spec is not in this repo), so
this asks what a pipeline run needs: the key is accepted (`GET /assistants`) and every
`ModelId` answers a one-word `json_object` request. Each line says what is wrong:

  ok              answered
  key rejected    401/403 (bad or unknown ICA key)
  model denied    400 PermissionDenied / not authorized (the gateway may not call the model)
  rate limited    429 or a RateLimitError body (try again later)
  gateway error   5xx, a timeout or an unreachable gateway
  rejected        any other refusal of the request

Exit code 1 when anything is not ok, so it can guard a long backfill:
  uv run python scripts/ica_health.py && uv run python scripts/run_pipeline.py ...

Usage: uv run python scripts/ica_health.py [MODEL ...]   (default: every ModelId)
Costs one list call and one small model call per model. Writes nothing.
"""

import asyncio
import sys
from typing import get_args

from claude_exam.api.config import get_settings
from claude_exam.api.llm.errors import LlmError, LlmRateLimited, LlmTimeout
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.types import ModelId


def verdict(exc: LlmError) -> str:
    text = str(exc.detail)
    lowered = text.lower()
    if isinstance(exc, LlmRateLimited):
        return "rate limited"
    if isinstance(exc, LlmTimeout):
        return "gateway error"
    if " 401:" in text or " 403:" in text or "unknown icakey" in lowered:
        return "key rejected"
    if "permissiondenied" in lowered or "not authorized" in lowered:
        return "model denied"
    if " 5" in text[:20] and "returned 5" in text:
        return "gateway error"
    if "returned" not in text:
        return "gateway error"  # could not connect
    return "rejected"


async def check(label: str, call) -> bool:
    try:
        await call()
    except LlmError as exc:
        print(f"{label}: {verdict(exc)} - {str(exc.detail)[:160]}")
        return False
    print(f"{label}: ok")
    return True


async def main() -> int:
    settings = get_settings()
    models = sys.argv[1:] or list(get_args(ModelId))
    ica = IcaClient(settings.ica_url, settings.ica_api_key)
    try:
        results = [await check("key (GET /assistants)", ica.list_assistants)]
        for model in models:
            results.append(
                await check(
                    model,
                    lambda m=model: ica.chat_model(
                        m, "Reply with the JSON object {}.", max_tokens=20, json_object=True
                    ),
                )
            )
    finally:
        await ica.aclose()
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
