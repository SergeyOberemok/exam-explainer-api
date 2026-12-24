"""Does the Claude provider answer right now? One tiny call per model.

It goes through the provider the pipeline uses (`llm/providers/claude`: Claude Code on this
machine with its own login), whatever `LLM_PROVIDER` says, so it also checks that the session
is isolated and that the subscription pays. Prints `ok` or what is wrong (no login, usage limit
and when it resets, ...).

Exit code 1 when a model did not answer, so it can guard a backfill:
  uv run python scripts/claude_health.py && uv run python scripts/run_pipeline.py ...

Usage: uv run python scripts/claude_health.py [MODEL ...] [-v]
  (default: the provider's default model; -v prints the log, with what the session reports)
Counts against the usage limits of the subscription. Writes nothing.
"""

from claude_exam.api.core.config import Settings
from claude_exam.api.core.logging_config import configure_logging
from claude_exam.api.llm.ask import ask_json
from claude_exam.api.llm.errors import LlmError
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODELS
from claude_exam.cli.session import run


async def main(argv: list[str]) -> int:
    if "-v" in argv:
        configure_logging("DEBUG", "text")
    models = [a for a in argv if a != "-v"] or [DEFAULT_MODELS["claude"]]
    llm = build_llm(Settings(llm_provider="claude"))
    failed = 0
    try:
        for model in models:
            try:
                _, meta = await ask_json(
                    llm,
                    model,
                    'Reply with the JSON object {"ok": true} and nothing else.',
                    system="You answer with one JSON object.",
                    what="the health check",
                    max_tokens=200,
                )
                print(f"{model}: ok ({meta.total_tokens} tokens)")
            except LlmError as exc:
                failed += 1
                print(f"{model}: {exc.code} - {str(exc.detail)[:300]}")
    finally:
        await llm.aclose()
    return 1 if failed else 0


if __name__ == "__main__":
    run(main)
