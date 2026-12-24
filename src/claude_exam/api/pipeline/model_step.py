"""What every step that asks a model does the same way."""

from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId

# Replies a step asks for before it gives up (the first and its repairs).
MAX_ATTEMPTS = 3


def parsed_model[M: BaseModel](model: type[M], parsed: dict) -> tuple[M | None, list[str]]:
    """The reply as `model`, or None and what is wrong with its shape."""
    try:
        return model.model_validate(parsed), []
    except ValidationError as exc:
        return None, [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8]]


async def ask_step[M: BaseModel](
    llm: InterrogationService,
    doc: dict,
    messages: tuple[str, str],
    reply: type[M],
    model_id: ModelId,
    max_tokens: int | None,
    *,
    what: str,
    errors: Callable[[dict], list[str]],
    transform: Callable[[dict], dict] | None = None,
) -> tuple[M, CallMeta]:
    """Sends a step's (system, user) `messages` about the question `doc` and returns the
    reply that passes its gate (`errors`, sentences the model can act on), after the
    repairs made in code (`transform`)."""
    system, user = messages
    parsed, meta = await ask_validated(
        llm,
        model_id,
        user,
        system=system,
        what=what,
        validate=errors,
        max_attempts=MAX_ATTEMPTS,
        max_tokens=max_tokens,
        schema=reply,
        label=doc.get("_id"),
        transform=transform,
    )
    return reply.model_validate(parsed), meta
