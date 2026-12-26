"""One model call that must answer with a JSON object.

Every pipeline step (objectives, decomposition, flow, frame, ...)
sends a system message and one user message and reads one JSON object back. This is that
call: it rejects a reply the model did not finish and parses the rest, so a step only has
to validate what the object says. It talks to an `InterrogationService` only, so it does
not know which provider answers.

Two levels:
- `ask_json`: one call. With `schema` (a Pydantic model) the provider is asked for a
  reply of that shape, as far as it supports one (ICA: `providers/ica/service.py`), so a
  prompt still describes the object (`prompting.schema_skeleton`) and the caller still
  validates it.
- `ask_validated`: the call plus the repair loop. A reply that `validate` finds fault
  with is sent back with those faults (`repair_note`), up to `max_attempts` replies;
  after that it raises `ReplyRejected` (502), which a job retries.
"""

import json
import logging
from collections.abc import Callable

from pydantic import BaseModel

from claude_exam.api.core.errors import ApiError
from claude_exam.api.core.logging_config import clip
from claude_exam.api.llm.errors import LlmBadReply, LlmCutOff, LlmNotJson, ReplyRejected
from claude_exam.api.llm.json_reply import extract_json
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ChatRequest

logger = logging.getLogger(__name__)

# The token limit of a call that names none. Without one the gateway applies its own,
# small default, which cut off large decompositions (finish_reason "length", and once
# "tool_calls"). It is a ceiling, not a cost, and not part of an input key.
DEFAULT_MAX_TOKENS = 16000
# How much of a gate's fault is kept with the call's record.
MAX_FAULT_CHARS = 300


async def ask_json(
    llm: InterrogationService,
    model_id: str,
    user: str,
    *,
    system: str,
    what: str,
    max_tokens: int | None = None,
    schema: type[BaseModel] | None = None,
) -> tuple[dict, CallMeta]:
    """
    Send `system` and `user` to the model and return the JSON object of its reply with
    the call's metadata. `what` names the result in the error ("the story"). `schema` asks
    for a reply of that model's shape (see the module doc); the object is returned as
    parsed JSON either way, so validating it stays with the caller.
    Raises `LlmBadReply` (502, which a job retries) when the model stopped early or the
    reply holds no JSON object.
    """
    logger.debug("%s: system=%d chars, user=%d chars\n%s", what, len(system), len(user), user)
    reply = await llm.complete(
        ChatRequest(
            model=model_id,
            system=system,
            user=user,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            schema=schema,
        )
    )
    if reply.stopped_early:
        # Only a token-limit stop repeats; any other early stop is worth another try.
        cut = (LlmCutOff if reply.finish_reason in ("length", "max_tokens") else LlmBadReply)(
            f"model stopped with finish_reason={reply.finish_reason!r} — cannot parse {what}"
        )
        cut.reply = reply.text
        logger.warning(
            "%s: reply stopped early (finish_reason=%r, max_tokens=%d, reply_chars=%d, tokens=%s)%s",
            what,
            reply.finish_reason,
            max_tokens or DEFAULT_MAX_TOKENS,
            len(reply.text),
            reply.total_tokens,
            " - token limit, not retried" if isinstance(cut, LlmCutOff) else "",
        )
        logger.debug("%s: cut-off reply: %s", what, clip(reply.text, 2000))
        raise cut
    try:
        parsed = extract_json(reply.text)
    except LlmBadReply as exc:
        exc.reply = reply.text
        logger.warning(
            "%s: reply holds no JSON object (reply_chars=%d, finish_reason=%r): %s",
            what,
            len(reply.text),
            reply.finish_reason,
            clip(reply.text, 200),
        )
        raise
    return parsed, CallMeta(
        model_id=reply.model_id,
        finish_reason=reply.finish_reason,
        total_tokens=reply.total_tokens,
        input_tokens=reply.input_tokens,
        cached_tokens=reply.cached_tokens,
        output_tokens=reply.output_tokens,
    )


def parse_keeping_reply[T](parsed: dict, parse: Callable[[], T], what: str) -> T:
    """Run `parse()` (a step's parser of an `ask_json` reply). A parser that rejects the
    reply raises without the reply; it is attached here so a failed job's error shows
    what the model sent (`ApiError.reply`), and the rejection is logged."""
    try:
        return parse()
    except ApiError as exc:
        if exc.reply is None:
            exc.reply = json.dumps(parsed, ensure_ascii=False, indent=1)
        logger.warning("%s: reply rejected by its parser: %s", what, clip(str(exc.detail), 500))
        raise


def repair_note(previous: dict, errors: list[str]) -> str:
    """What the model gets after a rejected reply: that reply and what is wrong with
    it. Without its own text it writes a new one and loses something else."""
    listed = "\n".join(f"- {e}" for e in errors)
    return (
        "\n\nYOUR PREVIOUS REPLY:\n"
        f"{json.dumps(previous, ensure_ascii=False, indent=1)}\n\n"
        "IT WAS REJECTED FOR THESE REASONS ONLY:\n"
        f"{listed}\n"
        "Reply with the same JSON object, changing only the places named above and "
        "leaving every other sentence exactly as it is. Copy an exact term letter "
        "for letter into the place it belongs."
    )


def json_note(reply: str, error: str) -> str:
    """What the model gets after a reply that is no JSON: without it, it often makes the
    same slip again (a quoted name inside a text, its quotes not escaped)."""
    return (
        f"\n\nYOUR PREVIOUS REPLY:\n{reply}\n\n"
        f"IT IS NOT VALID JSON ({error}). Reply with the same JSON object, valid this time. "
        "Inside a text, use single quotes around names, never double quotes."
    )


async def ask_validated(
    llm: InterrogationService,
    model_id: str,
    user: str,
    *,
    system: str,
    what: str,
    validate: Callable[[dict], list[str]],
    max_attempts: int = 3,
    max_tokens: int | None = None,
    schema: type[BaseModel] | None = None,
    label: object = None,
    transform: Callable[[dict], dict] | None = None,
) -> tuple[dict, CallMeta]:
    """
    `ask_json`, then `transform(parsed)` (a repair made in code, such as cutting what
    may not be there), then `validate` on the result: an empty list accepts the reply; a
    non-empty one (sentences the model can act on) sends it back with them, up to
    `max_attempts` replies in all, after which this raises `ReplyRejected` (502) with the
    last faults. A reply that is no JSON object is sent back too (`json_note`), and raises
    `LlmNotJson` when it is the last one. `validate` may itself raise (a reply of the wrong shape is not worth
    repairing). The returned metadata counts the tokens of all attempts. `label` names
    the question in the log. The transformed reply is what is returned and what a repair
    note shows, so the model is never asked to fix what the code already removed.
    """
    errors: list[str] = []
    parsed: dict = {}
    calls: list[CallMeta] = []
    rejected: list[list[str]] = []
    note = ""
    for attempt in range(1, max_attempts + 1):
        try:
            parsed, meta = await ask_json(
                llm,
                model_id,
                user + note,
                system=system,
                what=what,
                max_tokens=max_tokens,
                schema=schema,
            )
        except LlmNotJson as exc:
            if attempt == max_attempts:
                raise
            rejected.append(["no JSON object"])
            note = json_note(exc.reply or "", str(exc.__cause__ or "no object found"))
            continue
        calls.append(meta)
        if transform is not None:
            parsed = transform(parsed)
        errors = validate(parsed)
        if not errors:
            meta = meta.with_tokens_of(calls)
            return parsed, meta.model_copy(update={"attempts": attempt, "rejected": rejected})
        rejected.append([clip(e, MAX_FAULT_CHARS) for e in errors])
        note = repair_note(parsed, errors)
        logger.info(
            "%s of %s rejected by its gate on reply %d of %d: %s",
            what,
            label,
            attempt,
            max_attempts,
            "; ".join(errors),
        )
    logger.warning(
        "%s of %s still rejected after %d replies: %s", what, label, max_attempts, "; ".join(errors)
    )
    rejected = ReplyRejected(f"Exam Explainer output rejected: {'; '.join(errors)}")
    rejected.reply = json.dumps(parsed, ensure_ascii=False, indent=1)
    raise rejected
