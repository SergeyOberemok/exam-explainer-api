import json
import re

from claude_exam.api.llm.errors import LlmBadReply


def extract_json(raw: str) -> dict:
    """
    Parse a model reply as a JSON object.
    Strips an accidental markdown fence, then falls back to the span from the
    first "{" to the last "}" if prose surrounds the object.
    Raises `LlmBadReply` (502) if no JSON object can be parsed.
    """
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        start, end = text.find("{"), text.rfind("}")
        try:
            if start == -1 or end <= start:
                raise exc
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            raise LlmBadReply(
                f"model returned non-JSON output: {exc}. Raw: {raw[:300]}"
            ) from exc
    if not isinstance(parsed, dict):
        raise LlmBadReply(f"model returned {type(parsed).__name__}, expected a JSON object")
    return parsed
