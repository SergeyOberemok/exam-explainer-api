import json
import re

from claude_exam.api.llm.errors import LlmNotJson


def extract_json(raw: str) -> dict:
    """
    Parse a model reply as a JSON object.
    Strips an accidental markdown fence, then falls back to the first JSON object in
    the text (a model sometimes follows its object with a second one or with prose),
    and last to the span from the first "{" to the last "}".
    Raises `LlmNotJson` (a `LlmBadReply`, 502) if no JSON object can be parsed.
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
            try:
                parsed, _ = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError:
                parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            raise LlmNotJson(
                f"model returned non-JSON output: {exc}. Raw: {raw[:300]}"
            ) from exc
    if not isinstance(parsed, dict):
        raise LlmNotJson(f"model returned {type(parsed).__name__}, expected a JSON object")
    return parsed
