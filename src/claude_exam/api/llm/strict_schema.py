"""A Pydantic model as the JSON schema structured outputs take, whatever the provider."""

from typing import Any

from pydantic import BaseModel

# JSON-Schema keywords the structured-outputs grammar does not take; the code gates
# check those limits instead.
_UNSUPPORTED = frozenset(
    {
        "default",
        "title",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "maxItems",
        "uniqueItems",
        "examples",
    }
)


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema of `model` in the strict form structured outputs need: every
    object closed (`additionalProperties: false`) with all its properties required
    (an optional field stays nullable, so the model writes null), and no keyword the
    grammar does not support."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items() if k not in _UNSUPPORTED}
        if out.get("minItems", 0) > 1:
            out["minItems"] = 1
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out

    return walk(model.model_json_schema())
