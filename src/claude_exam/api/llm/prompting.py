"""Prompt text generated from a Pydantic model."""

from pydantic import BaseModel


def schema_skeleton(model: type[BaseModel]) -> str:
    """The shape of `model` as a JSON skeleton for a prompt: every field with a
    placeholder ("<string>", "a|b|c" for a choice, [item] for a list), nested objects
    written out. A provider may honour a requested schema only as best effort (ICA does,
    `scripts/probe_ica_schema.py`), so the prompt has to describe the object too;
    generated from the model, it cannot drift from what the code validates."""
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})

    def render(node: dict, indent: int) -> str:
        if "$ref" in node:
            return render(defs[node["$ref"].split("/")[-1]], indent)
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            text = render(options[0], indent) if options else "null"
            return f"{text} or null" if len(options) < len(node["anyOf"]) else text
        if "enum" in node:
            return '"' + "|".join(str(v) for v in node["enum"]) + '"'
        kind = node.get("type")
        pad = "  " * (indent + 1)
        if kind == "object" and "properties" in node:
            fields = ",\n".join(
                f'{pad}"{name}": {render(value, indent + 1)}'
                for name, value in node["properties"].items()
            )
            return "{\n" + fields + "\n" + "  " * indent + "}"
        if kind == "array":
            return "[" + render(node.get("items", {}), indent) + ", ...]"
        return {"string": '"<string>"', "integer": "<integer>", "boolean": "true|false"}.get(
            kind, f"<{kind}>"
        )

    return render(schema, 0)
