"""Does ICA follow the objectives reply schema (`objectives.reply_schema`) on real questions?

For each model and each of N stored questions (spread over the sections), asks the
objectives step twice with the step's real prompt: once with the `json_schema` response
format and once with `json_object` (what runs today). Prints per call whether the request
was accepted, whether the reply is bare JSON, whether its shape follows the schema and
whether `parse_objectives` accepts it. A last call sends a deliberately broken schema to
show what a refusal looks like (`IcaInterrogationService._format_refused` must match it
for the fallback to work). Writes nothing to the database. Costs 2 calls per question
and model.

Usage: uv run python scripts/probe_objectives_schema.py [DATABASE_URL] [--n 6] [--models a,b]
"""

import argparse
import asyncio
import json

from pymongo import MongoClient

from claude_exam.api.config import database_url, get_settings
from claude_exam.api.game.domain import answers_of, correct_indices
from claude_exam.api.llm.errors import LlmError
from claude_exam.api.llm.json_reply import extract_json
from claude_exam.api.llm.providers.ica.client import IcaClient
from claude_exam.api.llm.providers.ica.service import _format_refused, response_format
from claude_exam.api.pipeline.objectives import messages, parse_objectives, reply_schema


def content_of(data: dict) -> str:
    return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def follows(schema_cls, content: str) -> str:
    try:
        schema_cls.model_validate_json(content)
        return "schema ok"
    except Exception as exc:
        return f"schema BROKEN ({str(exc).splitlines()[0][:80]})"


async def one(ica, model, doc, structured: bool) -> str:
    system, user = messages(doc)
    schema = reply_schema(doc)
    kwargs = {"response_format": response_format(schema)} if structured else {"json_object": True}
    try:
        data = await ica.chat_model(model, user, system=system, max_tokens=2000, **kwargs)
    except LlmError as exc:
        return f"REJECTED {exc.status_code} refusal-matched={_format_refused(exc)}: {str(exc.detail)[:300]}"
    content = content_of(data)
    try:
        bare = json.loads(content)
    except json.JSONDecodeError:
        bare = None
    shape = follows(schema, content) if bare is not None else "not bare JSON"
    try:
        parsed = extract_json(content)
        parse_objectives(parsed, doc.get("section") or "", len(answers_of(doc)), correct_indices(doc))
        gate = "gate ok"
    except Exception as exc:
        gate = f"gate FAIL ({str(getattr(exc, 'detail', exc))[:100]})"
    return f"{shape}; {gate}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--models", default="claude-sonnet-5-5,claude-opus-5-5")
    args = parser.parse_args()
    db = MongoClient(database_url(args.database_url)).get_default_database()
    docs, seen = [], {}
    for d in db.examination.find({}):
        seen.setdefault(d.get("section"), []).append(d)
    while len(docs) < args.n and any(seen.values()):
        for rows in seen.values():
            if rows and len(docs) < args.n:
                docs.append(rows.pop(0))
    settings = get_settings()
    ica = IcaClient(settings.ica_url, settings.ica_api_key)
    try:
        for model in args.models.split(","):
            for doc in docs:
                for structured in (True, False):
                    tag = "json_schema" if structured else "json_object"
                    print(f"{model} {doc['_id']} {tag}: {await one(ica, model, doc, structured)}", flush=True)
        bad = {
            "type": "json_schema",
            "json_schema": {"name": "bad name!", "strict": True, "schema": {"type": "nonsense"}},
        }
        try:
            await ica.chat_model(args.models.split(",")[0], "hi", response_format=bad)
            print("broken schema: ACCEPTED")
        except LlmError as exc:
            print(
                f"broken schema: {exc.status_code} refusal-matched={_format_refused(exc)} {str(exc.detail)[:400]}"
            )
    finally:
        await ica.aclose()


if __name__ == "__main__":
    asyncio.run(main())
