"""Let the key-free frame re-place the stages a model wrote while it saw the answer key.

Usage:
  uv run python scripts/restage.py [DATABASE_URL] [--kind developer] [--chapter KEY]
      [--only ID[,ID]] [--limit N] [--concurrency 3] [--model M] [--write] [--out FILE]

Every question of `--kind` (developer by default) whose `question_story` record was written
by a model (`origin` "ica": the switched-off story step, which saw the key; or "frame") is
framed again by `frame.frame_item` from the key-free view, with the same inputs the
pipeline's frame step reads (`steps.frame_inputs`). Hand-placed seed records are never
touched.

Without `--write` it is a dry run: it prints, per chapter, the stage counts now and as the
frame would place them, and every question whose stage would move; nothing is stored.
With `--write`, the questions the dry pass would move go through the frame step with
`restage` (`batch.run_step`: the stage, the beat and the frame's call are stored, the
record's order is kept and its origin becomes "frame"), then compose, so the game serves
the new stage. The stored stage is what that second call gives (it can disagree with the
probe, and then the question stays or lands elsewhere); the others keep their record and
beat. The model decides every stage; nothing here picks one.

Run `GET /ica/health` (or `scripts/ica_health.py`) first. The API's job lock does not cover
this process: do not run it while a job runs, and the conditional writes answer 409 if a
job touches the same question meanwhile (run it again).
"""

import argparse
import asyncio
import json
import sys
from collections import Counter

from pymongo import AsyncMongoClient

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import STAGES
from claude_exam.api.content.records import usable_story
from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.core.logging_config import configure_logging
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.pipeline.batch import run_step
from claude_exam.api.pipeline.steps import frame
from claude_exam.api.pipeline.steps.frame import frame_inputs
from claude_exam.api.pipeline.stores import Stores

MODEL_ORIGINS = ("ica", frame.ORIGIN)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--kind", default="developer")
    p.add_argument("--chapter", default="")
    p.add_argument("--only", default="")
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--write", action="store_true")
    p.add_argument("--out")
    return p.parse_args(argv)


async def candidates(stores: Stores, args: argparse.Namespace) -> list[tuple[dict, dict]]:
    """(question, usable story record) of the model-placed questions the arguments name."""
    only = [i for i in args.only.split(",") if i]
    query = {"_id": {"$in": [object_id_or_none(i) for i in only]}} if only else {}
    found = []
    async for doc in stores.examination.find(query):
        if kind_of(doc) != args.kind:
            continue
        record = usable_story(doc, await stores.story.get(str(doc["_id"])))
        if record is None or record.get("origin") not in MODEL_ORIGINS:
            continue
        if args.chapter and record.get("scenario") != args.chapter:
            continue
        found.append((doc, record))
        if args.limit and len(found) >= args.limit:
            break
    return found


async def probe(stores, llm, args, doc, record, gate) -> dict:
    """The stage the key-free frame gives the question now (nothing stored)."""
    row = {
        "id": str(doc["_id"]),
        "chapter": record.get("scenario") or "",
        "before": record.get("stage") or "",
    }
    async with gate:
        try:
            inputs = await frame_inputs(stores, doc)
            inputs.pop("difficulty")
            framed, _ = await frame.frame_item(llm, doc, args.model, **inputs)
            row["after"] = framed["stage"]
        except Exception as e:  # one question's failure never stops the others
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return row


async def store(stores, llm, args, doc, row, gate) -> None:
    """Frame the question again with `restage` and compose it; the stage stored is what
    that call gives (it may differ from the probe's), so the model decides it."""
    async with gate:
        try:
            stored = await run_step("frame", llm, stores, doc, args.model, restage=True)
            await run_step("compose", llm, stores, doc, args.model)
            row["probe"], row["after"] = row["after"], stored.stage
        except Exception as e:
            # Nothing stored: the probe's stage is not the question's.
            row["probe"] = row.pop("after")
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"


def report(rows: list[dict], write: bool) -> None:
    order = [s.key for s in STAGES]
    done = [r for r in rows if "after" in r]
    for chapter in sorted({r["chapter"] for r in done}):
        mine = [r for r in done if r["chapter"] == chapter]
        before, after = Counter(r["before"] for r in mine), Counter(r["after"] for r in mine)
        line = "  ".join(f"{s} {before[s]}→{after[s]}" for s in order)
        print(f"{chapter:16} {len(mine):4}  {line}")
    moved = [r for r in done if r["before"] != r["after"]]
    print(
        f"\n{len(done)} framed, {len(moved)} {'moved' if write else 'would move'}, "
        f"{sum('error' in r for r in rows)} failed"
    )
    for r in moved:
        print(f"  {r['id']}  {r['chapter']:16} {r['before']} → {r['after']}")
    for r in rows:
        if "error" in r:
            print(f"  FAILED {r['id']}  {r['error']}")
    if not write:
        print("\nDRY RUN: nothing stored (--write stores the stages and composes)")


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    mongo = AsyncMongoClient(database_url(args.database_url))
    llm = build_llm(settings)
    try:
        stores = Stores.from_db(mongo.get_default_database())
        found = await candidates(stores, args)
        print(f"{len(found)} model-placed {args.kind} questions")
        gate = asyncio.Semaphore(max(1, args.concurrency))
        rows = await asyncio.gather(*(probe(stores, llm, args, d, r, gate) for d, r in found))
        if args.write:
            # Only the questions the probe would move are framed again and stored, so the
            # beats of the others are not rewritten for nothing.
            docs = {str(d["_id"]): d for d, _ in found}
            moving = [r for r in rows if "after" in r and r["after"] != r["before"]]
            print(f"storing {len(moving)} questions the frame would move")
            await asyncio.gather(*(store(stores, llm, args, docs[r["id"]], r, gate) for r in moving))
        report(rows, args.write)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(rows, fh, indent=1)
        return 1 if any("error" in r for r in rows) else 0
    finally:
        await llm.aclose()
        await mongo.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
