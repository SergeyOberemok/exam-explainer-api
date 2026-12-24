"""Guard for refactorings: does every question still get the same input keys?

A stored step result is current while its input key equals the key of the messages the
step would send today (`pipeline/keys.py`), and the game document's key is a hash of the
composed document. So when a change was not meant to touch a prompt, a gate's inputs or
what compose writes, no key may move. This computes the key each step would have now, for
every question, and saves it or compares it with a saved snapshot. It only reads the
database and asks no model.

Usage: uv run python scripts/check_step_keys.py [DATABASE_URL] (--save FILE | --compare FILE)
Exits 1 when a key differs from the snapshot, or a stored result is not current that was.
The snapshot belongs to the bank as it was: take a new one after the records change.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pymongo import AsyncMongoClient

from claude_exam.api.core.config import database_url
from claude_exam.api.pipeline import keys
from claude_exam.api.pipeline.stages import stages_of
from claude_exam.api.pipeline.stores import Stores

# Steps outside the "full" job whose results the game document holds.
EXTRA = ("case", "explainer")
# Questions read at the same time.
CONCURRENCY = 16


async def snapshot(stores: Stores) -> dict[str, dict[str, list]]:
    """question id -> step -> [the key it would have now, its state]."""
    steps = (*stages_of("full"), *EXTRA)
    slots = asyncio.Semaphore(CONCURRENCY)

    async def one(doc: dict) -> tuple[str, dict[str, list]]:
        question_id = str(doc["_id"])
        async with slots:
            records = await stores.records.load(question_id)
        return question_id, {
            s: [keys.expected_key(s, doc, records), keys.state(s, doc, records)] for s in steps
        }

    docs = [doc async for doc in stores.examination.find({})]
    return dict(await asyncio.gather(*(one(doc) for doc in docs)))


def differences(before: dict, now: dict) -> list[str]:
    """What moved, one line per question and step. A step only one side has (it was added
    or removed) is not a difference of its keys."""
    lines = [
        f"{q}: not in the {side}"
        for q, side in [
            *((q, "bank any more") for q in before.keys() - now.keys()),
            *((q, "snapshot") for q in now.keys() - before.keys()),
        ]
    ]
    for question_id in sorted(before.keys() & now.keys()):
        then, today = before[question_id], now[question_id]
        lines += [
            f"{question_id} {step}: {then[step]} -> {today[step]}"
            for step in then
            if step in today and list(then[step]) != list(today[step])
        ]
    return lines


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", type=Path)
    action.add_argument("--compare", type=Path)
    args = parser.parse_args(argv)
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        now = await snapshot(Stores.from_db(client.get_default_database()))
    finally:
        await client.close()
    keyed = sum(key is not None for steps in now.values() for key, _ in steps.values())
    print(f"{len(now)} questions, {keyed} keys, steps: {', '.join(next(iter(now.values()), {}))}")
    if args.save:
        args.save.write_text(json.dumps(now, sort_keys=True), encoding="utf-8")
        print(f"saved to {args.save}")
        return 0
    moved = differences(json.loads(args.compare.read_text(encoding="utf-8")), now)
    print("\n".join(moved[:20]) if moved else "every key is unchanged")
    if len(moved) > 20:
        print(f"... {len(moved)} differences in all")
    return 1 if moved else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
