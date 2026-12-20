"""Remove what the steps switched off on 2026-12-20 stored (the user's choice: barely read,
and not needed by the knowledge graph).

- `question_story`: the story step's `win` / `fail` lines and its call (`ica`,
  `input_key`), and the old beat step's call (`beat_ica`, `beat_input_key`). The record
  itself stays: its `scenario`, `stage` and `order` place the question for the knowledge
  graph, the round filters and the story order, and its `beat` (rewritten by the frame
  step, `frame.py`) is shown before the question.
- `question_decomposition`: the resolution, the play-out and the keywords, each with its
  call and input key.

Kept: the objectives records (the graph's TEACHES and CONFUSED_WITH edges, the vault's
misconceptions), the decomposition and everything else on its record, the flow, the
answer steps, the background and the analogy. Run it after the code that no longer reads
these fields is live and the game documents were composed again (`compose` backfill).

Without `--yes` it only counts. With `--yes` it first writes every value it removes, by
question, to `--backup FILE` (JSON; required), then unsets them. It refuses while a job
is running, and while a removed step is still switched on (`PIPELINE_DISABLED_STEPS`).

Usage: uv run python scripts/prune_step_data.py [DATABASE_URL] [--yes --backup FILE]
"""

import argparse
import json
import sys
from pathlib import Path

from bson import json_util
from pymongo import MongoClient

from claude_exam.api import collections
from claude_exam.api.config import database_url
from claude_exam.api.pipeline import hold

# The step whose results each field holds, by collection.
FIELDS: dict[str, dict[str, str]] = {
    collections.STORY: {
        "win": "story",
        "fail": "story",
        "ica": "story",
        "input_key": "story",
        "beat_ica": "beat",
        "beat_input_key": "beat",
    },
    collections.DECOMPOSITION: {
        "resolution": "resolve",
        "resolution_ica": "resolve",
        "resolution_input_key": "resolve",
        "playout": "playout",
        "playout_ica": "playout",
        "playout_input_key": "playout",
        "highlights": "highlights",
        "highlights_ica": "highlights",
        "highlights_input_key": "highlights",
    },
}


def still_on(disabled: frozenset[str] | None = None) -> list[str]:
    """The steps whose fields this script removes that are not switched off."""
    disabled = hold.DISABLED if disabled is None else disabled
    steps = {step for fields in FIELDS.values() for step in fields.values()}
    return sorted(steps - disabled)


def _present(field: str) -> dict:
    return {field: {"$exists": True}}


def count(db) -> dict[str, dict[str, int]]:
    """Per collection, how many records hold each field."""
    return {
        name: {field: db[name].count_documents(_present(field)) for field in fields}
        for name, fields in FIELDS.items()
    }


def backup(db) -> dict[str, list[dict]]:
    """Every value the prune removes, with the record's `question_id`."""
    out = {}
    for name, fields in FIELDS.items():
        projection = {"_id": 0, "question_id": 1, **{f: 1 for f in fields}}
        query = {"$or": [_present(f) for f in fields]}
        out[name] = list(db[name].find(query, projection))
    return out


def prune(db) -> dict[str, int]:
    """Unset the fields; returns the records changed per collection."""
    changed = {}
    for name, fields in FIELDS.items():
        query = {"$or": [_present(f) for f in fields]}
        result = db[name].update_many(query, {"$unset": {f: "" for f in fields}})
        changed[name] = result.modified_count
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--yes", action="store_true", help="remove the fields (else only count)")
    parser.add_argument("--backup", type=Path, help="JSON file for the removed values (with --yes)")
    args = parser.parse_args(argv)
    if args.yes and args.backup is None:
        parser.error("--yes needs --backup FILE")

    on = still_on()
    if on:
        print(f"refused: still switched on: {', '.join(on)} (PIPELINE_DISABLED_STEPS)")
        return 1
    db = MongoClient(database_url(args.database_url)).get_default_database()
    if db[collections.JOBS].count_documents({"status": {"$in": ["queued", "running"]}}):
        print("refused: a pipeline job is running")
        return 1

    for name, fields in count(db).items():
        print(name)
        for field, n in fields.items():
            print(f"  {field:24} {n}")
    if not args.yes:
        print("dry run: nothing removed (--yes --backup FILE to remove)")
        return 0

    saved = backup(db)
    args.backup.write_text(json_util.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"backup: {args.backup} ({sum(len(v) for v in saved.values())} records)")
    for name, n in prune(db).items():
        print(f"pruned {name}: {n} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
