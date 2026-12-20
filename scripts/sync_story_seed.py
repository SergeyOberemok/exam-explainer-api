"""Bring `data/story_seed.json` in line with the live story records.

The seed was the first source of the story records of its questions; since then the
story and beat steps have written them again, so the file drifted from what the game
plays. This rewrites each item's `stage`, `beat`, `win` and `fail` from the question's
live `question_story` record (found by `scenario_catalog.text_hash`), and the play order
inside a chapter's stage from the records' `order` (ties keep the file's order). An item
whose question has no record, or whose record has no beat yet, keeps what it has; a record without win / fail lines (the
story step is switched off since 2026-12-20 and `prune_step_data.py` removed them) keeps
the file's.

It reads the database and writes only the file, and nothing when any resulting item
would not load (`load_story_seed.seed_updates`: the same parser and beat leak check).

Usage: uv run python scripts/sync_story_seed.py [DATABASE_URL] [--dry-run]
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from pymongo import AsyncMongoClient

from claude_exam.api.config import database_url
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.scenario_catalog import STAGE_KEYS, text_hash

SEED = Path(__file__).resolve().parents[1] / "data" / "story_seed.json"
LINES = ("stage", "beat", "win", "fail")


def _loader():
    path = Path(__file__).resolve().parent / "load_story_seed.py"
    spec = importlib.util.spec_from_file_location("load_story_seed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synced_items(
    items: list[dict], docs: list[dict], stories: dict[str, dict]
) -> tuple[list[dict], list[str]]:
    """The seed items with their lines taken from `stories` (live records by question
    id), regrouped by chapter (in the file's order) and stage (in `STAGE_KEYS` order),
    and a line per change."""
    by_hash = {text_hash(d): str(d["_id"]) for d in docs}
    changes: list[str] = []
    rows: list[tuple[dict, float, int]] = []
    for position, item in enumerate(items):
        record = stories.get(by_hash.get(item.get("hash"), ""))
        new = dict(item)
        order: float = float("inf")
        if record is None:
            changes.append(f"{item.get('hash')}: no live record, kept")
        elif not record.get("beat"):
            changes.append(f"{item.get('hash')}: the live record has no beat, kept")
        else:
            # A live record without win / fail lines (the story step is switched off and
            # its lines pruned since 2026-12-20) leaves the file's hand-written ones.
            lines = [k for k in LINES if record.get(k)]
            changed = [k for k in lines if record.get(k) != item.get(k)]
            new.update({k: record[k] for k in lines})
            order = record.get("order", float("inf"))
            if changed:
                changes.append(f"{item.get('hash')}: {', '.join(changed)}")
        rows.append((new, order, position))
    chapters = list(dict.fromkeys(i.get("scenario") for i in items))
    rows.sort(
        key=lambda r: (
            chapters.index(r[0].get("scenario")),
            STAGE_KEYS.index(r[0]["stage"]) if r[0].get("stage") in STAGE_KEYS else len(STAGE_KEYS),
            r[1],
            r[2],
        )
    )
    return [r[0] for r in rows], changes


def render(about: str, items: list[dict]) -> str:
    """The seed file as it is laid out by hand: one item per four lines, a blank line
    between the groups of a chapter's stage."""
    dump = lambda value: json.dumps(value, ensure_ascii=False)  # noqa: E731
    out = ["{", f'  "about": {dump(about)},', '  "items": [']
    previous = None
    for n, item in enumerate(items):
        group = (item.get("scenario"), item.get("stage"))
        if previous is not None and group != previous:
            out.append("")
        previous = group
        head = ", ".join(f"{dump(k)}: {dump(item[k])}" for k in ("hash", "scenario", "stage"))
        rest = [f"{dump(k)}: {dump(v)}" for k, v in item.items() if k not in ("hash", "scenario", "stage")]
        lines = [f"    {{{head},"] + [f"     {r}," for r in rest]
        lines[-1] = lines[-1][:-1] + ("}," if n < len(items) - 1 else "}")
        out.extend(lines)
    out += ["  ]", "}", ""]
    return "\n".join(out)


async def sync(stores: Stores, path: Path, dry_run: bool) -> int:
    seed = json.loads(path.read_text(encoding="utf-8"))
    docs = [doc async for doc in stores.examination.find({})]
    stories = {r["question_id"]: r async for r in stores.story.find()}
    decompositions = {d["question_id"]: d async for d in stores.decomposition.find()}
    items, changes = synced_items(seed["items"], docs, stories)
    for change in changes:
        print(f"  {change}")
    _, problems = _loader().seed_updates(items, docs, decompositions)
    for problem in problems:
        print(f"  ! {problem}")
    if problems:
        print(f"{len(problems)} problem(s); nothing written")
        return 1
    text = render(seed["about"], items)
    same = text == path.read_text(encoding="utf-8")
    if not dry_run and not same:
        path.write_text(text, encoding="utf-8")
    print(
        f"{len(items)} items, {len(changes)} with a change"
        + (" (file already matches)" if same else "")
        + (" (dry run, nothing written)" if dry_run and not same else "")
    )
    return 0


async def main() -> int:
    argv = sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    mongo: AsyncMongoClient = AsyncMongoClient(database_url(args[0] if args else None))
    try:
        return await sync(Stores.from_db(mongo.get_default_database()), SEED, "--dry-run" in argv)
    finally:
        await mongo.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
