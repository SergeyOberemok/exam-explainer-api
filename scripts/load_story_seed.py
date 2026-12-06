"""Load the hand-written story records of `data/story_seed.json` into `question_story`.

Each seed item names a question by `hash` (`scenario_catalog.text_hash`, so it survives
a new import under new ids) and gives its stage and story lines; the order of the items
inside a chapter's stage is the play order. Items are checked with the same parser as
the model's replies. Only questions without a story record are written (after
`reset_db.py`, which empties `question_story`): a record that exists, model-written or
seeded, is kept unless `--force`, which replaces it (and freezes it as a seed record,
which a backfill leaves alone). Questions without a seed item are not touched (the
story backfill writes those). `scripts/sync_story_seed.py` brings the file in line with
the live records.

Usage: uv run python scripts/load_story_seed.py [DATABASE_URL] [--dry-run] [--force]
Without DATABASE_URL the one from the environment or `.env` is used. Exits with
status 1 when an item is invalid or matches no question; nothing is written then.
"""

import asyncio
import json
import sys
from pathlib import Path

from pymongo import AsyncMongoClient

from claude_exam.api.config import database_url
from claude_exam.api.errors import ApiError
from claude_exam.api.game.domain import answers_of
from claude_exam.api.pipeline.decompose import read_decomposition
from claude_exam.api.pipeline.leaks import answer_only, leak
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.pipeline.story import (
    SEED_LINE_WORDS,
    parse_story,
    record_fields,
)
from claude_exam.api.scenario_catalog import scenario_of, text_hash

SEED = Path(__file__).resolve().parents[1] / "data" / "story_seed.json"


def seed_updates(
    items: list[dict], docs: list[dict], decompositions: dict[str, dict] | None = None
) -> tuple[list[tuple[str, dict]], list[str]]:
    """`(question_id, record fields)` for every seed item, and what is wrong with the
    seed (empty when it can be loaded). A beat is also tested as the beat step tests its
    own (`leaks.leak`, with the question's decomposition from `decompositions`, by
    question id, when it has a current one)."""
    decompositions = decompositions or {}
    by_hash = {text_hash(d): d for d in docs}
    updates: list[tuple[str, dict]] = []
    problems: list[str] = []
    seen: set[str] = set()
    position: dict[tuple, int] = {}
    for item in items:
        name = item.get("hash")
        doc = by_hash.get(name)
        if doc is None:
            problems.append(f"{name}: no question has this hash")
            continue
        if name in seen:
            problems.append(f"{name}: listed twice")
            continue
        seen.add(name)
        scenario = scenario_of(doc)
        if scenario is None or scenario.key != item.get("scenario"):
            problems.append(
                f"{name}: the question's chapter is {scenario.key if scenario else None!r}, "
                f"the seed says {item.get('scenario')!r}"
            )
            continue
        try:
            fields = parse_story(item, answers_of(doc), max_words=SEED_LINE_WORDS, with_beat=True)
        except ApiError as exc:
            problems.append(f"{name}: {exc.detail}")
            continue
        decomposition = read_decomposition(decompositions.get(str(doc["_id"])), doc)
        reason = leak(fields["beat"], answer_only(doc, decomposition).narrow())
        if reason:
            problems.append(f"{name}: the beat {reason}")
            continue
        # A beat the model wrote earlier leaves its metadata behind otherwise.
        fields = {**fields, "beat_ica": None, "beat_input_key": None}
        node = (scenario.key, fields["stage"])
        position[node] = position.get(node, 0) + 1
        updates.append((str(doc["_id"]), record_fields(doc, fields, "seed", position[node])))
    return updates, problems


async def load(stores: Stores, items: list[dict], dry_run: bool, force: bool = False) -> int:
    """Check the seed against the stored questions and, unless `dry_run`, write it
    (`StoryRepository.upsert`, as the story step writes its records) for the questions
    that have no story record yet, or for all of them with `force`."""
    docs = [doc async for doc in stores.examination.find({})]
    decompositions = {d["question_id"]: d async for d in stores.decomposition.find()}
    updates, problems = seed_updates(items, docs, decompositions)
    for problem in problems:
        print(f"  ! {problem}")
    if problems:
        print(f"{len(problems)} problem(s); nothing written")
        return 1
    existing = {qid async for qid in stores.story.question_ids()}
    chosen = [(qid, f) for qid, f in updates if force or qid not in existing]
    if not dry_run:
        for question_id, fields in chosen:
            await stores.story.upsert(question_id, {**fields, "ica": None})
    kept = len(updates) - len(chosen)
    print(
        f"{len(updates)} of {len(docs)} questions have a seed item: "
        f"{len(chosen)} {'to write' if dry_run else 'written'}, {kept} kept"
        + (" (have a record; --force overwrites)" if kept else "")
        + (" (dry run, nothing written)" if dry_run else "")
    )
    return 0


async def main() -> int:
    argv = sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    mongo: AsyncMongoClient = AsyncMongoClient(database_url(args[0] if args else None))
    try:
        items = json.loads(SEED.read_text(encoding="utf-8"))["items"]
        return await load(
            Stores.from_db(mongo.get_default_database()), items, "--dry-run" in argv, "--force" in argv
        )
    finally:
        await mongo.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
