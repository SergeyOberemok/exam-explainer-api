"""Fold the game's old player ids into one: their learned questions, resets and rounds.

A player is an anonymous id the game makes up (`learned_repository.py`). When one person
played under several ids (before the game pinned `PlayerIdStore.FixedId`), their progress
is split: the counts and the capability map's mastery read one id only. This moves
everything of the `--from` ids to the `--into` id:

- `learned_questions`: each mark goes to the target, keyed by question (the unique
  index): a question both learned keeps the earliest `learned_at`, and the mark that has
  a `text_hash` keeps it. The old marks are then deleted.
- `learned_resets`: the latest `reset_at` per exam.
- `game_rounds`: `filters.player` is set to the target, so their answers count for it
  and a reinstalled game lists their saves.

Marks first, rounds last, each step repeatable, so a run cut off is simply run again.
Without `--yes` it only prints what it would do.

Usage: uv run python scripts/merge_players.py [DATABASE_URL] --into ID --from ID [--from ID ...] [--yes]
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import re
import sys

from pymongo import MongoClient

from claude_exam.api.core import collections
from claude_exam.api.game.schemas import PLAYER_ID_PATTERN


def parse(argv: list[str]) -> tuple[list[str], str, list[str], bool]:
    """Positional arguments, the target id, the source ids and `--yes`."""
    args: list[str] = []
    into, sources = "", []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--into", "--from"):
            if i + 1 >= len(argv):
                raise SystemExit(f"{arg} needs an id")
            if arg == "--into":
                into = argv[i + 1]
            else:
                sources.append(argv[i + 1])
            i += 2
            continue
        if arg == "--yes":
            pass
        elif arg.startswith("--"):
            raise SystemExit(f"unknown option {arg}")
        else:
            args.append(arg)
        i += 1
    return args, into, list(dict.fromkeys(sources)), "--yes" in argv


def problems(into: str, sources: list[str]) -> list[str]:
    found = []
    if not into:
        found.append("--into is required")
    if not sources:
        found.append("at least one --from is required")
    for player in [into, *sources]:
        if player and not re.fullmatch(PLAYER_ID_PATTERN, player):
            found.append(f"{player!r} is not a player id")
    if into in sources:
        found.append("--into is one of the --from ids")
    return found


def report(db, into: str, sources: list[str]) -> dict:
    """What a merge would move: per source its marks (and how many the target has too),
    resets and rounds."""
    learned = db[collections.LEARNED]
    target = {d["question_id"] for d in learned.find({"player_id": into}, {"question_id": 1})}
    rows = {}
    for player in sources:
        marks = [d["question_id"] for d in learned.find({"player_id": player}, {"question_id": 1})]
        rows[player] = {
            "marks": len(marks),
            "shared": len(target & set(marks)),
            "resets": db[collections.LEARNED_RESETS].count_documents({"player_id": player}),
            "rounds": db[collections.ROUNDS].count_documents({"filters.player": player}),
        }
        target |= set(marks)
    return {
        "target": len({d["question_id"] for d in learned.find({"player_id": into}, {"question_id": 1})}),
        "after": len(target),
        "sources": rows,
    }


def merge(db, into: str, sources: list[str]) -> None:
    learned = db[collections.LEARNED]
    resets = db[collections.LEARNED_RESETS]
    for player in sources:
        for mark in learned.find({"player_id": player}):
            update: dict = {"$min": {"learned_at": mark["learned_at"]}} if mark.get("learned_at") else {}
            on_insert = {"kind": mark.get("kind") or ""}
            if mark.get("text_hash"):
                on_insert["text_hash"] = mark["text_hash"]
            update["$setOnInsert"] = on_insert
            learned.update_one({"player_id": into, "question_id": mark["question_id"]}, update, upsert=True)
            if mark.get("text_hash"):
                # A target mark made before text hashes takes the source's.
                learned.update_one(
                    {"player_id": into, "question_id": mark["question_id"], "text_hash": {"$in": [None, ""]}},
                    {"$set": {"text_hash": mark["text_hash"]}},
                )
        learned.delete_many({"player_id": player})
        for reset in resets.find({"player_id": player}):
            resets.update_one(
                {"player_id": into, "kind": reset.get("kind") or ""},
                {"$max": {"reset_at": reset["reset_at"]}},
                upsert=True,
            )
        resets.delete_many({"player_id": player})
        db[collections.ROUNDS].update_many({"filters.player": player}, {"$set": {"filters.player": into}})


def main() -> int:
    args, into, sources, yes = parse(sys.argv[1:])
    found = problems(into, sources)
    if found:
        print("\n".join(found))
        return 2
    from claude_exam.api.core.config import database_url

    db = MongoClient(database_url(args[0] if args else None)).get_default_database()
    before = report(db, into, sources)
    print(f"database {db.name!r}: into {into} ({before['target']} learned)")
    for player, row in before["sources"].items():
        print(
            f"  {'merge' if yes else 'would merge'} {player}: {row['marks']} learned "
            f"({row['shared']} already the target's), {row['resets']} resets, {row['rounds']} rounds"
        )
    print(f"  learned after: {before['after']}")
    if not yes:
        print("\nnothing changed (pass --yes to do it)")
        return 0
    merge(db, into, sources)
    after = report(db, into, sources)
    left = {p: r for p, r in after["sources"].items() if r["marks"] or r["resets"] or r["rounds"]}
    print(f"\ndone: {after['target']} learned under {into}" + (f"; still left: {left}" if left else ""))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
