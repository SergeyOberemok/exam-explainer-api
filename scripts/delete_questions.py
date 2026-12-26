"""Delete the questions of whole source files from the bank, with every record derived
from them: for exam files a newer edition has made obsolete.

The bank has no delete route on purpose (questions are read and created through the API,
never removed); this script is the one explicit path. It selects the `examination`
documents whose `source` is one of the given files and deletes, by question id, their
pipeline records (`question_objectives`, `question_story`, `question_decomposition`), their
game document (`game_question`), their vault findings (`question_findings`, which frees
their titles) and the players' learned marks (`learned_questions`), then the questions
themselves last, so a run cut short can simply be run again.

Not touched: the curated `problems`, `capability_map` and `problem_colours` (the next vault
pass and push rewrite them; until then a hub may list ids that are gone, which the game
counts as 0 served), the curated `campaigns` (the game skips the places and doors of a
question that is gone; load the campaign file again to drop them), the job history and the game rounds (a round already skips a question
that is gone, and rounds expire).

Without `--yes` it only prints what it would delete. A source that matches no question is
refused, so a typo deletes nothing. It refuses while a job is running (`--force` to go on
anyway).

Usage: uv run python scripts/delete_questions.py [DATABASE_URL] --source FILE [--source FILE ...] [--yes] [--force]
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import sys

from claude_exam.api.core import collections
from claude_exam.cli.session import sync_database

# Keyed by the question id as a string, in this order; `examination` goes last.
BY_QUESTION = (
    collections.OBJECTIVES,
    collections.STORY,
    collections.DECOMPOSITION,
    collections.CASE,
    collections.EXPLAINER,
    collections.EVIDENCE,
    collections.NEEDS,
    collections.QUALITY,
    collections.QUESTION_LINKS,
    collections.GAME_QUESTION,
    collections.QUESTION_FINDINGS,
    collections.LEARNED,
)
FLAGS = {"--yes", "--force"}


class Usage(Exception):
    """Bad arguments: the message says which."""


def parse(argv: list[str]) -> tuple[str | None, list[str], set[str]]:
    """(DATABASE_URL or None, the sources, the flags)."""
    url, sources, flags = None, [], set()
    args = iter(argv)
    for arg in args:
        if arg == "--source":
            value = next(args, None)
            if not value or value.startswith("--"):
                raise Usage("--source needs a file name")
            sources.append(value)
        elif arg in FLAGS:
            flags.add(arg)
        elif arg.startswith("--"):
            raise Usage(f"unknown option {arg}")
        elif url is None:
            url = arg
        else:
            raise Usage(f"unexpected argument {arg!r}")
    if not sources:
        raise Usage("name at least one --source")
    return url, list(dict.fromkeys(sources)), flags


def run(db, sources: list[str], yes: bool, force: bool, out=print) -> int:
    """Plan (and with `yes` do) the deletion on `db`; the exit code."""
    exam = db[collections.EXAMINATION]
    ids: list = []
    missing = []
    for source in sources:
        found = [d["_id"] for d in exam.find({"source": source}, {"_id": 1})]
        out(f"  {source}: {len(found)} questions")
        if not found:
            missing.append(source)
        ids.extend(found)
    if missing:
        out(f"\nno question has source {', '.join(missing)}: nothing changed")
        return 1
    if not force:
        running = db[collections.JOBS].count_documents({"status": "running"})
        if running:
            out(f"\n{running} job(s) marked running: stop them first, or pass --force")
            return 1

    keys = [str(i) for i in ids]
    verb = "delete" if yes else "would delete"
    for name in BY_QUESTION:
        n = db[name].count_documents({"question_id": {"$in": keys}})
        out(f"  {verb}: {n} from {name}")
    out(f"  {verb}: {len(ids)} from {collections.EXAMINATION}")
    if not yes:
        out("\nnothing changed (pass --yes to do it)")
        return 0

    for name in BY_QUESTION:
        db[name].delete_many({"question_id": {"$in": keys}})
    exam.delete_many({"_id": {"$in": ids}})
    out(
        "\ndone. problems and the capability map still list these ids until the next vault"
        " pass: export_raw.py --clean, regroup the hubs (problem-linker), push_findings.py"
    )
    return 0


def main() -> int:
    try:
        url, sources, flags = parse(sys.argv[1:])
    except Usage as exc:
        print(f"{exc}\n\n{__doc__.strip().splitlines()[-2]}", file=sys.stderr)
        return 2
    db = sync_database(url)
    print(f"database {db.name!r}:")
    return run(db, sources, "--yes" in flags, "--force" in flags)


if __name__ == "__main__":
    sys.exit(main())
