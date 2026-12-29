"""Remove the data of the old analogy steps, keeping one analogy per question.

The `analogy` and `analogy_payoff` steps are gone: the analogy a question shows is
`question_explainer.analogy`. Where a question has none there, this copies the old setup
into it, then deletes the old fields and payoffs and rebuilds the briefings and game
documents (no model call). A one-off: run it once on every database.

- Copy: the source is the `analogy` part of the question's game document, so only a setup
  that passed the leak gate and was written for the question's text as it is comes along.
  A question without an explainer record gets one that holds the analogy alone.
- Delete: the six `analogy*` fields of `question_decomposition` and `key.analogy` of game
  documents and stored rounds.

Everything deleted is written to `--backup` first (an existing file is never
overwritten). Without `--yes` it only prints what it would do; it can be run again.

Usage: uv run python scripts/remove_old_analogy.py [DATABASE_URL] [--backup FILE] [--yes]
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import asyncio
import json
from pathlib import Path

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core import collections
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.pipeline.batch import run_simplification_job
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.stores import Stores
from claude_exam.cli.arguments import script_parser
from claude_exam.cli.session import open_database, open_llm, run

FIELDS = (
    "analogy",
    "analogy_ica",
    "analogy_input_key",
    "analogy_payoff",
    "analogy_payoff_ica",
    "analogy_payoff_input_key",
)
BACKUP = Path(__file__).resolve().parents[2] / "claude-exam-questions" / "exports" / "old-analogy-backup.json"


def free_path(path: Path) -> Path:
    """`path`, or the first numbered sibling that does not exist."""
    n, found = 1, path
    while found.exists():
        n += 1
        found = path.with_stem(f"{path.stem}-{n}")
    return found


async def old_data(db) -> dict:
    """Everything the run deletes or replaces, by collection."""
    query = {"$or": [{f: {"$ne": None}} for f in FIELDS]}
    decompositions = [
        {"question_id": r["question_id"], **{f: r[f] for f in FIELDS if f in r}}
        async for r in db[collections.DECOMPOSITION].find(query)
    ]
    games = []
    async for g in db[collections.GAME_QUESTION].find({}):
        payoff = (g.get("key") or {}).get("analogy")
        parts = [p for p in g["public"].get("briefing") or [] if p["role"] == "analogy"]
        if payoff or parts:
            games.append(
                {
                    "question_id": g["question_id"],
                    "text_hash": g.get("text_hash"),
                    "parts": parts,
                    "payoff": payoff,
                }
            )
    rounds = []
    async for r in db[collections.ROUNDS].find({}, {"questions": 1}):
        payoffs = {
            qid: entry["key"]["analogy"]
            for qid, entry in (r.get("questions") or {}).items()
            if "analogy" in (entry.get("key") or {})
        }
        if payoffs:
            rounds.append({"_id": str(r["_id"]), "object_id": r["_id"], "payoffs": payoffs})
    return {"decompositions": decompositions, "games": games, "rounds": rounds}


async def to_copy(db, games: list[dict], docs: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """The explainer analogies to write (question id, text hash, analogy), and the
    questions left alone because their explainer was written for another text."""
    explainers = {r["question_id"]: r async for r in db[collections.EXPLAINER].find({})}
    copies, stale = [], []
    for game in games:
        question_id = game["question_id"]
        doc, record = docs.get(question_id), explainers.get(question_id)
        if doc is None or not game["parts"] or game["text_hash"] != text_hash(doc):
            continue
        if record and record.get("text_hash") != text_hash(doc):
            stale.append(question_id)
        elif not (record or {}).get("analogy"):
            copies.append(
                {
                    "question_id": question_id,
                    "text_hash": text_hash(doc),
                    "analogy": game["parts"][0]["text"],
                    "new_record": record is None,
                }
            )
    return copies, stale


async def rebuild(db) -> None:
    """The briefing job over every decomposed question: briefing, then compose."""
    stores, jobs = Stores.from_db(db), JobRepository.from_db(db)
    ids = [r["question_id"] async for r in db[collections.DECOMPOSITION].find({}, {"question_id": 1})]
    docs = [d async for d in db[collections.EXAMINATION].find({}, {"_id": 1}) if str(d["_id"]) in set(ids)]
    async with open_llm() as llm:
        job_id = await jobs.create("remove_old_analogy.py", DEFAULT_MODEL, len(docs), "briefing", True)
        await run_simplification_job(
            stores,
            jobs,
            llm,
            asyncio.Semaphore(1),
            job_id,
            [d["_id"] for d in docs],
            DEFAULT_MODEL,
            "briefing",
            True,
            8,
        )
    job = await jobs.read(job_id)
    print(
        f"rebuild job {job.id}: {job.status}, wrote {job.succeeded}, skipped {job.skipped}, failed {job.failed}"
    )
    for e in job.errors:
        print(f"  {e.question_id}: {e.status_code} {e.detail[:200]}")


async def main(argv: list[str]) -> int:
    parser = script_parser(__doc__)
    parser.add_argument("--backup", type=Path, default=BACKUP)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    async with open_database(args.database_url) as db:
        data = await old_data(db)
        docs = {str(d["_id"]): d async for d in db[collections.EXAMINATION].find({})}
        copies, stale = await to_copy(db, data["games"], docs)
        print(
            f"old data: {len(data['decompositions'])} decompositions, "
            f"{sum(1 for g in data['games'] if g['payoff'])} game payoffs, "
            f"{len(data['rounds'])} rounds with a payoff"
        )
        new = sum(c["new_record"] for c in copies)
        print(f"to copy: {len(copies)} analogies ({new} into a new explainer record)")
        if stale:
            print(f"left alone, explainer written for another text: {', '.join(stale)}")
        if not args.yes:
            print("dry run: nothing written (--yes to apply)")
            return 0

        if data["decompositions"] or data["rounds"] or any(g["payoff"] for g in data["games"]):
            path = free_path(args.backup)
            path.parent.mkdir(parents=True, exist_ok=True)
            saved = {**data, "rounds": [{"_id": r["_id"], "payoffs": r["payoffs"]} for r in data["rounds"]]}
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            print(f"backup: {path}")

        stores = Stores.from_db(db)
        for copy in copies:
            fields = {"text_hash": copy["text_hash"], "analogy": copy["analogy"]}
            await stores.explainer.upsert(copy["question_id"], fields)
        for record in data["decompositions"]:
            await db[collections.DECOMPOSITION].update_one(
                {"question_id": record["question_id"]}, {"$unset": dict.fromkeys(FIELDS, "")}
            )
        await db[collections.GAME_QUESTION].update_many({}, {"$unset": {"key.analogy": ""}})
        for stored in data["rounds"]:
            unset = {f"questions.{qid}.key.analogy": "" for qid in stored["payoffs"]}
            await db[collections.ROUNDS].update_one({"_id": stored["object_id"]}, {"$unset": unset})
        print("copied and deleted; rebuilding briefings and game documents")
        await rebuild(db)
    return 0


if __name__ == "__main__":
    run(main)
