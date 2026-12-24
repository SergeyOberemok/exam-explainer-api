"""Describe questions by their inputs and outputs with ICA (`pipeline/case.py`), for one
section of the bank: a capability-map domain, a chapter or named questions.

The first step of linking questions into a story; the links are found from these texts.
It runs the ordinary "case" job, so a question whose case is current is skipped and an
interrupted run is simply started again. For the whole bank use
`POST /examination/case/backfill`.

Usage: uv run python scripts/write_cases.py [DATABASE_URL]
           (--domain KEY | --chapter KEY | --ids ID,ID,...)
           [--kind developer] [--sample N] [--model M] [--concurrency 4]
           [--force] [--dry-run] [--show] [--out FILE]
  --sample N  only N of them, spread evenly over the section
  --force     write them again, current or not
  --dry-run   list the questions and print the first prompt; ask no model, write nothing
  --show      print the stored cases afterwards
  --out FILE  write the stored cases as Markdown, for a review (holds the answer key)

Check `scripts/ica_health.py` first. The API's job lock does not cover this process: do
not run it while a job of the API works on the same questions.
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import split_scenario
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.pipeline.batch import run_simplification_job
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.steps import case
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.domain import answers_of, correct_indices


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--domain")
    which.add_argument("--chapter")
    which.add_argument("--ids")
    p.add_argument("--kind", default="developer")
    p.add_argument("--sample", type=int)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def spread(items: list, n: int | None) -> list:
    """`n` of `items`, evenly spaced and in order (all of them without `n`)."""
    if not n or n >= len(items):
        return items
    return [items[i * len(items) // n] for i in range(n)]


async def section_ids(db, args) -> list[str]:
    """The question ids of the chosen section, in the vault's teaching order (a chapter:
    by stage and order)."""
    if args.ids:
        return [i.strip() for i in args.ids.split(",") if i.strip()]
    if args.chapter:
        cursor = (
            db[collections.STORY]
            .find({"scenario": args.chapter})
            .sort([("stage", 1), ("order", 1), ("question_id", 1)])
        )
        return [r["question_id"] async for r in cursor]
    stored = await db[collections.CAPABILITY_MAP].find_one({}) or {}
    domain = next((d for d in stored.get("domains") or [] if d.get("key") == args.domain), None)
    if domain is None:
        sys.exit(f"no domain {args.domain!r} in the capability map")
    keys = [k for c in domain.get("capabilities") or [] for k in c.get("problem_keys") or []]
    hubs = {p["key"]: p async for p in db[collections.PROBLEMS].find({"key": {"$in": keys}})}
    ids = [q for k in keys if k in hubs for q in hubs[k].get("question_ids") or []]
    return list(dict.fromkeys(ids))


def as_markdown(doc: dict, record: dict) -> str:
    answers, correct = answers_of(doc), set(correct_indices(doc))
    stem = split_scenario((doc.get("prompt") or {}).get("question"))[1]
    lines = [f"### {stem}", "", f"Correct: {' / '.join(answers[i] for i in sorted(correct))}", ""]
    for name in ("starts_from", "symptom", "cause", "fixed", "leaves_open"):
        lines.append(f"- **{name}**: {record.get(name) or '(nothing follows)'}")
    for w in record.get("if_wrong") or []:
        lines.append(f"- **if wrong**, {answers[w['index']][:110]!r}: {w['then']}")
    return "\n".join([*lines, f"- `{record['question_id']}`", ""])


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        docs = []
        for question_id in await section_ids(db, args):
            doc = await db[collections.EXAMINATION].find_one({"_id": object_id_or_none(question_id)})
            if doc is not None and (args.ids or kind_of(doc) == args.kind):
                docs.append(doc)
        docs = spread(docs, args.sample)
        stores = Stores.from_db(db)
        print(f"{len(docs)} questions")
        if not docs:
            return 1
        if args.dry_run:
            for doc in docs:
                stored = await stores.case.get(str(doc["_id"]))
                current = bool(stored) and stored.get("input_key") == case.input_key(doc)
                print(f"  {doc['_id']} {'current' if current else 'to write'}")
            print("\n--- first prompt ---\n" + "\n\n".join(case.messages(docs[0])))
            return 0
        jobs = JobRepository.from_db(db)
        ids = [d["_id"] for d in docs]
        job_id = await jobs.create("write_cases.py", args.model, len(ids), "case", not args.force)
        llm = build_llm(get_settings())
        try:
            await run_simplification_job(
                stores,
                jobs,
                llm,
                asyncio.Semaphore(1),
                job_id,
                ids,
                args.model,
                "case",
                not args.force,
                args.concurrency,
            )
        finally:
            await llm.aclose()
        job = await jobs.read(job_id)
        print(
            f"job {job.id}: {job.status}, wrote {job.succeeded}, skipped {job.skipped}, failed {job.failed}"
        )
        for e in job.errors:
            print(f"  {e.question_id}: {e.status_code} {e.detail[:300]}")
        texts = []
        for doc in docs:
            record = await stores.case.get(str(doc["_id"]))
            if record:
                texts.append(as_markdown(doc, record))
        if args.show:
            print("\n".join(texts))
        if args.out:
            args.out.write_text("\n".join(texts), encoding="utf-8")
            print(f"wrote {args.out}")
        return 1 if job.failed else 0
    finally:
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
