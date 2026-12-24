"""Explain questions in simple words with ICA (`pipeline/explainer.py`), for one section of
the bank: named questions, a capability-map domain or a chapter.

It runs the ordinary "explainer" job, so a question whose explainer is current is skipped
and an interrupted run is simply started again. A question needs a current case
(`scripts/write_cases.py`). For the whole bank use `POST /examination/explainer/backfill`.

Usage: uv run python scripts/write_explainers.py [DATABASE_URL]
           (--ids ID,ID,... | --section NAME | --domain KEY | --chapter KEY | --all)
           [--kind developer] [--sample N] [--model M] [--concurrency 4]
           [--force] [--dry-run] [--out FILE]
  --section NAME  one category of the exam, by its exact name ("Security and Safety")
  --sample N  only N of them, spread evenly over the section
  --force     write them again, current or not
  --dry-run   list the questions and print the first prompt; ask no model, write nothing
  --out FILE  write the stored explainers as Markdown, for a review (holds the answer key)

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
from claude_exam.api.pipeline.steps import explainer
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.domain import answers_of, correct_indices
from write_cases import section_ids, spread


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids")
    which.add_argument("--section")
    which.add_argument("--domain")
    which.add_argument("--chapter")
    which.add_argument("--all", action="store_true")
    p.add_argument("--kind", default="developer")
    p.add_argument("--sample", type=int)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


def as_markdown(doc: dict, record: dict) -> str:
    """One stored explainer, for a review."""
    answers, correct = answers_of(doc), set(correct_indices(doc))
    stem = split_scenario((doc.get("prompt") or {}).get("question"))[1]
    lines = [f"### `{record['question_id']}`", "", stem, ""]
    lines += [f"- fact: {record['fact'] or '(none)'}"]
    lines += [f"- test {n}: {t}" for n, t in enumerate(record["tests"], start=1)]
    for o in record["options"]:
        i = o["index"]
        results = " | ".join(f"{'yes' if r['passes'] else 'NO'}: {r['result']}" for r in o["results"])
        lines.append(
            f"- {'**' if i in correct else ''}{explainer.letter(i)}{'**' if i in correct else ''} {answers[i][:90]} -> {results}"
        )
    lines.append(
        f"- trap {explainer.letter(record['trap']['index'])}: {record['trap']['shared']} || {record['trap']['difference']}"
    )
    lines += [f"- term {t['term']}: {t['meaning']}" for t in record["terms"]]
    lines += [f"- ignore: {t}" for t in record["ignore"]]
    return "\n".join([*lines, f"- rule: {record['rule']}", ""])


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        if args.all:
            docs = [
                d
                async for d in db[collections.EXAMINATION]
                .find({"pipeline_mode": {"$ne": "manual"}})
                .sort("_id", 1)
            ]
        elif args.section:
            query = {"section": args.section, "pipeline_mode": {"$ne": "manual"}}
            docs = [
                d
                async for d in db[collections.EXAMINATION].find(query).sort("_id", 1)
                if kind_of(d) == args.kind
            ]
        else:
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
            prompt = None
            for doc in docs:
                records = await stores.records.load(str(doc["_id"]))
                key = explainer.input_key(doc, records.objectives, records.case)
                current = key is not None and (records.explainer or {}).get("input_key") == key
                print(
                    f"  {doc['_id']} {'no current case' if key is None else 'current' if current else 'to write'}"
                )
                if prompt is None and key is not None:
                    prompt = explainer.messages(doc, records.objectives, records.case)
            if prompt:
                print("\n--- first prompt ---\n" + "\n\n".join(prompt))
            return 0
        jobs = JobRepository.from_db(db)
        ids = [d["_id"] for d in docs]
        job_id = await jobs.create("write_explainers.py", args.model, len(ids), "explainer", not args.force)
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
                "explainer",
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
            print(f"  {e.question_id}: {e.status_code} {e.detail[:400]}")
        if args.out:
            texts = []
            for doc in docs:
                record = await stores.explainer.get(str(doc["_id"]))
                if record:
                    texts.append(as_markdown(doc, record))
            args.out.write_text("\n".join(texts), encoding="utf-8", newline="\n")
        return 0 if not job.failed else 1
    finally:
        await client.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
