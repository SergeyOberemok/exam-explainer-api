"""Running one pipeline step over chosen questions and showing what it wrote: the whole of
`scripts/write_cases.py` and `scripts/write_explainers.py`, but for the choice."""

import argparse
import asyncio
from collections.abc import Callable
from pathlib import Path

from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.batch import run_simplification_job
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.schemas.jobs import JobStage, SimplificationJob
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.pipeline.stores import Stores
from claude_exam.cli.arguments import add_model
from claude_exam.cli.questions import spread
from claude_exam.cli.session import open_llm


def add_run(parser: argparse.ArgumentParser) -> None:
    """How a step runs over the chosen questions, and what is shown."""
    parser.add_argument("--sample", type=int)
    add_model(parser)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--out", type=Path)


async def run_job(
    db,
    llm: InterrogationService,
    source: str,
    mode: JobStage,
    docs: list[dict],
    args: argparse.Namespace,
    stages: tuple[JobStage, ...] | None = None,
) -> SimplificationJob:
    """The ordinary job `mode` over `docs` (only its `stages`, when given), to its end. A question whose result is current is
    skipped unless `args.force`, so an interrupted run is simply started again."""
    jobs = JobRepository.from_db(db)
    ids = [d["_id"] for d in docs]
    job_id = await jobs.create(source, args.model, len(ids), mode, not args.force)
    await run_simplification_job(
        Stores.from_db(db),
        jobs,
        llm,
        asyncio.Semaphore(1),
        job_id,
        ids,
        args.model,
        mode,
        not args.force,
        args.concurrency,
        stages,
    )
    return await jobs.read(job_id)


async def write_step(
    db,
    stage: JobStage,
    source: str,
    docs: list[dict],
    args: argparse.Namespace,
    prompt_of: Callable,
    as_markdown: Callable[[dict, dict], str],
) -> int:
    """Writes `stage` for `docs`, or with `--dry-run` says which need it and prints the first
    prompt (`prompt_of(doc, records)`); then shows the stored results. The exit code."""
    docs = spread(docs, args.sample)
    print(f"{len(docs)} questions")
    if not docs:
        return 1
    stores, step = Stores.from_db(db), STEPS[stage]
    if args.dry_run:
        prompt = None
        for doc in docs:
            records = await stores.records.load(str(doc["_id"]))
            key = step.expected(doc, records)
            stored = (getattr(records, step.record) or {}).get(step.key_path)
            state = "not ready" if key is None else "current" if stored == key else "to write"
            print(f"  {doc['_id']} {state}")
            if prompt is None and key is not None:
                prompt = prompt_of(doc, records)
        if prompt:
            print("\n--- first prompt ---\n" + "\n\n".join(prompt))
        return 0
    async with open_llm() as llm:
        job = await run_job(db, llm, source, stage, docs, args)
    print(f"job {job.id}: {job.status}, wrote {job.succeeded}, skipped {job.skipped}, failed {job.failed}")
    for e in job.errors:
        print(f"  {e.question_id}: {e.status_code} {e.detail[:400]}")
    texts = []
    for doc in docs:
        record = getattr(await stores.records.load(str(doc["_id"])), step.record)
        if record:
            texts.append(as_markdown(doc, record))
    if args.show:
        print("\n".join(texts))
    if args.out:
        args.out.write_text("\n".join(texts), encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    return 1 if job.failed else 0
