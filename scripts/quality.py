"""How good "What is going on" and "What you need to know" are, in numbers, with the source of
every verdict (`.claude/rules/quality.md`).

Five commands. `docs` saves and indexes the official pages the questions and the
facts catalog cite. `evidence` stores the passages for each question. `measure` runs the
ordinary "measure" job (needed facts, then the scores), which skips what is current, so an
interrupted run is simply started again. `rescore` computes the scores again from the stored
verdicts, after the name check or a formula changed, and asks no model. `report` prints the stored scores per section of the
capability map. None of them changes a text.

Usage: uv run --extra rag python scripts/quality.py docs [--refresh] [--limit N]
       uv run --extra rag python scripts/quality.py evidence CHOICE [--force]
       uv run --extra claude python scripts/quality.py measure CHOICE [--needs-only | --old]
                                                        [--concurrency 2] [--force]
       uv run python scripts/quality.py rescore CHOICE
       uv run python scripts/quality.py report CHOICE [--out FILE]
  CHOICE      --ids ID,ID,... | --domain KEY | --chapter KEY | --all, with [--kind developer]
              [--sample N]; every command takes [--database-url URL]
  --refresh   ask for saved pages again too. Every `docs` run lists the questions whose
              passages came from a page that changed
  --needs-only  only the needed facts, before the texts are written: shows what the
              documentation lacks and where it contradicts a key
  --old       also texts from before the explainer had a "problem" (left out otherwise)
  --limit N   only the N pages cited most (a first look)

Run `scripts/claude_health.py` before `measure`; do not
run it while a job of the API works on the same questions. The report holds the answer key.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from claude_exam.api.catalogs.feature_facts import features
from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.records import matches
from claude_exam.api.content.source import explained_text, source_parts
from claude_exam.api.core import collections
from claude_exam.api.pipeline.quality.judge import JUDGE_MODEL
from claude_exam.api.pipeline.quality.report import as_markdown, section_rows
from claude_exam.api.pipeline.steps import measure
from claude_exam.api.pipeline.stores import Stores
from claude_exam.cli.arguments import add_section
from claude_exam.cli.questions import section_docs, spread
from claude_exam.cli.session import open_database, open_llm, run
from claude_exam.cli.write_step import run_job


def documentation_index():
    """The documentation's folder and its index (needs the `rag` extra)."""
    from claude_exam.rag.docs import NoVectors
    from claude_exam.rag.settings import get_rag_settings
    from claude_exam.rag.store import VaultIndex

    folder = get_rag_settings().vault / ".rag"
    return folder / "docs", VaultIndex(folder / "docs-lancedb", NoVectors.dims)


async def chosen(db, args) -> list[dict]:
    if not args.all:
        return spread(await section_docs(db, args), args.sample)
    docs = [d async for d in db[collections.EXAMINATION].find({}).sort("_id", 1)]
    return spread([d for d in docs if kind_of(d) == args.kind], args.sample)


async def docs_command(db, args) -> int:
    import httpx

    from claude_exam.rag import docs
    from claude_exam.rag.indexer import sync

    counts: Counter[str] = Counter()
    async for doc in db[collections.EXAMINATION].find({}):
        if kind_of(doc) == args.kind:
            counts.update(docs.cited(explained_text(doc)).keys())
    counts.update({p: 1 for f in features() if (p := docs.page_of(f.source))})
    pages = [p for p, _ in counts.most_common(args.limit)]
    root, index = documentation_index()
    wanted = [p for p in pages if args.refresh or docs.saved_page(root, p) is None]
    print(f"{len(pages)} pages cited, {len(wanted)} to ask for")
    changed, failed = [], []
    today = datetime.now(UTC).date()
    with httpx.Client(timeout=30, follow_redirects=True) as client, ThreadPoolExecutor(6) as pool:

        def fetch(page: str):
            try:
                return page, docs.save_page(root, page, docs.fetch_page(client, page), today), ""
            except (httpx.HTTPError, ValueError) as exc:
                return page, False, str(exc) or type(exc).__name__

        for page, new, error in pool.map(fetch, wanted):
            if error:
                failed.append(f"  {page}: {error}")
            elif new:
                changed.append(page)
    print(f"{len(changed)} new or changed, {len(failed)} not saved")
    print("\n".join(failed))
    started = time.monotonic()
    report = sync(root, index, docs.NoVectors())
    print(
        f"index: {report.chunks_total} passages, {len(report.files_changed)} pages read "
        f"in {time.monotonic() - started:.0f}s"
    )
    # From the stored passages, not from this run: an earlier one may have been stopped here.
    touched = [
        r["question_id"]
        async for r in db[collections.EVIDENCE].find({})
        if any(docs.changed_since(root, p["url"], r["updated_at"]) for p in r["passages"])
    ]
    if touched:
        print(f"{len(touched)} questions have passages of a changed page: {','.join(touched)}")
        print("choose them again with `quality.py evidence --ids ... --force`")
    return 0


async def evidence_command(db, args) -> int:
    from claude_exam.rag import docs

    stores = Stores.from_db(db)
    root, index = documentation_index()
    pages = docs.pages_by_path(root)
    if not pages:
        sys.exit("no documentation saved: run `quality.py docs` first")
    written = 0
    for doc in await chosen(db, args):
        question_id = str(doc["_id"])
        if not args.force and matches(await stores.evidence.get(question_id), doc):
            continue
        asked = explained_text(doc)
        links = docs.cited(asked)
        for f in features():
            if f.pattern.search(asked) and (page := docs.page_of(f.source)):
                links.setdefault(page, [])
        _paragraph, stem, answers = source_parts(doc)
        found = docs.passages_for(index, pages, [stem, *answers], links)
        fields = {"text_hash": text_hash(doc), "passages": [p.as_dict() for p in found]}
        await stores.evidence.upsert(question_id, fields)
        written += 1
    print(f"passages stored for {written} questions")
    return 0


async def is_written(db, doc: dict) -> bool:
    """Whether the question's texts are the explainer's own. An older one never passed (0 of
    36 on 2026-12-26), so measuring it before it is rewritten tells nothing new."""
    record = await Stores.from_db(db).explainer.get(str(doc["_id"]))
    return matches(record, doc) and bool(record.get("problem"))


async def measure_command(db, args) -> int:
    docs = await chosen(db, args)
    ready = [d for d in docs if matches(await Stores.from_db(db).evidence.get(str(d["_id"])), d)]
    print(f"{len(docs)} questions, {len(docs) - len(ready)} without passages are left out")
    stages = ("needs",) if args.needs_only else None
    if not (args.needs_only or args.old):
        written = [d for d in ready if await is_written(db, d)]
        print(f"{len(ready) - len(written)} old texts are left out: rewrite them first (or --old)")
        ready = written
    if not ready:
        return 1
    async with open_llm() as llm:
        job = await run_job(db, llm, "quality.py", "measure", ready, args, stages)
    print(f"job {job.id}: {job.status}, wrote {job.succeeded}, skipped {job.skipped}, failed {job.failed}")
    for e in job.errors:
        print(f"  {e.question_id} {e.stage}: {e.status_code} {e.detail[:400]}")
    return 1 if job.failed else 0


async def rescore_command(db, args) -> int:
    stores, changed, outdated = Stores.from_db(db), 0, 0
    for doc in await chosen(db, args):
        question_id = str(doc["_id"])
        records = await stores.records.load(question_id)
        if records.quality is None:
            continue
        fields = measure.rescored(doc, records)
        if fields is None:
            outdated += 1
        elif any(records.quality[k] != v for k, v in fields.items()):
            await stores.quality.upsert(question_id, fields)
            changed += 1
    print(f"{changed} records have other scores, {outdated} are outdated and left alone")
    return 0


async def report_command(db, args) -> int:
    stores, rows = Stores.from_db(db), []
    capability_map = await db[collections.CAPABILITY_MAP].find_one({}) or {}
    problems = [p async for p in db[collections.PROBLEMS].find({})]
    for doc in await chosen(db, args):
        records = await stores.records.load(str(doc["_id"]))
        rows.append((doc, records))
    text = as_markdown(section_rows(rows, capability_map, problems))
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


COMMANDS = {
    "docs": docs_command,
    "evidence": evidence_command,
    "measure": measure_command,
    "rescore": rescore_command,
    "report": report_command,
}


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = top.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        sub = commands.add_parser(name)
        sub.add_argument("--database-url")
        if name == "docs":
            sub.add_argument("--kind", default="developer")
            sub.add_argument("--refresh", action="store_true")
            sub.add_argument("--limit", type=int)
            continue
        add_section(sub).add_argument("--all", action="store_true")
        sub.add_argument("--sample", type=int)
        if name in ("evidence", "measure"):
            sub.add_argument("--force", action="store_true")
        if name == "measure":
            which = sub.add_mutually_exclusive_group()
            which.add_argument("--needs-only", action="store_true")
            which.add_argument("--old", action="store_true")
            sub.set_defaults(model=JUDGE_MODEL)
            sub.add_argument("--concurrency", type=int, default=2)
        if name == "report":
            sub.add_argument("--out", type=Path)
    return top


async def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    async with open_database(args.database_url) as db:
        return await COMMANDS[args.command](db, args)


if __name__ == "__main__":
    run(main)
