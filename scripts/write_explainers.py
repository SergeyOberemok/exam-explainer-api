"""Explain questions in simple words (`pipeline/steps/explainer.py`) and grade the texts
(`steps/grade.py`), for one section of the bank: named questions, a capability-map domain or
a chapter.

It runs the ordinary "explainer" job, so a question whose explainer is current is skipped
and an interrupted run is simply started again. A question needs a current case
(`scripts/write_cases.py`). For the whole bank use `POST /examination/explainer/backfill`.

Usage: uv run python scripts/write_explainers.py [DATABASE_URL]
           (--ids ID,ID,... | --section NAME | --domain KEY | --chapter KEY | --all
            | --flagged)
           [--kind developer] [--sample N] [--model M] [--concurrency 4]
           [--force] [--dry-run | --preview | --regrade | --failing] [--show] [--out FILE]
  --section NAME  one category of the exam, by its exact name ("Security and Safety")
  --flagged   the questions players marked (`question_flags`, open marks), with their notes
  --sample N  only N of them, spread evenly over the section
  --force     write them again, current or not
  --dry-run   list the questions and print the first prompt; ask no model, write nothing
  --preview   ask the model but store nothing: the stored texts and the new ones, with the
              grade (print, or --out FILE)
  --regrade   grade the stored explainers again, rewriting none
  --failing   only the measured texts that miss a limit (`quality.py measure`): each is written
              again with the reasons and measured, and stored only when it is better; then the
              game documents are composed. --out FILE gets every text before and after
  --show      print the stored explainers afterwards
  --out FILE  write the stored explainers as Markdown, for a review (holds the answer key)

Check `scripts/claude_health.py` (or `ica_health.py`) first; with the Claude provider use
--concurrency 2. The API's job lock does not cover this process: do
not run it while a job of the API works on the same questions.
"""

import argparse
import asyncio

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import split_scenario
from claude_exam.api.core import collections
from claude_exam.api.core.errors import ApiError
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.game.flag_repository import FlagRepository
from claude_exam.api.pipeline.steps import explainer, grade
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.domain import answers_of, correct_indices, letter
from claude_exam.cli.arguments import add_section, script_parser
from claude_exam.cli.questions import section_docs, spread
from claude_exam.cli.rewrite_failing import as_markdown as rewrites_as_markdown
from claude_exam.cli.rewrite_failing import failing, rewrite_failing
from claude_exam.cli.session import open_database, open_llm, run
from claude_exam.cli.write_step import add_run, run_job, write_step


def as_markdown(doc: dict, record: dict) -> str:
    """One stored explainer, for a review."""
    answers, correct = answers_of(doc), set(correct_indices(doc))
    stem = split_scenario((doc.get("prompt") or {}).get("question"))[1]
    lines = [f"### `{record['question_id']}`", "", stem, ""]
    if record.get("problem"):
        lines += [f"- **problem:** {record['problem']}"]
    lines += [f"- **fact:** {record['fact'] or '(none)'}"]
    if record.get("analogy"):
        lines += [f"- **analogy:** {record['analogy']}"]
    lines += [f"- test {n}: {t}" for n, t in enumerate(record["tests"], start=1)]
    for o in record["options"]:
        i = o["index"]
        results = " | ".join(f"{'yes' if r['passes'] else 'NO'}: {r['result']}" for r in o["results"])
        lines.append(
            f"- {'**' if i in correct else ''}{letter(i)}{'**' if i in correct else ''} {answers[i][:90]} -> {results}"
        )
        if o.get("why"):
            lines.append(f"  - why: {o['why']}")
    lines.append(
        f"- trap {letter(record['trap']['index'])}: {record['trap']['shared']} || {record['trap']['difference']}"
    )
    lines += [f"- term {t['term']}: {t['meaning']}" for t in record["terms"]]
    lines += [f"- ignore: {t}" for t in record["ignore"]]
    lines.append(f"- rule: {record['rule']}")
    if graded := record.get("grade"):
        lines.append(f"- grade: {'passed' if graded['passed'] else 'NOT PASSED'}")
        lines += [f"  - {v['check']}: {v['reason']}" for v in graded["verdicts"] if not v["passes"]]
    return "\n".join([*lines, ""])


async def preview(db, docs: list[dict], args: argparse.Namespace) -> int:
    """Writes and grades the explainers of `docs` without storing them, and shows each next
    to the texts the game shows today. The exit code."""
    stores, slots = Stores.from_db(db), asyncio.Semaphore(args.concurrency)

    async def one(llm, doc: dict) -> tuple[str, bool]:
        records = await stores.records.load(str(doc["_id"]))
        case = explainer.current_case(doc, records.case)
        if case is None:
            return f"### `{doc['_id']}`\n\nno current case\n", False
        background = explainer.background_facts(doc, records.decomposition)
        stored = records.explainer or {}
        before = [
            "**Now:**",
            f"- background: {' '.join(background) or '(none)'}",
            f"- what is going on: {stored.get('problem') or case.get('cause')}",
            f"- what you need to know: {stored.get('fact') or '(none)'}",
            f"- analogy: {stored.get('analogy') or '(none)'}",
        ]
        async with slots:
            try:
                reply, meta, graded = await explainer.explainer_item(
                    llm, doc, records.objectives, case, background, args.model
                )
            except ApiError as exc:
                failed = [
                    f"### `{doc['_id']}`",
                    "",
                    *before,
                    "",
                    f"FAILED: {exc.detail}",
                    exc.reply or "",
                    "",
                ]
                return "\n".join(failed), False
        fields = explainer.record_fields(doc, records.objectives, case, background, reply, meta, graded)
        text = as_markdown(doc, {"question_id": str(doc["_id"]), **fields})
        return "\n".join([text, *before, ""]), True

    async with open_llm() as llm:
        done = await asyncio.gather(*(one(llm, d) for d in docs))
    out = "\n".join(text for text, _ in done)
    if args.out:
        args.out.write_text(out, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    else:
        print(out)
    print(f"{sum(ok for _, ok in done)} of {len(done)} written, none stored")
    return 0 if all(ok for _, ok in done) else 1


async def improve(db, docs: list[dict], args: argparse.Namespace) -> int:
    stores = Stores.from_db(db)
    docs = await failing(stores, docs)
    print(f"{len(docs)} texts miss a limit")
    if args.dry_run or not docs:
        print("\n".join(f"  {d['_id']}" for d in docs))
        return 0
    async with open_llm() as llm:
        done = await rewrite_failing(stores, llm, docs, args.model, args.concurrency)
        if args.out:
            args.out.write_text(rewrites_as_markdown(done), encoding="utf-8", newline="\n")
            print(f"wrote {args.out}")
        better = {r.question_id for r in done if r.better}
        composed = [d for d in docs if str(d["_id"]) in better]
        if composed:
            job = await run_job(db, llm, "write_explainers.py", "compose", composed, args)
            print(f"composed {job.succeeded}, failed {job.failed}")
    print(f"{len(better)} of {len(done)} stored, {sum(r.tokens for r in done)} tokens")
    return 1 if any(r.error for r in done) else 0


async def flagged_docs(db) -> list[dict]:
    """The questions with an open mark. The notes are what players typed: they are printed
    for a person and go into no prompt."""
    ids: dict[str, None] = {}
    for flag in await FlagRepository(db[collections.QUESTION_FLAGS]).list():
        ids[flag["question_id"]] = None
        about = ", ".join(flag["fields"]) or "all"
        print(f"  {flag['question_id']} {flag['state']} ({about}): {flag['note']!r}")
    query = {"_id": {"$in": [object_id_or_none(i) for i in ids]}}
    return [d async for d in db[collections.EXAMINATION].find(query).sort("_id", 1)]


async def chosen_docs(db, args) -> list[dict]:
    """The questions of the chosen section, category or the whole bank."""
    if args.flagged:
        return await flagged_docs(db)
    if not (args.all or args.section):
        return await section_docs(db, args)
    query: dict = {"pipeline_mode": {"$ne": "manual"}}
    if args.section:
        query["section"] = args.section
    docs = [d async for d in db[collections.EXAMINATION].find(query).sort("_id", 1)]
    return docs if args.all else [d for d in docs if kind_of(d) == args.kind]


async def main(argv: list[str]) -> int:
    parser = script_parser(__doc__)
    which = add_section(parser)
    which.add_argument("--section")
    which.add_argument("--all", action="store_true")
    which.add_argument("--flagged", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--regrade", action="store_true")
    parser.add_argument("--failing", action="store_true")
    add_run(parser)
    args = parser.parse_args(argv)
    async with open_database(args.database_url) as db:
        docs = await chosen_docs(db, args)
        if args.preview:
            return await preview(db, spread(docs, args.sample), args)

        if args.failing:
            return await improve(db, spread(docs, args.sample), args)

        def prompt_of(doc, records):
            if args.regrade:
                texts = grade.stored_texts(records.explainer, doc)
                return grade.messages(doc, texts) if texts else ("", "no current explainer to grade")
            background = explainer.background_facts(doc, records.decomposition)
            return explainer.messages(doc, records.objectives, records.case, background)

        return await write_step(
            db,
            "grade" if args.regrade else "explainer",
            "write_explainers.py",
            docs,
            args,
            prompt_of,
            as_markdown,
        )


if __name__ == "__main__":
    run(main)
