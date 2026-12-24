"""Explain questions in simple words with ICA (`pipeline/steps/explainer.py`), for one section of
the bank: named questions, a capability-map domain or a chapter.

It runs the ordinary "explainer" job, so a question whose explainer is current is skipped
and an interrupted run is simply started again. A question needs a current case
(`scripts/write_cases.py`). For the whole bank use `POST /examination/explainer/backfill`.

Usage: uv run python scripts/write_explainers.py [DATABASE_URL]
           (--ids ID,ID,... | --section NAME | --domain KEY | --chapter KEY | --all)
           [--kind developer] [--sample N] [--model M] [--concurrency 4]
           [--force] [--dry-run] [--show] [--out FILE]
  --section NAME  one category of the exam, by its exact name ("Security and Safety")
  --sample N  only N of them, spread evenly over the section
  --force     write them again, current or not
  --dry-run   list the questions and print the first prompt; ask no model, write nothing
  --show      print the stored explainers afterwards
  --out FILE  write the stored explainers as Markdown, for a review (holds the answer key)

Check `scripts/ica_health.py` first. The API's job lock does not cover this process: do
not run it while a job of the API works on the same questions.
"""

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.scenarios import split_scenario
from claude_exam.api.core import collections
from claude_exam.api.pipeline.steps import explainer
from claude_exam.api.questions.domain import answers_of, correct_indices, letter
from claude_exam.cli.arguments import add_section, script_parser
from claude_exam.cli.questions import section_docs
from claude_exam.cli.session import open_database, run
from claude_exam.cli.write_step import add_run, write_step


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
            f"- {'**' if i in correct else ''}{letter(i)}{'**' if i in correct else ''} {answers[i][:90]} -> {results}"
        )
    lines.append(
        f"- trap {letter(record['trap']['index'])}: {record['trap']['shared']} || {record['trap']['difference']}"
    )
    lines += [f"- term {t['term']}: {t['meaning']}" for t in record["terms"]]
    lines += [f"- ignore: {t}" for t in record["ignore"]]
    return "\n".join([*lines, f"- rule: {record['rule']}", ""])


async def chosen_docs(db, args) -> list[dict]:
    """The questions of the chosen section, category or the whole bank."""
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
    add_run(parser)
    args = parser.parse_args(argv)
    async with open_database(args.database_url) as db:
        return await write_step(
            db,
            "explainer",
            "write_explainers.py",
            await chosen_docs(db, args),
            args,
            lambda doc, records: explainer.messages(doc, records.objectives, records.case),
            as_markdown,
        )


if __name__ == "__main__":
    run(main)
