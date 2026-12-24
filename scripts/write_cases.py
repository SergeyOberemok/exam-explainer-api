"""Describe questions by their inputs and outputs with ICA (`pipeline/steps/case.py`), for one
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

from claude_exam.api.catalogs.scenarios import split_scenario
from claude_exam.api.pipeline.steps import case
from claude_exam.api.questions.domain import answers_of, correct_indices
from claude_exam.cli.arguments import add_section, script_parser
from claude_exam.cli.questions import section_docs
from claude_exam.cli.session import open_database, run
from claude_exam.cli.write_step import add_run, write_step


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
    parser = script_parser(__doc__)
    add_section(parser)
    add_run(parser)
    args = parser.parse_args(argv)
    async with open_database(args.database_url) as db:
        return await write_step(
            db,
            "case",
            "write_cases.py",
            await section_docs(db, args),
            args,
            lambda doc, records: case.messages(doc),
            as_markdown,
        )


if __name__ == "__main__":
    run(main)
