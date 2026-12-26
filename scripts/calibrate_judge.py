"""Can the judge of the texts be trusted (`.claude/rules/quality.md`)?

Takes questions of the reference set whose texts pass, damages each text in up to four ways
(`quality/planted.py`) and has the judge measure every damaged text, and the untouched text a
second time. Run it again with the same --out to go on after a stop. Reports how many planted faults it catches (the gate named by the damage fails),
how many untouched texts pass again, and how it agrees with the labels. Nothing is stored but
the results file; no text is changed.

Usage: uv run --extra claude python scripts/calibrate_judge.py --out FILE [--sample 12]
           [--split development] [--model claude-opus-5-5] [--concurrency 2]
"""

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from claude_exam.api.core import collections
from claude_exam.api.core.errors import ApiError
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.pipeline.quality import scores
from claude_exam.api.pipeline.quality.judge import JUDGE_MODEL
from claude_exam.api.pipeline.quality.planted import Planted, planted
from claude_exam.api.pipeline.quality.texts import Shown, shown_texts
from claude_exam.api.pipeline.schemas.quality import QualityScores
from claude_exam.api.pipeline.steps import measure
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.domain import answers_of, correct_indices
from claude_exam.cli.arguments import add_model
from claude_exam.cli.questions import spread
from claude_exam.cli.session import open_database, open_llm, run
from claude_exam.paths import REPO_ROOT

REFERENCE = REPO_ROOT / "evals" / "explainer_quality" / "reference.json"


def agreement(items: list[dict], failed: dict[str, list[str]]) -> dict[str, list[int]]:
    """Per metric: labels the judge agrees with, and labels."""
    found: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for item in items:
        if item["id"] in failed:
            for metric, passes in item["labels"].items():
                found[metric][0] += passes == (metric not in failed[item["id"]])
                found[metric][1] += 1
    return dict(found)


def reusable(results: list[dict], model: str) -> dict[tuple[str, str, str], dict]:
    """The stored judgements this run may use again, by question, case and input key: made by
    the same model from the same messages. Failed calls and results without a key are not."""
    return {
        (r["id"], r["case"], r["key"]): r
        for r in results
        if "ok" in r and "key" in r and r.get("model") == model
    }


def trials(shown: Shown, needs: list[dict], correct: str, missed: list[str]) -> list[Planted]:
    """The untouched text and its damaged ones. A damage must make a gate fail that the text
    passes (`missed`: those it misses already), or catching it proves nothing."""
    damaged = [p for p in planted(shown, needs, correct) if p.fails not in missed]
    return [Planted("untouched again", shown, ""), *damaged]


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=12)
    parser.add_argument("--split", default="development", choices=["development", "held_out"])
    parser.add_argument("--concurrency", type=int, default=2)
    add_model(parser)
    parser.set_defaults(model=JUDGE_MODEL)
    args = parser.parse_args(argv)
    items = [i for i in json.loads(REFERENCE.read_text(encoding="utf-8")) if i["split"] == args.split]
    # A run the usage limit stopped goes on where it was.
    before = json.loads(args.out.read_text(encoding="utf-8"))["results"] if args.out.exists() else []
    done = reusable(before, args.model)
    # Results of other prompts and models stay in the file, but not in this report.
    kept = [r for r in before if r not in done.values()]
    results: list[dict] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(agreed: dict | None = None) -> None:
        # After every reply: each one was paid for.
        every = [*kept, *done.values(), *(r for r in results if r not in done.values())]
        args.out.write_text(
            json.dumps({"agreement": agreed, "results": every}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )

    slots = asyncio.Semaphore(args.concurrency)
    async with open_database() as db, open_llm() as llm:
        stores, loaded, missed, passes = Stores.from_db(db), [], {}, {}
        for item in items:
            doc = await db[collections.EXAMINATION].find_one({"_id": object_id_or_none(item["id"])})
            records = await stores.records.load(item["id"])
            if records.quality and records.quality["input_key"] == measure.input_key(doc, records):
                scored = QualityScores(**records.quality["scores"])
                missed[item["id"]] = scores.missed_limits(scored)
                passes[item["id"]] = not scores.failed_gates(scored)
                loaded.append((doc, records))
        passing = spread([x for x in loaded if passes[str(x[0]["_id"])]], args.sample)

        async def judge(doc, records, name, shown, expected):
            key = measure.key_of(doc, records.evidence, records.needs, shown)
            if stored := done.get((str(doc["_id"]), name, key)):
                results.append(stored)
                return
            async with slots:
                try:
                    reply, meta = await measure.measure_item(
                        llm, doc, records.evidence, records.needs, shown, args.model
                    )
                except ApiError as exc:
                    results.append({"id": str(doc["_id"]), "case": name, "error": exc.detail[:300]})
                    return
            fields = measure.record_fields(doc, records.evidence, records.needs, shown, reply, meta)
            scored = QualityScores(**fields["scores"])
            found = scores.missed_limits(scored)
            results.append(
                {
                    "id": str(doc["_id"]),
                    "case": name,
                    "key": key,
                    "model": args.model,
                    "expected": expected,
                    "failed": found,
                    "ok": expected in found if expected else not scores.failed_gates(scored),
                    "tokens": meta.total_tokens,
                    "fact": shown.fact,
                    "faults": fields["faults"],
                }
            )
            save()

        jobs = []
        for doc, records in passing:
            shown = shown_texts(doc, records.case, records.explainer)
            correct = answers_of(doc)[correct_indices(doc)[0]]
            jobs += [
                judge(doc, records, p.name, p.shown, p.fails)
                for p in trials(shown, records.quality["needs"], correct, missed[str(doc["_id"])])
            ]
        await asyncio.gather(*jobs)
    agreed = agreement(items, missed)
    save(agreed)
    print(f"{len(loaded)} of {len(items)} {args.split} questions measured, {len(passing)} passing ones tried")
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_case[r["case"]].append(r)
    for case, rows in sorted(by_case.items()):
        judged = [r for r in rows if "ok" in r]
        print(
            f"  {case}: {sum(r['ok'] for r in judged)} of {len(judged)}, {len(rows) - len(judged)} no reply"
        )
    for metric, (same, total) in agreed.items():
        print(f"  labels {metric}: agrees with {same} of {total}")
    return 0


if __name__ == "__main__":
    run(main)
