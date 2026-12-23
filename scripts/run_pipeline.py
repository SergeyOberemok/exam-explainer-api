"""Run the ingest pipeline on ONE question and see what each step made of it.

The way to try a prompt or gate change on a real question before a backfill, or to redo
one question by hand.

- Default (a real run): starts a job for that one question exactly as
  `POST /examination/pipeline/backfill` would (`batch.run_simplification_job`, same code
  path, visible under `GET /examination/jobs/{job_id}`), so it UPDATES the question's
  records in the database: its objectives, story, decomposition (with its parts,
  entities), flow, resolution, play-out and game document (compose, which draws the icons
  from the entity catalog), as far as the
  chosen steps go. Without `--force` a step whose result is current is skipped
  (`only_missing`).
- `--dry-run`: calls the steps' compute functions only, feeding each step's result to the
  next in memory, and writes NOTHING. A step that is not run uses what is stored
  (`--stages flow` draws the flow of the stored decomposition). The objectives and story
  steps have no dry form: their stored records are used (a dry beat is written on the
  stored story's stage).

Usage:
  uv run python scripts/run_pipeline.py QUESTION_ID [DATABASE_URL]
      [--stages decompose,flow] [--mode full] [--model claude-sonnet-5-5]
      [--force] [--dry-run] [--show] [--mermaid] [--out FILE]

  --stages    comma-separated steps, run in the given order (default: those of --mode)
  --mode      a job mode (`stages.STAGES`), default "full"
  --force     a real run redoes every chosen step, current or not
  --show      print the question, its beat, decomposition, parts (with their roles),
              entities with their icons, the resolution, the strategies and the game card
  --mermaid   print the flows as Mermaid `flowchart TD`, to paste into any Mermaid viewer
  --out FILE  write everything as JSON

Limits: the API's job lock lives in the API process and does not cover this one; if a
job of the API touches the same question meanwhile, the conditional writes answer 409
and the step fails (run it again). Do not run it while `fastapi dev` reloads.
"""

import argparse
import asyncio
import json
import sys
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api.config import get_settings
from claude_exam.api.game.domain import answers_of, correct_indices
from claude_exam.api.ids import object_id_or_none
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.logging_config import configure_logging
from claude_exam.api.pipeline.flow import mermaid
from claude_exam.api.pipeline.highlights import contrast_of, occurs, texts_of
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.option_flows import as_flow
from claude_exam.api.pipeline.preview import Result, run_dry
from claude_exam.api.pipeline.service import PipelineService
from claude_exam.api.pipeline.stages import STAGES, stages_of
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.normalization import clean_plain, clean_question
from claude_exam.api.schemas.jobs import JobMode, JobStage


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question_id")
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--stages", default="")
    parser.add_argument("--mode", default="full", choices=list(STAGES))
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--mermaid", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    known = set(get_args(JobStage))
    args.stage_list = tuple(s.strip() for s in args.stages.split(",") if s.strip()) or stages_of(args.mode)
    unknown = [s for s in args.stage_list if s not in known]
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    args.object_id = object_id_or_none(args.question_id)
    if args.object_id is None:
        parser.error(f"not a question id: {args.question_id!r}")
    return args


# --- a dry run (claude_exam.api.pipeline.preview) or a real job ----------------------


async def dry_run(args, llm: InterrogationService, db, doc: dict) -> Result:
    records = await Stores.from_db(db).records.load(str(doc["_id"]))
    story = records.story
    result = Result.from_records(
        doc,
        records.decomposition,
        entity_catalog=records.entity_catalog,
        entity_links=records.entity_links,
        contrast=contrast_of(records.problems, records.title),
        case=records.case,
        explainer=records.explainer,
    )
    async for step in run_dry(
        llm, doc, result, story, args.stage_list, args.model, objectives_record=records.objectives
    ):
        print_step(step)
    if result.beat is None:
        result.beat = (story or {}).get("beat") or ""
    return result


async def real_run(args, llm: InterrogationService, db, doc: dict) -> Result:
    mode: JobMode = args.mode
    stores = Stores.from_db(db)
    pipeline = PipelineService(stores, JobRepository.from_db(db), llm, asyncio.Semaphore(1))
    print(f"  job ({'all chosen steps' if args.force else 'only what is missing'})")
    job = await pipeline.run_job_now(
        "run_pipeline.py", [doc["_id"]], args.model, mode, not args.force, args.stage_list
    )
    print(f"  job {job.id}: {job.status}")
    records = await stores.records.load(str(doc["_id"]))
    result = Result.from_records(
        doc,
        records.decomposition,
        records.game_question,
        records.entity_catalog,
        records.entity_links,
        contrast_of(records.problems, records.title),
    )
    result.beat = (records.story or {}).get("beat") or ""
    failed = {e.stage: e for e in job.errors}
    for stage in args.stage_list:
        error = failed.get(stage)
        step = (
            {"stage": stage, "status": f"failed {error.status_code}", "detail": error.detail}
            if error
            else {"stage": stage, "status": "ok or current"}
        )
        result.steps.append(step)
        print_step(step)
    print(f"  job {job.status}: succeeded {job.succeeded}, skipped {job.skipped}, failed {job.failed}")
    return result


# --- printing -------------------------------------------------------------------------


def print_step(step: dict) -> None:
    extra = ""
    if "tokens" in step:
        extra = f"  {step['tokens']} tokens  {step['seconds']}s"
    print(f"  {step['stage']:<15}{step['status']}{extra}")
    for warning in step.get("warnings") or ():
        print(f"      warning: {warning}")
    if step.get("detail"):
        print(f"      {step['detail'][:600]}")


def show(doc: dict, result: Result) -> None:
    correct = correct_indices(doc)
    prompt = doc.get("prompt") or {}
    print("\nORIGINAL")
    print("  " + " ".join(clean_question(prompt.get("question", "")).split()))
    for i, answer in enumerate(answers_of(doc)):
        print(f"  {'*' if i in correct else ' '}{chr(65 + i)}. {clean_plain(answer)}")
    if result.beat:
        print(f"\nBEAT (shown before the question)\n  {result.beat}")

    d = result.decomposition
    if d is not None:
        print("\nDECOMPOSITION")
        print(f"  intent: {d.question_intent.primary} - {d.question_intent.question_task}")
        print(f"  summary: {d.question_summary}")
        for e in d.entities:
            print(f"  {e.id:<4}{e.name} ({e.type}, {e.source_status})")
        for name, facts in (
            ("symptom", d.problem.symptoms),
            ("cause", d.problem.root_causes),
            ("consequence", d.problem.consequences),
            ("wanted", d.context.desired_state),
        ):
            for f in facts:
                print(f"  {name}: {f.text} [{f.source_status}]")
        for c in d.conditions:
            print(f"  condition {c.id}: {c.description} [{c.source_status}]")
        for o in d.answer_options:
            print(f"  option {chr(65 + o.index)}: {o.mechanism}")
        for a in d.ambiguities_and_unknowns:
            print(f"  open: {a}")

    if result.background is not None:
        print("\nBACKGROUND")
        for fact in result.background.facts:
            print(f"  {fact.text}  [{', '.join(fact.entity_ids)}]")
        if not result.background.facts:
            print("  (no facts)")

    if result.analogy is not None:
        print("\nANALOGY")
        print(f"  setup:  {result.analogy.setup}")
        for link in result.analogy.mapping:
            print(f"    {link.element} -> {link.entity_id}")
        if result.analogy_payoff:
            print(f"  payoff: {result.analogy_payoff}  (after answering)")

    if result.parts:
        print("\nPARTS")
        for part in result.parts:
            ids = f"  [{', '.join(part.entity_ids)}]" if part.entity_ids else ""
            print(f"  {part.role:<14}{part.text}{ids}")

    entities = result.drawn_entities(doc)
    if entities is not None:
        print(f"\nENTITIES (question icon: {entities.question_icon})")
        name = lambda e: f"{e.name}<{e.icon}>" + (f"#{e.ref}" if e.ref else "")  # noqa: E731
        print("  question: " + ", ".join(name(e) for e in entities.question))
        for i, answer in enumerate(entities.answers):
            print(f"  {chr(65 + i)} <{answer.icon}>: " + ", ".join(name(e) for e in answer.entities))

    if result.flow is not None:
        v = result.flow.visualization
        print(f"\nFLOW: {v.primary} (+{', '.join(v.secondary) or 'none'}) - {v.reason}")
    if result.option_flows is not None:
        print("\nANSWER STEPS (shown before answering)")
        for o in result.option_flows.options:
            print(f"  {chr(65 + o.index)}{' *' if o.index in correct else ''}  trigger: {o.trigger}")
            for node in o.nodes:
                print(f"      {node.id:<4}{node.type:<13}{node.label}")
            for edge in o.edges:
                label = f" [{edge.label}]" if edge.label else ""
                print(f"      {edge.source} -> {edge.target}{label}")
    if result.resolution is not None:
        r = result.resolution
        print("\nRESOLUTION")
        for requirement in r.answer_requirements:
            print(f"  needs: {requirement}")
        for o in r.options:
            gaps = f" gaps: {'; '.join(o.gaps)}" if o.gaps else ""
            print(f"  {chr(65 + o.index)} {o.verdict}: {o.reason}{gaps}")
            print(f"      {o.impact}: {o.consequence or '(no consequence)'}")
        print(f"  rule: {r.rule}")
    if result.playout is not None:
        print("\nSTRATEGIES (play-out)")
        for o in result.playout.options:
            print(f"  {chr(65 + o.index)}{' *' if o.index in correct else ''}")
            for beat in o.beats:
                print(f"      {beat.kind:<8}{beat.text}")
            print(f"      {'finding':<8}{o.finding}")
            print(f"      {'next':<8}{o.next_move}")
    if result.contrast:
        print("\nCONTRAST (problem hubs)")
        for line in result.contrast:
            print(f"  {line}")
    if result.highlights:
        print("\nHIGHLIGHTS (after answering)")
        texts = texts_of(doc, result.decomposition_record(doc))
        for phrase in result.highlights:
            where = [t.where for t in texts if occurs(t.text, phrase)]
            print(f"  {phrase!r}: {', '.join(where) or '(nowhere)'}")
    if result.game:
        card = result.game["public"]
        print("\nGAME CARD (compose)")
        for part in card["briefing"]:
            print(f"  {part['role']:<14}{part['text']}")
        print(f"  {'ask':<14}{card['ask']['text']}")
        names = {c["ref"]: f"{c['name']}<{c['icon']}>" for c in card["cast"]}
        for action in card.get("actions", []):
            who = f" (by {names.get(action['actor'], action['actor'])})" if action["actor"] else ""
            on = f" on {names.get(action['target'], action['target'])}" if action["target"] else ""
            print(f"  action {action['sequence']} <{action['icon']}> {action['name']}{who}{on}")
        for tool in card["tools"]:
            parts = ", ".join(names.get(r, r) for r in tool["components"])
            print(f"  tool {chr(65 + tool['index'])} <{tool['icon']}> {tool['label']}  [{parts}]")
        for outcome in result.game["key"]["outcomes"]:
            print(f"  outcome {chr(65 + outcome['index'])} {outcome['impact']}: {outcome['consequence']}")
    elif result.game_missing:
        print(f"\nGAME CARD: not composed, missing {', '.join(result.game_missing)}")


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    settings = get_settings()
    # Same setup as the API (`LOG_LEVEL`, `LOG_FORMAT`); the gate rejections and repair
    # notes of the steps are what to read first.
    configure_logging(settings.log_level, settings.log_format)
    mongo = AsyncMongoClient(args.database_url or settings.database_url)
    llm = build_llm(settings)
    try:
        db = mongo.get_default_database()
        doc = await Stores.from_db(db).examination.get(args.object_id)
        if doc is None:
            print(f"no question {args.question_id}")
            return 2
        how = "dry run, nothing is written" if args.dry_run else "real run, records are updated"
        print(f"{args.question_id} ({doc.get('section', '')}) - {how}; steps: {', '.join(args.stage_list)}")
        if args.dry_run:
            result = await dry_run(args, llm, db, doc)
        else:
            result = await real_run(args, llm, db, doc)

        if args.show:
            show(doc, result)
        if args.mermaid:
            answers = [clean_plain(a) for a in answers_of(doc)]
            if result.flow is not None:
                print("\nFLOW BEFORE ANSWERING (Mermaid)\n" + mermaid(result.flow, answers))
            if result.resolution is not None:
                print("\nRESOLVED FLOW (Mermaid)\n" + mermaid(result.resolution.flow))
            if result.option_flows is not None:
                for o in result.option_flows.options:
                    print(f"\nSTEPS OF ANSWER {chr(65 + o.index)} (Mermaid)\n" + mermaid(as_flow(o)))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                json.dump(result.as_json(doc), handle, ensure_ascii=False, indent=1, default=str)
            print(f"\nwritten to {args.out}")
        return 1 if any(s["status"].startswith("failed") for s in result.steps) else 0
    finally:
        await llm.aclose()
        await mongo.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
