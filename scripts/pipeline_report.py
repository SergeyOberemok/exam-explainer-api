"""One page on the state of the ingest pipeline: what every stored question has, what
is missing or outdated, and what the game cannot serve.

The game (`/v2/game`) serves a question's composed document (`game_question`, the last
step, `compose.py`); a question that cannot be composed is listed with what it lacks.

Read-only. Run it after an import job (or any backfill) to see whether there is
anything left to do, and what kind of thing it is:
- a step that is missing or was written with an older prompt or catalog: run
  `POST /examination/pipeline/backfill`;
- a scenario paragraph no chapter claims, or a section without objectives: extend the
  catalog (`propose_scenarios.py`, `propose_objectives.py`), then run the backfill;
- a question that cannot be composed: the steps it lacks are run by the backfill;
- a pre-answer flow that may point at the correct answer (`flow.leak_warning`): look at
  it with `scripts/run_pipeline.py ID --stages flow --dry-run --mermaid` and redo it
  (`POST /examination/{id}/flow`) or tighten the flow prompt;
- a briefing that does not show a value the question states or an explicit condition
  (`briefing.briefing_warnings`, soft: never fails `--check`): look at it with
  `scripts/run_pipeline.py ID --stages briefing --dry-run --show`.

Usage: uv run python scripts/pipeline_report.py [DATABASE_URL] [--source FILE] [--check]
  --source FILE  only questions imported from this file
  --check        exit with status 1 when something needs work
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import sys
from collections import Counter

from pymongo import MongoClient

from claude_exam.api.catalogs.objectives import for_section, normalize_section
from claude_exam.api.catalogs.scenarios import unknown_paragraph
from claude_exam.api.content.question_view import key_free
from claude_exam.api.content.records import has_flow, matches
from claude_exam.api.content.schemas import BackgroundCheck, DecisionFlow, OptionFlows
from claude_exam.api.content.stored import read_analogy, read_background, read_decomposition
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url
from claude_exam.api.findings.repository import EntityCatalogRepository
from claude_exam.api.pipeline import keys as pipeline_keys
from claude_exam.api.pipeline import switches
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.stages import STAGES, stages_of
from claude_exam.api.pipeline.steps import compose
from claude_exam.api.pipeline.steps.background import background_warnings
from claude_exam.api.pipeline.steps.background_check import check_warnings
from claude_exam.api.pipeline.steps.briefing import briefing_warnings
from claude_exam.api.pipeline.steps.flow import leak_warning
from claude_exam.api.pipeline.steps.option_flows import option_flows_warnings
from claude_exam.api.questions import hold
from claude_exam.api.questions.domain import correct_indices, has_valid_key, is_playable


def stage_states(
    doc: dict,
    tags: dict | None,
    story: dict | None,
    decomposition: dict | None = None,
    game_question: dict | None = None,
    entity_catalog: dict | None = None,
    entity_links: list | None = None,
    problems: list | None = None,
    capability_map: dict | None = None,
    case: dict | None = None,
    explainer: dict | None = None,
) -> dict:
    """For each step of the full pipeline: "current", "outdated" or "missing", by the
    same rule as the job (`pipeline_keys.state`), on records already read (the entity
    catalog and the question's links too, which compose draws the icons from, and its
    case and explainer, which compose puts in the key)."""
    records = Records(
        objectives=tags,
        story=story,
        decomposition=decomposition,
        game_question=game_question,
        entity_catalog=entity_catalog,
        entity_links=entity_links,
        problems=problems,
        capability_map=capability_map,
        case=case,
        explainer=explainer,
    )
    return {stage: pipeline_keys.state(stage, doc, records) for stage in REPORTED}


REPORTED = STAGES["full"]


def load_entity_inputs(db) -> tuple[dict | None, dict[str, list]]:
    """The entity catalog and every question's entity links, as `QuestionRecords.load`
    reads them for one question (sync, for the report)."""
    catalog = db[collections.ENTITY_CATALOG].find_one({"key": EntityCatalogRepository.KEY})
    links = {
        r["question_id"]: r["entities"]
        for r in db[collections.QUESTION_FINDINGS].find({"entities": {"$exists": True}})
    }
    return catalog, links


def main() -> int:
    argv = sys.argv[1:]
    source = argv[argv.index("--source") + 1] if "--source" in argv else None
    skip = {argv.index("--source") + 1} if "--source" in argv else set()
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
    db = MongoClient(database_url(args[0] if args else None)).get_default_database()

    docs = list(db["examination"].find({"source": source} if source else {}))
    tags = {r["question_id"]: r for r in db["question_objectives"].find()}
    stories = {r["question_id"]: r for r in db["question_story"].find()}
    decompositions = {r["question_id"]: r for r in db["question_decomposition"].find()}
    games = {r["question_id"]: r for r in db["game_question"].find()}
    cases = {r["question_id"]: r for r in db[collections.CASE].find()}
    explainers = {r["question_id"]: r for r in db[collections.EXPLAINER].find()}
    catalog, links = load_entity_inputs(db)
    # What places a developer question in its chapter (the frame step): hubs and map.
    hubs: dict[str, list] = {}
    # In the vault's order, as `ProblemRepository.with_question` gives them to the job.
    for problem in db[collections.PROBLEMS].find().sort([("order", 1), ("key", 1)]):
        for qid in problem.get("question_ids") or []:
            hubs.setdefault(qid, []).append(problem)
    capability_map = db[collections.CAPABILITY_MAP].find_one({"key": "claude"})

    states = {stage: Counter() for stage in REPORTED}
    difficulty: Counter = Counter()
    sections: Counter = Counter()
    paragraphs: Counter = Counter()
    unplayable = 0
    held = 0
    # Playable, but without a game document (not served by /v2), by what is missing.
    uncomposed: Counter = Counter()
    not_composed = 0
    leaks: list[tuple[str, str]] = []
    telling: list[tuple[str, str]] = []
    unbriefed: list[tuple[str, str]] = []
    with_background = 0
    with_analogy = 0
    telling_background: list[tuple[str, str]] = []
    # Background facts the check (`background_check.py`) dropped, with its reason.
    dropped_background: list[tuple[str, str]] = []
    views: Counter = Counter()

    for doc in docs:
        question_id = str(doc["_id"])
        record = decompositions.get(question_id)
        question_states = stage_states(
            doc,
            tags.get(question_id),
            stories.get(question_id),
            record,
            games.get(question_id),
            catalog,
            links.get(question_id),
            hubs.get(question_id),
            capability_map,
            cases.get(question_id),
            explainers.get(question_id),
        )
        for stage, state in question_states.items():
            states[stage][state] += 1
        if matches(record, doc) and has_flow(record):
            try:
                flow = DecisionFlow.model_validate(record["flow"])
            except ValueError:
                flow = None
            if flow is not None:
                views[flow.visualization.primary] += 1
                warning = leak_warning(doc, flow)
                if warning:
                    leaks.append((question_id, warning))
        if matches(record, doc) and record.get("option_flows") and has_valid_key(doc):
            try:
                steps = OptionFlows.model_validate(record["option_flows"])
            except ValueError:
                steps = None
            if steps is not None:
                telling += [(question_id, w) for w in option_flows_warnings(steps, correct_indices(doc))]
        found = read_decomposition(record, doc)
        stored = read_background(record) if found is not None else None
        if found is not None and record.get("background_check"):
            try:
                check = BackgroundCheck.model_validate(record["background_check"])
            except ValueError:
                check = None
            if check is not None:
                dropped_background += [(question_id, w) for w in check_warnings(check)]
        if stored is not None and stored.facts:
            with_background += 1
            if has_valid_key(doc):
                telling_background += [
                    (question_id, w) for w in background_warnings(doc, stored, correct_indices(doc))
                ]
        # Read the setups of a backfill: no word check can tell a paraphrase of the fix.
        with_analogy += found is not None and read_analogy(record) is not None
        if found is not None:
            unbriefed += [(question_id, w) for w in briefing_warnings(found, key_free(doc))]
        held += hold.is_held(doc)
        unplayable += not is_playable(doc) and not hold.is_held(doc)
        # Composed whatever its number of answers; the game serves at most 4 of them.
        if has_valid_key(doc) and not hold.is_held(doc) and question_id not in games:
            not_composed += 1
            for part in compose.missing(doc, tags.get(question_id), stories.get(question_id), record):
                uncomposed[part] += 1
        if not for_section(doc.get("section") or ""):
            sections[normalize_section(doc.get("section")) or "(no section)"] += 1
        paragraph = unknown_paragraph(doc)
        if paragraph:
            paragraphs[" ".join(paragraph.split())[:70]] += 1
        difficulty[(tags.get(question_id) or {}).get("difficulty", 0)] += 1

    print(
        f"{len(docs)} questions"
        + (f" from {source}" if source else "")
        + f", {unplayable} the game cannot play"
        + (f", {held} held for manual processing (not played yet)" if held else "")
        + (f", {not_composed} without a game document (not served)" if not_composed else "")
        + "\n"
    )
    print(f"  {'step':<16}{'current':>9}{'outdated':>10}{'missing':>9}")
    for stage in REPORTED:
        c = states[stage]
        off = "   off (PIPELINE_DISABLED_STEPS)" if switches.is_disabled(stage) else ""
        print(f"  {stage:<16}{c['current']:>9}{c['outdated']:>10}{c['missing']:>9}{off}")
    print("\n  difficulty: " + ", ".join(f"{d or 'untagged'}: {difficulty[d]}" for d in (1, 2, 3, 0)))
    print(f"  questions with background facts: {with_background}")
    print(f"  questions with an analogy: {with_analogy}")
    print("  flow views: " + (", ".join(f"{v} {c}" for v, c in views.most_common()) or "(none)"))

    # A step switched off (`switches.DISABLED`) is never run, so it is no work to do.
    todo = sum(states[s]["outdated"] + states[s]["missing"] for s in stages_of("full"))
    print("\nNEEDS WORK")
    print(f"  game steps to run (POST /examination/pipeline/backfill): {todo}")
    for part, count in uncomposed.most_common():
        print(f"  not composed for the game, missing {part}: {count}")
    for name, count in sections.most_common():
        print(f"  section without objectives: {name!r} ({count} questions)")
    for name, count in paragraphs.most_common():
        print(f"  scenario no chapter claims: {name!r} ({count} questions)")
    print(f"  pre-answer flows that may point at the correct answer: {len(leaks)}")
    for question_id, warning in leaks:
        print(f"    {question_id}: {warning}")
    # For reading only: (never fails --check): redo one with
    # `POST /examination/{id}/option-flows`.
    print(f"  answer steps that may single out the correct answer: {len(telling)}")
    for question_id, warning in telling:
        print(f"    {question_id}: {warning}")
    # For reading only: redo one with `POST /examination/{id}/background`.
    print(f"  background facts the check dropped: {len(dropped_background)}")
    for question_id, warning in dropped_background:
        print(f"    {question_id}: {warning}")
    print(f"  backgrounds that may point at the correct answer: {len(telling_background)}")
    for question_id, warning in telling_background:
        print(f"    {question_id}: {warning}")
    shown = 20
    print(
        f"  briefings that leave out a stated value or condition: "
        f"{len({q for q, _ in unbriefed})} questions, {len(unbriefed)} warnings"
    )
    for question_id, warning in unbriefed[:shown]:
        print(f"    {question_id}: {warning}")
    if len(unbriefed) > shown:
        print(f"    ... and {len(unbriefed) - shown} more")

    needs_work = bool(todo or sections or paragraphs or leaks)
    return 1 if needs_work and "--check" in argv else 0


if __name__ == "__main__":
    sys.exit(main())
