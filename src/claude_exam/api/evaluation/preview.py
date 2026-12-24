"""A dry run of the ingest pipeline on ONE question: the steps' compute functions are
chained in memory, each step's result feeding the next, and NOTHING is written.

Used by `scripts/run_pipeline.py --dry-run` and the prompt evaluation page
(`evaluation/router.py`). A step that is not run uses what is stored (`stages=("flow",)`
draws the flow of the stored decomposition). The objectives step has no dry form: its stored record is used.
A dry decomposition clears what is built on it, as storing it would: the `entities` step
builds the entities and the `briefing` step the briefing (no model call either), with the
background and analogy a dry `background` / `analogy` step wrote (else the stored ones).
A dry `analogy_payoff` finishes this run's (or the stored) analogy. The entities are shown
with the icons the game draws for them (`Result.drawn_entities`: the entity catalog and
the question's links, `content/entity_catalog.py`), and a dry compose draws with the same.
"""

import time
from collections.abc import AsyncIterator, Sequence

from claude_exam.api.catalogs.scenarios import scenario_of, split_scenario, stem_of
from claude_exam.api.content.records import story_of
from claude_exam.api.core.errors import ApiError
from claude_exam.api.core.text import squash
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.pipeline.draft import Draft, DryCall, plain
from claude_exam.api.pipeline.schemas.jobs import JobStage
from claude_exam.api.pipeline.stages import STAGES
from claude_exam.api.pipeline.step_table import STEPS
from claude_exam.api.questions.domain import answers_of, correct_indices
from claude_exam.api.questions.normalization import clean_plain, clean_question

# The steps with a dry form, in the order of the full job. The objectives have
# none: their stored record is used.
DRY_STAGES: tuple[JobStage, ...] = tuple(s for s in STAGES["full"] if STEPS[s].dry is not None)


async def run_dry(
    llm: InterrogationService,
    doc: dict,
    result: Draft,
    story_record: dict | None,
    stages: Sequence[str],
    model: str,
    objectives_record: dict | None = None,
) -> AsyncIterator[dict]:
    """Runs `stages` in order on `result` (the stored records, `Draft.from_records`) and
    yields one step dict per stage: `stage`, `status` ("ok", "failed <code>" or
    "skipped ..."), `tokens`, `seconds`, `warnings` and, on a failure, `detail`. A failed
    step does not stop the run; the steps that need its result fail with 409."""
    story = story_of(doc, story_record)
    for stage in stages:
        if stage not in DRY_STAGES:
            step = {
                "stage": stage,
                "status": "skipped (no dry form; the stored record is used)",
                "warnings": [],
            }
            result.steps.append(step)
            yield step
            continue
        started = time.monotonic()
        warnings: list[str] = []
        call = DryCall(llm, doc, result, story, story_record, objectives_record, model, warnings)
        try:
            meta = await STEPS[stage].dry(call)
            step = {
                "stage": stage,
                "status": "ok",
                "tokens": meta.total_tokens if meta else 0,
                "attempts": meta.attempts if meta else 0,
            }
        except ApiError as exc:
            step = {"stage": stage, "status": f"failed {exc.status_code}", "detail": str(exc.detail)}
        step["seconds"] = round(time.monotonic() - started, 1)
        step["warnings"] = warnings
        result.steps.append(step)
        yield step


def original_view(doc: dict, story_record: dict | None, objectives_record: dict | None) -> dict:
    """The original question as the evaluation page shows it, with its answer key."""
    prompt = doc.get("prompt") or {}
    correct = set(correct_indices(doc))
    chapter = scenario_of(doc)
    feedbacks = prompt.get("feedbacks") or []
    return {
        "id": str(doc["_id"]),
        "section": doc.get("section", ""),
        "assessment_type": doc.get("assessment_type", ""),
        "source": doc.get("source", ""),
        "chapter": chapter.title if chapter else "",
        "scenario": squash(clean_question(split_scenario(prompt.get("question"))[0])),
        "stem": squash(clean_question(stem_of(doc))),
        "question": squash(clean_question(prompt.get("question", ""))),
        "answers": [
            {
                "index": i,
                "text": clean_plain(answer),
                "correct": i in correct,
                "feedback": clean_plain(feedbacks[i]) if i < len(feedbacks) else "",
            }
            for i, answer in enumerate(answers_of(doc))
        ],
        "explanation": clean_plain(prompt.get("explanation", "")),
        "story": _record(story_record),
        "objectives": _record(objectives_record),
    }


def _record(record: dict | None) -> dict | None:
    if not record:
        return None
    return plain({k: v for k, v in record.items() if k not in ("_id", "ica")})
