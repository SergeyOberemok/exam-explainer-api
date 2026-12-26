"""The improvement loop over single texts: those that fail their scores are written again with
the reasons, measured, and stored only when they score better and the grader still passes them."""

import asyncio
from typing import NamedTuple

from claude_exam.api.core.errors import ApiError
from claude_exam.api.llm.ask import repair_note
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ModelId
from claude_exam.api.pipeline.quality.judge import JUDGE_MODEL
from claude_exam.api.pipeline.quality.repair import is_better, reasons
from claude_exam.api.pipeline.quality.scores import failed_gates
from claude_exam.api.pipeline.quality.texts import Shown
from claude_exam.api.pipeline.schemas.quality import QualityScores
from claude_exam.api.pipeline.steps import explainer, grade, measure
from claude_exam.api.pipeline.stores import Stores

# A text that is no better after so many tries needs a person, or another prompt.
MAX_TRIES = 2


class Rewritten(NamedTuple):
    question_id: str
    before: dict
    # The measured record of the best new text (None: every try failed, see `error`).
    after: dict | None
    better: bool
    tokens: int
    error: str = ""


def _scores(quality: dict) -> QualityScores:
    return QualityScores(**quality["scores"])


async def failing(stores: Stores, docs: list[dict]) -> list[dict]:
    """Those of `docs` whose current scores miss a limit."""
    found = []
    for doc in docs:
        records = await stores.records.load(str(doc["_id"]))
        stored = records.quality
        if (
            stored
            and stored["input_key"] == measure.input_key(doc, records)
            and failed_gates(_scores(stored))
        ):
            found.append(doc)
    return found


async def rewrite_one(
    stores: Stores, llm: InterrogationService, doc: dict, model: ModelId, store: bool
) -> Rewritten:
    question_id = str(doc["_id"])
    records = await stores.records.load(question_id)
    before = records.quality
    case = explainer.current_case(doc, records.case)
    background = explainer.background_facts(doc, records.decomposition)
    text, judged, graded, best, tokens = records.explainer, before, None, None, 0
    try:
        for _ in range(MAX_TRIES):
            unread = grade.faults(graded) if graded else []
            note = repair_note(explainer.reply_of(text).model_dump(), [*reasons(judged), *unread])
            reply, meta, graded = await explainer.explainer_item(
                llm, doc, records.objectives, case, background, model, note=note
            )
            text = explainer.record_fields(doc, records.objectives, case, background, reply, meta, graded)
            shown = Shown(text["problem"], text["fact"])
            verdicts, judge_meta = await measure.measure_item(
                llm, doc, records.evidence, records.needs, shown, JUDGE_MODEL
            )
            judged = measure.record_fields(doc, records.evidence, records.needs, shown, verdicts, judge_meta)
            tokens += meta.total_tokens + judge_meta.total_tokens
            # The scores do not see a sentence that is hard to read; the grader does.
            readable = graded.passed or not (records.explainer.get("grade") or {}).get("passed")
            if readable and is_better(_scores(judged), _scores(before if best is None else best[1])):
                best = text, judged
            if best and not failed_gates(_scores(best[1])):
                break
    except ApiError as exc:
        if best is None:
            return Rewritten(question_id, before, None, False, tokens, str(exc.detail))
    if best is None:
        return Rewritten(question_id, before, judged, False, tokens)
    if store:
        await stores.explainer.upsert(question_id, best[0])
        await stores.quality.upsert(question_id, best[1])
    return Rewritten(question_id, before, best[1], True, tokens)


async def rewrite_failing(
    stores: Stores,
    llm: InterrogationService,
    docs: list[dict],
    model: ModelId,
    concurrency: int,
    store: bool = True,
) -> list[Rewritten]:
    slots = asyncio.Semaphore(concurrency)

    async def one(doc: dict) -> Rewritten:
        async with slots:
            done = await rewrite_one(stores, llm, doc, model, store)
        after = failed_gates(_scores(done.after)) if done.after else done.error[:200]
        state = "better" if done.better else "kept as it was"
        print(f"  {done.question_id} {state}: {failed_gates(_scores(done.before))} -> {after}", flush=True)
        return done

    return await asyncio.gather(*(one(d) for d in docs))


def as_markdown(done: list[Rewritten]) -> str:
    """Each text before and after, for a review."""
    lines = []
    for r in done:
        lines += [f"### `{r.question_id}` {'stored' if r.better else 'not better, old text kept'}", ""]
        lines += [f"- failed for: {why}" for why in reasons(r.before)]
        for title, record in (("Before", r.before), ("After", r.after)):
            if record is None:
                lines += ["", f"**{title}:** {r.error}"]
                continue
            failed = ", ".join(failed_gates(_scores(record))) or "passes"
            lines += ["", f"**{title}** ({failed})", "", record["problem"], "", record["fact"]]
        if r.after and r.after is not r.before:
            lines += ["", *(f"- still: {why}" for why in reasons(r.after))]
        lines.append("")
    return "\n".join(lines)
