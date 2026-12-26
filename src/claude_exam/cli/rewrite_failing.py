"""The improvement loop over single texts: those that fail their scores are written again with
the reasons, measured, and stored only when they score better and the grader still passes them."""

import asyncio
import logging
from typing import NamedTuple

from claude_exam.api.core.errors import ApiError
from claude_exam.api.llm.ask import repair_note
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import ChatReply, ChatRequest, ModelId
from claude_exam.api.pipeline.batch import run_step, with_retry
from claude_exam.api.pipeline.quality.judge import JUDGE_MODEL
from claude_exam.api.pipeline.quality.repair import is_better, reasons
from claude_exam.api.pipeline.quality.scores import failed_gates
from claude_exam.api.pipeline.quality.texts import Shown
from claude_exam.api.pipeline.schemas.quality import QualityScores
from claude_exam.api.pipeline.steps import explainer, grade, measure
from claude_exam.api.pipeline.stores import Stores

logger = logging.getLogger(__name__)

# A text that is no better after so many tries needs a person, or another prompt.
MAX_TRIES = 2


class Rewritten(NamedTuple):
    question_id: str
    before: dict
    # The measured record of the best new text, or of the last one when none is better
    # (None: no try gave one, see `error`).
    after: dict | None
    better: bool
    tokens: int
    error: str = ""


def _scores(quality: dict) -> QualityScores:
    return QualityScores(**quality["scores"])


class Failing(NamedTuple):
    docs: list[dict]
    # Texts that miss a limit but are not for this loop, as question id -> why.
    left_out: dict[str, str]


async def failing(stores: Stores, docs: list[dict]) -> Failing:
    """Those of `docs` whose current scores miss a limit."""
    found = Failing([], {})
    for doc in docs:
        question_id = str(doc["_id"])
        records = await stores.records.load(question_id)
        stored = records.quality
        if (
            not stored
            or stored["input_key"] != measure.input_key(doc, records)
            or not failed_gates(_scores(stored))
        ):
            continue
        if records.needs["conflicts"]:
            found.left_out[question_id] = "the documentation contradicts its key: for a person"
        elif grade.stored_texts(records.explainer, doc) is None:
            found.left_out[question_id] = "an old text: write it without --failing"
        else:
            found.docs.append(doc)
    return found


class _Calls:
    """The model as the loop asks it: a short outage repeats only the call it hit, and the
    tokens of every reply count, also those of the grader and of a refused text."""

    def __init__(self, llm: InterrogationService) -> None:
        self._llm = llm
        self.tokens = 0

    async def complete(self, request: ChatRequest) -> ChatReply:
        reply = await with_retry(lambda: self._llm.complete(request))
        self.tokens += reply.total_tokens
        return reply

    async def aclose(self) -> None:
        await self._llm.aclose()


async def rewrite_one(
    stores: Stores, llm: InterrogationService, doc: dict, model: ModelId, store: bool
) -> Rewritten:
    question_id = str(doc["_id"])
    records = await stores.records.load(question_id)
    before = records.quality
    case = explainer.current_case(doc, records.case)
    background = explainer.background_facts(doc, records.decomposition)
    calls = _Calls(llm)
    text, judged, graded, best, error = records.explainer, before, None, None, ""
    try:
        for _ in range(MAX_TRIES):
            unread = grade.faults(graded) if graded else []
            why = [*reasons(judged, before), *unread]
            if not why:
                # Without a reason the writer sends the same text again.
                break
            note = repair_note(explainer.reply_of(text).model_dump(), why)
            reply, meta, graded = await explainer.explainer_item(
                calls, doc, records.objectives, case, background, model, note=note
            )
            text = explainer.record_fields(doc, records.objectives, case, background, reply, meta, graded)
            shown = Shown(text["problem"], text["fact"])
            verdicts, judge_meta = await measure.measure_item(
                calls, doc, records.evidence, records.needs, shown, JUDGE_MODEL
            )
            judged = measure.record_fields(doc, records.evidence, records.needs, shown, verdicts, judge_meta)
            # The scores do not see a sentence that is hard to read; the grader does.
            readable = graded.passed or not (records.explainer.get("grade") or {}).get("passed")
            if readable and is_better(_scores(judged), _scores(before if best is None else best[1])):
                best = text, judged
            if best and not failed_gates(_scores(best[1])):
                break
    except ApiError as exc:
        error = str(exc.detail)
    if best is None:
        return Rewritten(question_id, before, None if error else judged, False, calls.tokens, error)
    if store:
        await stores.explainer.upsert(question_id, best[0])
        await stores.quality.upsert(question_id, best[1])
        # At once: a later run no longer picks a text that passes.
        try:
            await run_step("compose", llm, stores, doc, model)
        except ApiError as exc:
            error = f"stored, but not in the game document: {exc.detail}"
    return Rewritten(question_id, before, best[1], True, calls.tokens, error)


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
        question_id = str(doc["_id"])
        async with slots:
            try:
                done = await rewrite_one(stores, llm, doc, model, store)
            except Exception as exc:  # the other questions go on
                logger.exception("rewriting %s crashed", question_id)
                before = (await stores.records.load(question_id)).quality
                done = Rewritten(question_id, before, None, False, 0, f"{type(exc).__name__}: {exc}")
        after = failed_gates(_scores(done.after)) if done.after else "no new text"
        state = "better" if done.better else "kept as it was"
        error = f" ({done.error[:200]})" if done.error else ""
        print(
            f"  {done.question_id} {state}: {failed_gates(_scores(done.before))} -> {after}{error}",
            flush=True,
        )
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
        if r.after and r.error:
            lines += ["", f"- error: {r.error}"]
        if r.after and r.after is not r.before:
            lines += ["", *(f"- still: {why}" for why in reasons(r.after))]
        lines.append("")
    return "\n".join(lines)
