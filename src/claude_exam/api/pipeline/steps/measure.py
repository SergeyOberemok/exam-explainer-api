"""The judge of the two texts read before answering (one model call, sees the key): it takes
them apart into claims and says of each what the sources say. The scores, the limits and the
places to repair come from code (`quality/scores.py`).

It judges what the player sees (`shown_texts`): the explainer's `problem` and `fact`, and for an
explainer from before `problem` existed the case's `cause`. So old and new texts get the same
numbers. The needed facts, parts and names it holds them against were written without seeing
the texts (`needs.py`).

Gate (`measure_errors`): every sentence of the texts has a claim, so none is passed over; every
quote stands in the text or source it names, so no verdict rests on an invented one; a claim of
`problem` is supported by the question only; each needed fact and part has one verdict.

A judge of the writer's own model tends to like what it would have written, so the script asks
another one (`quality.judge.JUDGE_MODEL`).
"""

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.source import source_parts
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.quality import names, scores
from claude_exam.api.pipeline.quality.judge import require_judge
from claude_exam.api.pipeline.quality.sources import (
    FROM_QUESTION,
    Source,
    cite_error,
    is_from,
    sentences,
    sources_block,
    sources_of,
    words,
)
from claude_exam.api.pipeline.quality.texts import Shown, shown_texts
from claude_exam.api.pipeline.schemas.quality import (
    CitedSource,
    JudgedClaim,
    JudgedNeed,
    JudgedPart,
    KeptBackReply,
    MeasureReply,
    QuestionQuality,
    ToldReply,
)
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.pipeline.steps.needs import documented, question_with_key
from claude_exam.api.pipeline.steps.needs import is_current as needs_are_current

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"

_SYSTEM = """\
You check two short texts a learner reads BEFORE answering a multiple-choice question of an \
exam about Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt engineering, tool \
use and agent design. You did not write them. You see the question with its key, numbered \
SOURCES, the NEEDED FACTS and the PARTS of the situation. You give no score: you say what \
stands where.

"claims": take PROBLEM (field "problem") and FACT (field "fact") apart into claims, in order. \
A claim is one statement that can be true or false alone.
- Every sentence and every list line gives at least one claim. "A does X and Y" is two claims. \
"X, so Y" and "Y because X" are the claims X, Y and "X is the reason for Y": a true X and a \
true Y do not make the reason true.
- "quote": the consecutive words of the text that make the claim, copied exactly. "text": the \
claim as a full sentence that is clear alone.
- "verdict":
  - "supported": a source says it, in whatever words. A simpler wording is fine as long as it \
stays true.
  - "contradicted": a source says otherwise; or it holds only under a condition the text \
leaves out and an option turns on; or it is wrong for the model the question names; or it \
names a false reason.
  - "not_found": no source says it or the opposite. Do not use your own knowledge to support a \
claim about Claude or its products.
  - "general": everyday or general computing knowledge that is true and says nothing about \
Claude, an Anthropic product or how language models behave ("a commit is a saved set of \
changes"). Never for a claim about a setting, tool, model or product.
- "source" and "source_quote": for "supported" and "contradicted" the id of the source that \
decides it and consecutive words copied exactly from it. For the others "" and "". For FACT \
the documentation (C, D) comes first, then F and X. For PROBLEM a supporting source is Q, F or \
X: it tells this team's situation. The options are proposals and no source.
- "reason": "" for "supported" and "general", else what is wrong or not found, at most 25 words.

"needs": one item per NEEDED FACT, by its id, in order. "told" is true when PROBLEM or FACT \
gives the reader the point of this fact, in whatever words and in less detail: after reading, \
they can judge the option that relies on it as well as with the fact itself. Naming the thing \
without saying what it does is not telling it. "quote": the words that tell it, copied exactly \
from the text, "" when not told.

"parts": the same for each PART, judged on PROBLEM only: told when its main point is there. \
A part may also carry a name, a number, a setting or a second detail; a text without those \
still tells it: "their nightly job deleted a folder" tells "A CI job in print mode with checks \
skipped deleted a directory". The goal is told only when it says what the people want.

"kept_back": "passes" is false when PROBLEM or FACT gives the answer away: it names the correct \
option as the thing to do, tells the reader what to do ("Use ...", "Check ...", "... go in the \
system prompt", "start with ..."), judges an option, or states the very diagnosis or \
explanation the question asks for. Saying what a setting does is allowed, even when a careful \
reader can work out the answer from it. "quote": the words that give it away, copied exactly, \
and "reason", at most 25 words; both "" when it passes.

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, no markdown fences, \
no prose:
{{SKELETON}}\
"""


def messages(doc: dict, evidence: dict | None, needs: dict, shown: Shown) -> tuple[str, str]:
    system = _SYSTEM.replace("{{SKELETON}}", schema_skeleton(MeasureReply))
    facts = "\n".join(f"[{n['id']}] {n['text']}" for n in needs["needs"])
    parts = "\n".join(f"[{p['id']}] {p['kind']}: {p['text']}" for p in needs["parts"])
    return system, "\n\n".join(
        [
            question_with_key(doc),
            sources_block(sources_of(doc, evidence)),
            f"NEEDED FACTS\n{facts}",
            f"PARTS\n{parts}",
            f"PROBLEM:\n{shown.problem}",
            f"FACT:\n{shown.fact}",
        ]
    )


def key_of(doc: dict, evidence: dict | None, needs: dict, shown: Shown) -> str:
    return step_key(CODE_VERSION, *messages(doc, evidence, needs, shown))


def _told_errors(what: str, given: list[ToldReply], wanted: list[dict], texts: list[str]) -> list[str]:
    if [t.id for t in given] != [w["id"] for w in wanted]:
        return [
            f"give exactly one item of {what} per id, in this order: {', '.join(w['id'] for w in wanted)}"
        ]
    return [
        f"{what} {t.id}: {t.quote!r} does not stand in the text: copy its words exactly"
        for t in given
        if t.told and not _in_a_text(t.quote, texts)
    ]


def _in_a_text(quote: str, texts: list[str]) -> bool:
    return bool(words(quote).strip()) and any(words(quote) in words(t) for t in texts)


def _claim_errors(n: int, claim: JudgedClaim, shown: Shown, by_id: dict[str, Source]) -> list[str]:
    where = f"claim {n}"
    errors = []
    if not _in_a_text(claim.quote, [getattr(shown, claim.field)]):
        errors.append(
            f"{where}: {claim.quote!r} does not stand in {claim.field.upper()}: copy its words exactly"
        )
    if claim.verdict in ("supported", "contradicted"):
        if error := cite_error(claim.source, claim.source_quote, by_id):
            errors.append(f"{where}: {error}")
        elif (
            claim.verdict == "supported"
            and claim.field == "problem"
            and not is_from(claim.source, FROM_QUESTION)
        ):
            errors.append(f"{where}: only the question (Q, F, X) supports a claim of PROBLEM")
    elif claim.source or claim.source_quote:
        errors.append(f"{where} is {claim.verdict}, so it has no source")
    if claim.verdict in ("contradicted", "not_found") and not claim.reason.strip():
        errors.append(f"{where} is {claim.verdict} without a reason")
    if claim.verdict == "general" and ("claude" in words(claim.text).split() or names.names_in(claim.text)):
        errors.append(f"{where} is about a product or setting, so it is not general")
    return errors


def measure_errors(sources: list[Source], needs: dict, shown: Shown, parsed: dict) -> list[str]:
    """The gate, as sentences the model can act on."""
    reply, errors = parsed_model(MeasureReply, parsed)
    if reply is None:
        return errors
    by_id = {s.id: s for s in sources}
    for n, claim in enumerate(reply.claims, start=1):
        errors += _claim_errors(n, claim, shown, by_id)
    for field, text in shown._asdict().items():
        quotes = [words(c.quote) for c in reply.claims if c.field == field and words(c.quote).strip()]
        errors += [
            f"no claim is taken from {field.upper()}: {s!r}"
            for s in sentences(text)
            if not any(q in words(s) or words(s) in q for q in quotes)
        ]
    errors += _told_errors("needs", reply.needs, needs["needs"], list(shown))
    errors += _told_errors("parts", reply.parts, needs["parts"], [shown.problem])
    if not reply.kept_back.passes and not _in_a_text(reply.kept_back.quote, list(shown)):
        errors.append("kept_back fails without a quote that stands in the texts")
    return errors


async def measure_item(
    llm: InterrogationService,
    doc: dict,
    evidence: dict | None,
    needs: dict,
    shown: Shown,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[MeasureReply, CallMeta]:
    sources = sources_of(doc, evidence)
    return await ask_step(
        llm,
        doc,
        messages(doc, evidence, needs, shown),
        MeasureReply,
        model_id,
        max_tokens,
        what="measure",
        errors=lambda parsed: measure_errors(sources, needs, shown, parsed),
    )


def _scored(
    doc: dict,
    sources: list[Source],
    needs: dict,
    shown: Shown,
    claims: list[JudgedClaim],
    judged_needs: list[JudgedNeed],
    parts: list[JudgedPart],
    kept_back: KeptBackReply,
) -> dict:
    """The part of the record code computes from the verdicts."""
    _paragraph, _stem, answers = source_parts(doc)
    compared = names.compare(needs["names"], list(shown), sources, answers)
    given_away = "" if kept_back.passes else kept_back.quote
    return {
        "scores": scores.score(claims, judged_needs, parts, compared, kept_back.passes).model_dump(),
        "faults": [f.model_dump() for f in scores.faults(claims, judged_needs, parts, compared, given_away)],
    }


def rescored(doc: dict, records) -> dict | None:
    """The stored scores computed again from the stored verdicts, after the name check or a
    formula changed (None: there are none, or they are outdated). Asks no model."""
    stored = records.quality
    if stored is None or stored["input_key"] != input_key(doc, records):
        return None
    return _scored(
        doc,
        sources_of(doc, records.evidence),
        records.needs,
        Shown(stored["problem"], stored["fact"]),
        [JudgedClaim(**c) for c in stored["claims"]],
        [JudgedNeed(**n) for n in stored["needs"]],
        [JudgedPart(**p) for p in stored["parts"]],
        KeptBackReply(**stored["kept_back"]),
    )


def record_fields(
    doc: dict, evidence: dict | None, needs: dict, shown: Shown, reply: MeasureReply, meta: CallMeta
) -> dict:
    """What `question_quality` holds: the verdicts with their sources, and the scores."""
    sources = sources_of(doc, evidence)
    told = {t.id: t for t in [*reply.needs, *reply.parts]}
    claims = [JudgedClaim(**c.model_dump()) for c in reply.claims]
    judged_needs = [
        JudgedNeed(
            id=n["id"],
            text=n["text"],
            vital=n["vital"],
            documented=documented(n),
            told=told[n["id"]].told,
            quote=told[n["id"]].quote,
        )
        for n in needs["needs"]
    ]
    parts = [
        JudgedPart(
            id=p["id"], kind=p["kind"], text=p["text"], told=told[p["id"]].told, quote=told[p["id"]].quote
        )
        for p in needs["parts"]
    ]
    used = {c.source for c in claims if c.source}
    used |= {c["source"] for n in needs["needs"] for c in n["cites"]}
    passages = [s for s in sources if s.kind == "documentation"]
    return {
        "text_hash": text_hash(doc),
        **shown._asdict(),
        "claims": [c.model_dump() for c in claims],
        "needs": [n.model_dump() for n in judged_needs],
        "parts": [p.model_dump() for p in parts],
        "kept_back": reply.kept_back.model_dump(),
        **_scored(doc, sources, needs, shown, claims, judged_needs, parts, reply.kept_back),
        "sources": [CitedSource(**s._asdict()).model_dump() for s in sources if s.id in used],
        "evidence_precision": scores.ratio(sum(s.id in used for s in passages), len(passages), 0.0)
        if passages
        else None,
        "input_key": key_of(doc, evidence, needs, shown),
        "ica": meta.model_dump(),
    }


def input_key(doc: dict, records) -> str | None:
    """The key the scores would have today (None: no texts, or no current needed facts)."""
    shown = shown_texts(doc, records.case, records.explainer)
    if shown is None or not needs_are_current(doc, records.needs, records.evidence):
        return None
    return key_or_none(lambda: key_of(doc, records.evidence, records.needs, shown))


async def _run_measure(call: StepCall) -> QuestionQuality:
    require_judge(call.model_id)
    records = await call.stores.records.load(call.question_id)
    shown = shown_texts(call.doc, records.case, records.explainer)
    if shown is None:
        raise MissingInput("question has no current explainer to measure")
    if not needs_are_current(call.doc, records.needs, records.evidence):
        raise MissingInput("question has no current needed facts")
    reply, meta = await measure_item(
        call.llm, call.doc, records.evidence, records.needs, shown, call.model_id, call.max_tokens
    )
    fields = record_fields(call.doc, records.evidence, records.needs, shown, reply, meta)
    return QuestionQuality(**await call.stores.quality.upsert(call.question_id, fields))


STEP = Step(
    "measure",
    "quality",
    "input_key",
    result=lambda r: r.quality,
    expected=input_key,
    run=_run_measure,
    needs="needs",
    optional=True,
)
