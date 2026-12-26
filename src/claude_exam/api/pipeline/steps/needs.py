"""What a reader must be told before they can judge a question's options (one model call, sees
the key): the yardstick `measure.py` holds the texts against.

It is written from the question and its sources only, never from our texts: a list made while
reading a text would leave out what the text leaves out. Three things:

- `needs`: how the thing behaves by default and what each option relies on, one fact each,
  with the sources that say so. A `vital` one decides between options;
- `parts`: what "What is going on" has to tell: what they have, the trouble, the goal and
  each condition that must hold;
- `names`: the settings, commands, files and models the options rely on, as written there.

It also reports a documentation source that contradicts the key; such a question is left
alone and shown to a person. The share of needed facts the documentation supports
(`evidence_recall`) says how well the passages were chosen (`rag/docs.py`).

Gate (`needs_errors`): every quote stands in the source it names (`quality/sources.py`), every
option is covered, every name stands in an option.
"""

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.content.records import matches
from claude_exam.api.content.source import source_parts
from claude_exam.api.core.errors import MissingInput
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.service import InterrogationService
from claude_exam.api.llm.types import CallMeta, ModelId
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.api.pipeline.model_step import ask_step, parsed_model
from claude_exam.api.pipeline.quality.judge import require_judge
from claude_exam.api.pipeline.quality.scores import ratio
from claude_exam.api.pipeline.quality.sources import (
    DOCUMENTATION,
    Source,
    cite_error,
    is_from,
    sources_block,
    sources_of,
    words,
)
from claude_exam.api.pipeline.schemas.quality import Need, NeedsReply, Part, QuestionNeeds
from claude_exam.api.pipeline.step import Step, StepCall
from claude_exam.api.pipeline.step_key import key_or_none, step_key
from claude_exam.api.questions.domain import correct_indices, letter

# Bump when the gate or the parsing changes what is stored from the same reply.
CODE_VERSION = "1"
MAX_NEEDS = 6
MAX_PARTS = 5
MAX_WORDS = 22
MAX_PART_WORDS = 14
# What the gate accepts: a line a few words too long is not worth a second call.
MOST_WORDS = 28
MOST_PART_WORDS = 18

_SYSTEM = """\
You prepare the check of two short texts a learner reads before answering a multiple-choice \
question of an exam about Claude Code, the Claude Agent SDK, the Claude API, MCP, prompt \
engineering, tool use and agent design. You have not seen the texts. You write down what they \
must tell, from the question, its key and the numbered SOURCES.

"needs": the facts a reader must know to judge the options, at most {{MAX_NEEDS}}, each one \
plain statement of at most {{MAX_WORDS}} words about how a thing works or what it leads to.
- First how the feature works by default, then what each option relies on, also the wrong \
ones: what the setting, command, file or way of working DOES, or what it does not do when \
the option counts on it.
- The texts may not give the answer away, so neither may a fact: no verdict or advice ("is the \
right choice", "should be used", "the documentation recommends"), no comparison of the options \
("works better than", "gave little gain", "does not fix it"), no conclusion of what an option \
leads to in this case. Say what the thing does and leave the conclusion to the learner: not \
"a declining default branch discards the agent's decision" but "a default branch runs when no \
value matches".
- Nothing about this team: a fact that holds outside this question.
- Leave out general reasoning any reader can do alone, and what everybody working with software knows.
- The smallest fact that is enough: one point, without the exceptions, exit codes, side \
effects and further options the sources also mention. Not "SIGTERM ends the process, kills \
Bash commands, runs SessionEnd hooks and exits with 143" but "SIGTERM leaves the turn \
unfinished". The learner reads about 75 words in all, so list only what they cannot do without.
- Leave out what decides nothing. Two options that rely on the same fact share it.
- "vital": true only when an option cannot be judged right or wrong without this fact. Usually \
one to three facts are vital.
- "options": the letters of the options it helps to judge. Every option needs at least one fact.
- "cites": one or two sources that say it, each with a "quote" of consecutive words copied \
exactly from that source. Take a documentation source (C or D) whenever one says it, and only \
otherwise F or X. A source on the same topic that does not say it is no cite.

"parts": what a short telling of the situation must contain, one of each kind that exists, at \
most {{MAX_PARTS}} in all, each one point in at most {{MAX_PART_WORDS}} words:
Tell only the core, as you would to a colleague: no company names, tool names or numbers that \
change nothing.
- "have": what the people have or do, without how it is set up;
- "trouble": what goes wrong, or what they cannot do. Leave it out when nothing is wrong;
- "goal": what they want in the end;
- "condition": a requirement or limit the QUESTION itself states and that rules out an option. \
Not one that follows from the goal or that only the feedback mentions. None when there is none.
The trouble is what the people see. The hidden cause is no part when the question asks for it.

"names": the exact names of settings, parameters, commands, files, tools and models that the \
OPTIONS name, copied as they write them ("fork_session", "--bare", \
"CLAUDE.md", "temperature"). Only names a product defines, so a reader can look them up: \
not what this team named itself (its own tools, files or fields), not a product or API as a \
whole ("Claude Code", "Messages API"), and not general words for \
methods ("prompt caching", "a second model"). [] when the options name none.

"conflicts": only a documentation source (C or D) that says the marked key is wrong, with its \
quote. A source that is merely newer or says more is no conflict. Almost always [].

OUTPUT FORMAT - respond with ONLY one JSON object of exactly this shape, no markdown fences, \
no prose:
{{SKELETON}}\
"""


def question_with_key(doc: dict) -> str:
    """The question and its answers with the key; feedback and explanation are SOURCES."""
    paragraph, stem, answers = source_parts(doc)
    correct = set(correct_indices(doc))
    if not answers or not correct:
        raise NotProcessable("question has no answers or no valid key")
    lines = "\n".join(
        f"  {letter(i)}. {a}{'  [CORRECT]' if i in correct else ''}" for i, a in enumerate(answers)
    )
    scenario = f"SCENARIO:\n{paragraph}\n\n" if paragraph else ""
    return f"{scenario}QUESTION:\n{stem}\n\nOPTIONS (proposals, no source of truth):\n{lines}"


def messages(doc: dict, evidence: dict | None) -> tuple[str, str]:
    system = (
        _SYSTEM.replace("{{MAX_NEEDS}}", str(MAX_NEEDS))
        .replace("{{MAX_PARTS}}", str(MAX_PARTS))
        .replace("{{MAX_WORDS}}", str(MAX_WORDS))
        .replace("{{MAX_PART_WORDS}}", str(MAX_PART_WORDS))
        .replace("{{SKELETON}}", schema_skeleton(NeedsReply))
    )
    return system, f"{question_with_key(doc)}\n\n{sources_block(sources_of(doc, evidence))}"


def input_key(doc: dict, evidence: dict | None) -> str | None:
    """The input key of the needed facts (None before the question's passages were chosen)."""
    if not matches(evidence, doc):
        return None
    return key_or_none(lambda: step_key(CODE_VERSION, *messages(doc, evidence)))


def is_current(doc: dict, needs: dict | None, evidence: dict | None) -> bool:
    """Whether the needed facts were written from today's sources: their cites and what they
    ask for belong to those."""
    return needs is not None and needs.get("input_key") == input_key(doc, evidence) is not None


def needs_errors(doc: dict, sources: list[Source], parsed: dict) -> list[str]:
    """The gate, as sentences the model can act on."""
    reply, errors = parsed_model(NeedsReply, parsed)
    if reply is None:
        return errors
    _paragraph, _stem, answers = source_parts(doc)
    by_id = {s.id: s for s in sources}
    letters = [letter(i) for i in range(len(answers))]
    if not 1 <= len(reply.needs) <= MAX_NEEDS:
        errors.append(f"1 to {MAX_NEEDS} needs, got {len(reply.needs)}")
    if len(reply.parts) > MAX_PARTS:
        errors.append(f"at most {MAX_PARTS} parts, got {len(reply.parts)}")
    kinds = [p.kind for p in reply.parts]
    errors += [f"parts needs one {k!r}" for k in ("have", "goal") if kinds.count(k) != 1]
    if kinds.count("trouble") > 1:
        errors.append("parts has more than one 'trouble'")
    for n, need in enumerate(reply.needs, start=1):
        if not need.cites:
            errors.append(f"need {n} cites no source")
        errors += [f"need {n}: {e}" for c in need.cites if (e := cite_error(c.source, c.quote, by_id))]
        if (count := len(need.text.split())) > MOST_WORDS:
            errors.append(f"need {n} has {count} words, at most {MAX_WORDS}")
        if unknown := [o for o in need.options if o not in letters]:
            errors.append(f"need {n}: there is no option {', '.join(unknown)}")
    errors += [
        f"part {n} has {len(part.text.split())} words, at most {MAX_PART_WORDS}: keep one point"
        for n, part in enumerate(reply.parts, start=1)
        if len(part.text.split()) > MOST_PART_WORDS
    ]
    if bare := [x for x in letters if not any(x in n.options for n in reply.needs)]:
        errors.append(f"no need helps to judge option {', '.join(bare)}")
    if reply.needs and not any(n.vital for n in reply.needs):
        errors.append("no need is vital: mark the ones that decide between the options")
    offered = words("\n".join(answers))
    errors += [
        f"name {name!r} stands in no option"
        for name in reply.names
        if not words(name).strip() or words(name) not in offered
    ]
    for c in reply.conflicts:
        if error := cite_error(c.source, c.quote, by_id):
            errors.append(f"conflict: {error}")
        elif not is_from(c.source, DOCUMENTATION):
            errors.append(f"conflict: {c.source} is no documentation source")
    return errors


def documented(need: Need | dict) -> bool:
    """Whether a catalog fact or a documentation passage says it."""
    cites = need["cites"] if isinstance(need, dict) else [c.model_dump() for c in need.cites]
    return any(is_from(c["source"], DOCUMENTATION) for c in cites)


async def needs_item(
    llm: InterrogationService,
    doc: dict,
    evidence: dict | None,
    model_id: ModelId,
    max_tokens: int | None = None,
) -> tuple[NeedsReply, CallMeta]:
    sources = sources_of(doc, evidence)
    return await ask_step(
        llm,
        doc,
        messages(doc, evidence),
        NeedsReply,
        model_id,
        max_tokens,
        what="needs",
        errors=lambda parsed: needs_errors(doc, sources, parsed),
    )


def record_fields(doc: dict, evidence: dict, reply: NeedsReply, meta: CallMeta) -> dict:
    needs = [Need(id=f"N{n}", **r.model_dump()) for n, r in enumerate(reply.needs, start=1)]
    parts = [Part(id=f"P{n}", **r.model_dump()) for n, r in enumerate(reply.parts, start=1)]
    return {
        "text_hash": text_hash(doc),
        "needs": [n.model_dump() for n in needs],
        "parts": [p.model_dump() for p in parts],
        "names": list(dict.fromkeys(reply.names)),
        "conflicts": [c.model_dump() for c in reply.conflicts],
        "evidence_recall": ratio(sum(documented(n) for n in needs), len(needs), 0.0),
        "input_key": input_key(doc, evidence),
        "ica": meta.model_dump(),
    }


async def _run_needs(call: StepCall) -> QuestionNeeds:
    require_judge(call.model_id)
    evidence = await call.stores.evidence.get(call.question_id)
    if not matches(evidence, call.doc):
        raise MissingInput("question has no documentation passages: run scripts/quality.py evidence")
    reply, meta = await needs_item(call.llm, call.doc, evidence, call.model_id, call.max_tokens)
    fields = record_fields(call.doc, evidence, reply, meta)
    return QuestionNeeds(**await call.stores.needs.upsert(call.question_id, fields))


STEP = Step(
    "needs",
    "needs",
    "input_key",
    result=lambda r: r.needs,
    expected=lambda doc, r: input_key(doc, r.evidence),
    run=_run_needs,
    optional=True,
)
