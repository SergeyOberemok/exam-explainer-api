"""Links between questions, found from their cases (`pipeline/case.py`): pure logic.

The user's decision (2026-12-22, a pilot on the developer "cost" domain): a question may
link to a question, so that after an answer the player can go on to a related one. (The
curated relations of `relations.py` stay between hubs and between objectives.)

1. `candidates`: for each question, the few others worth asking the model about. Code
   only: how near one question's outputs (`leaves_open`, `if_wrong`) are to another's
   inputs (`symptom`, `starts_from`), by embeddings, with the shared hub and confused
   objectives. Each signal nominates its own best, so no signal drowns the others.
2. `messages` / `reply_errors` / `links_of_reply`: one call per question picks up to
   `MAX_LINKS` typed links from them, or none. "out" asks where a question leads; "in"
   asks what leads to it, for a question nothing led to.
3. `same_case_links`: the questions of one recurring company, by code.
4. `merge`, `gaps`: the edges of all replies, and who still has no way in or out.
5. `audit_messages` / `audit_verdict`: a second reading that does not see the stored type.
6. `recoverable` / `relabel_messages`: a pair whose link was dropped because the audit found
   another relation is asked about once more, for a line written for that relation.

A link's `line` is read after its source is scored and BEFORE its target is answered, so
the gate refuses one that gives the target's answer away (`leaks.py`).
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import networkx as nx
from pydantic import BaseModel, ValidationError

from claude_exam.api.catalogs.kinds import has_chapters
from claude_exam.api.catalogs.scenarios import split_scenario
from claude_exam.api.content.leaks import answer_only, answer_words, leak, points_at_correct
from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.content.settings import setting_names
from claude_exam.api.core.text import normalize
from claude_exam.api.questions.domain import correct_indices

# Bump when the gate changes what is stored from the same reply.
CODE_VERSION = "1"

LINK_MEANINGS = {
    "LEADS_TO": "with FROM solved, TO is the next problem the same team would meet: what "
    "FROM's fix leaves open, or makes possible, is what TO is about",
    "REPAIRS": "a player who gave one particular WRONG answer in FROM meets in TO the very "
    "problem or idea that mistake was about, so TO puts it right",
    "CONTRASTS_WITH": "the two look alike from outside, but have a different cause or need a "
    "different fix, so seeing one after the other teaches how to tell them apart",
    "DEEPENS": "TO asks for the same idea as FROM in a harder or less obvious situation",
}
SAME_CASE = "SAME_CASE"
MAX_LINKS = 4
MAX_LEADS = 2
WHY_WORDS = (6, 45)
LINE_WORDS = (6, 30)
PROMPT_LINE_WORDS = 24
# How many candidates one call shows.
PER_CALL = 10

_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b|\bC\d{1,2}\b|\b(?:FROM|TO)\b")


@dataclass
class LinkQuestion:
    """What the links read of one question."""

    id: str
    doc: dict
    case: dict
    hubs: tuple[str, ...] = ()
    objectives: tuple[str, ...] = ()
    difficulty: int = 0
    # The objective each wrong answer belongs to, by answer index.
    confused: dict[int, str] = field(default_factory=dict)
    # Its decomposition (`QuestionDecomposition`), for the leak check; None without one.
    decomposition: object | None = None

    @property
    def paragraph(self) -> str:
        return split_scenario((self.doc.get("prompt") or {}).get("question"))[0]

    @property
    def stem(self) -> str:
        return split_scenario((self.doc.get("prompt") or {}).get("question"))[1]


# --- 1. candidates -----------------------------------------------------------------


def embed_texts(q: LinkQuestion) -> dict[str, str]:
    """The texts of a question to embed, by slot; a wrong answer's slot is `wrong:<i>`."""
    c = q.case
    texts = {k: c.get(k) or "" for k in ("starts_from", "symptom", "fixed", "leaves_open")}
    texts.update({f"wrong:{w['index']}": w["then"] for w in c.get("if_wrong") or []})
    return {k: v for k, v in texts.items() if v}


Vectors = dict[str, dict[str, list[float]]]


def _dot(a: list[float] | None, b: list[float] | None) -> float:
    return sum(x * y for x, y in zip(a, b)) if a and b else 0.0


def signals(a: LinkQuestion, b: LinkQuestion, vectors: Vectors) -> dict[str, float]:
    """How well `b` may follow `a`, by signal (0 where a signal says nothing)."""
    va, vb = vectors.get(a.id, {}), vectors.get(b.id, {})
    wrong = [_dot(v, vb.get("symptom")) for k, v in va.items() if k.startswith("wrong:")]
    main = b.objectives[0] if b.objectives else None
    confused = main is not None and main in a.confused.values()
    alike = _dot(va.get("symptom"), vb.get("symptom"))
    return {
        "leads": max(
            _dot(va.get("leaves_open"), vb.get("symptom")),
            _dot(va.get("leaves_open"), vb.get("starts_from")),
            _dot(va.get("fixed"), vb.get("starts_from")),
        ),
        "repairs": max(wrong, default=0.0),
        "contrast": alike,
        "deepens": _dot(va.get("fixed"), vb.get("fixed")) if b.difficulty >= a.difficulty else 0.0,
        # Only nominates; among these the nearest symptom comes first.
        "confused": 1.0 + alike if confused else 0.0,
        "hub": 1.0 + alike if set(a.hubs) & set(b.hubs) else 0.0,
    }


def candidates(
    q: LinkQuestion,
    others: Iterable[LinkQuestion],
    vectors: Vectors,
    *,
    direction: str = "out",
    skip: Iterable[str] = (),
    limit: int = PER_CALL,
) -> list[str]:
    """The ids to ask about, best first: each signal in turn names its next best question.
    "in" scores the others as the source. `skip` leaves out what was asked before."""
    left_out = {q.id, *skip}
    scored = {
        o.id: signals(q, o, vectors) if direction == "out" else signals(o, q, vectors)
        for o in others
        if o.id not in left_out
    }
    if not scored:
        return []
    names = list(next(iter(scored.values())))
    queues = {
        n: sorted((i for i in scored if scored[i][n] > 0), key=lambda i: (-scored[i][n], i)) for n in names
    }
    picked: list[str] = []
    while len(picked) < limit and any(queues.values()):
        for n in names:
            queues[n] = [i for i in queues[n] if i not in picked]
            if queues[n] and len(picked) < limit:
                picked.append(queues[n].pop(0))
    return picked


def next_round(
    stored: list[dict],
    current: set[int],
    section: Iterable[str],
    *,
    first: bool,
    rounds: int,
    force: bool = False,
) -> int | None:
    """The `round` under which to store a new reply of one question in one direction, or
    None when it needs no call. `stored` are its records, `current` the rounds of those
    whose texts are unchanged. A question can be in two sections: a record is this
    section's when most of what it asked about is in `section`, and only such a one is
    asked again or replaced; another's keeps its round. `first` asks each question once
    per section, a later round goes on up to `rounds` replies."""
    section = set(section)
    ours = [
        r["round"]
        for r in sorted(stored, key=lambda r: r["round"])
        if 2 * sum(i in section for i in r["asked"]) > len(r["asked"])
    ]
    if first and ours:
        return ours[0] if force or ours[0] not in current else None
    if not first and sum(n in current for n in ours) >= rounds:
        return None
    taken = {r["round"] for r in stored if r["round"] in current or r["round"] not in ours}
    return next(n for n in range(1, len(taken) + 2) if n not in taken)


# --- 2. the model call -------------------------------------------------------------


class LinkReply(BaseModel):
    # The candidate's label ("C3").
    question: str
    type: str
    # REPAIRS: the letter of FROM's wrong answer; "" otherwise.
    answer: str = ""
    why: str
    line: str


class LinksReply(BaseModel):
    links: list[LinkReply]


_SYSTEM = """\
You connect the questions of a certification exam game (Claude Code, the Claude API, the \
Agent SDK, MCP, prompt engineering, tool use, agent design) into a story. Each question \
is a small case at some team. After answering one, the player may walk on to another. You \
decide which walks make sense.

Be strict: two questions that merely share a topic have NO link. A link must be explained \
by what the two cases actually say. Few good links beat many weak ones, and an empty list \
is a valid answer.

LINK TYPES, always read from FROM to TO
{{MEANINGS}}

WHAT TO RETURN
- At most {{MAX}} links, each with a different candidate, at most {{LEADS}} of them LEADS_TO.
- "question": the candidate's label.
- "answer": for REPAIRS the letter of the WRONG answer of FROM it puts right; "" for \
every other type.
- "why": {{WHY_LO}}-{{WHY_HI}} words for the reviewer: what in FROM meets what in TO.
- "line": one sentence of at most {{LINE}} words that the player reads after answering \
FROM, on the way to TO. It carries them across: it names what they now have and the \
trouble that comes up next.

THE LINE MUST NOT GIVE TO AWAY. The player has not answered TO yet. Say what goes wrong or \
is asked there, never its cause or its fix, and use no feature, setting or tool that only \
TO's fix names. For REPAIRS, say what the mistake would lead to without calling the player \
wrong.
Write the line in plain words about "the team", "the job", "the bill". No company or \
product name of either case, no answer letters, no candidate labels, no number that neither \
case gives.

Reply with ONLY one JSON object, no markdown fences:
{"links": [{"question": "C3", "type": "LEADS_TO", "answer": "", "why": "...", "line": "..."}]}\
"""


def system_text() -> str:
    meanings = "\n".join(f"- {t}: {m}." for t, m in LINK_MEANINGS.items())
    system = _SYSTEM
    for name, value in {
        "MEANINGS": meanings,
        "MAX": MAX_LINKS,
        "LEADS": MAX_LEADS,
        "WHY_LO": WHY_WORDS[0],
        "WHY_HI": WHY_WORDS[1] - 5,
        "LINE": PROMPT_LINE_WORDS,
    }.items():
        system = system.replace("{{" + name + "}}", str(value))
    return system


def case_block(q: LinkQuestion, wrong: bool = True) -> str:
    c = q.case
    lines = [
        f"  difficulty: {q.difficulty or '?'} of 3",
        f"  asks: {q.stem}",
        f"  starts from: {c['starts_from']}",
        f"  symptom: {c['symptom']}",
        f"  cause: {c['cause']}",
        f"  fixed: {c['fixed']}",
        f"  leaves open: {c.get('leaves_open') or '-'}",
    ]
    if wrong:
        lines += [f"  wrong answer {chr(65 + w['index'])}: {w['then']}" for w in c.get("if_wrong") or []]
    return "\n".join(lines)


def labels(asked: list[str]) -> dict[str, str]:
    return {f"C{n}": i for n, i in enumerate(asked, 1)}


def messages(q: LinkQuestion, asked: list[LinkQuestion], direction: str = "out") -> tuple[str, str]:
    """The (system, user) messages of one call. "out": `q` is FROM and the candidates are
    TO; "in": the candidates are FROM."""
    inward = direction == "in"
    mine, theirs = ("TO", "FROM") if inward else ("FROM", "TO")
    blocks = [
        f"{label}\n{case_block(o, wrong=inward)}" for label, o in zip(labels([o.id for o in asked]), asked)
    ]
    return system_text(), (
        f"{mine} (this question)\n{case_block(q, wrong=not inward)}\n\n"
        f"CANDIDATES, each a possible {theirs}\n\n" + "\n\n".join(blocks)
    )


def _parsed(parsed: dict) -> tuple[LinksReply | None, list[str]]:
    try:
        return LinksReply.model_validate(parsed), []
    except ValidationError as exc:
        return None, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]


def line_errors(line: str, source: LinkQuestion, target: LinkQuestion) -> list[str]:
    """What makes a line unusable: its form, and anything that gives `target` away."""
    errors = []
    words = len(line.split())
    if not LINE_WORDS[0] <= words <= LINE_WORDS[1]:
        errors.append(f"the line has {words} words, {LINE_WORDS[0]}-{LINE_WORDS[1]} are allowed")
    if _LETTERS.search(line):
        errors.append("the line names an answer letter, a candidate label, FROM or TO")
    names = [
        n for q in (source, target) for n in setting_names(q.doc) if re.search(rf"\b{re.escape(n)}\b", line)
    ]
    if names:
        errors.append(f"the line names a company ({', '.join(dict.fromkeys(names))})")
    numbers = invented_numbers(
        "\n".join([case_block(source), source.paragraph, target.paragraph, target.stem]), [line]
    )
    if numbers:
        errors.append(f"the line has a number neither case gives before answering ({', '.join(numbers)})")
    reason = leak(line, answer_only(target.doc, target.decomposition).narrow())
    named = answer_words(line, target.doc, target.decomposition)
    pointed = points_at_correct([line], target.doc, correct_indices(target.doc), "the line")
    if reason:
        errors.append(f"the line {reason}: it gives the next question away")
    elif named:
        errors.append(f"the line names what an answer of the next question proposes ({', '.join(named)})")
    elif pointed:
        errors.append(f"{pointed}: say what goes wrong there, not what helps")
    return errors


def reply_errors(
    parsed: dict, q: LinkQuestion, asked: list[LinkQuestion], direction: str = "out"
) -> list[str]:
    """The gate of a reply, as sentences the model can act on (empty when it passes)."""
    reply, errors = _parsed(parsed)
    if reply is None:
        return errors
    by_label = dict(zip(labels([o.id for o in asked]), asked))
    if len(reply.links) > MAX_LINKS:
        errors.append(f"{len(reply.links)} links, at most {MAX_LINKS}")
    if sum(link.type == "LEADS_TO" for link in reply.links) > MAX_LEADS:
        errors.append(f"at most {MAX_LEADS} LEADS_TO links: keep the most natural")
    seen = set()
    for link in reply.links:
        where = f"link to {link.question}"
        other = by_label.get(link.question)
        if other is None:
            errors.append(f"{where}: no such candidate")
            continue
        if link.question in seen:
            errors.append(f"{where}: listed twice, keep one type")
        seen.add(link.question)
        source, target = (other, q) if direction == "in" else (q, other)
        if link.type not in LINK_MEANINGS:
            errors.append(f"{where}: type must be one of {', '.join(LINK_MEANINGS)}")
        wrong = {chr(65 + w["index"]) for w in source.case.get("if_wrong") or []}
        if link.type == "REPAIRS" and link.answer.strip().upper() not in wrong:
            errors.append(
                f"{where}: REPAIRS needs the letter of a wrong answer of FROM ({', '.join(sorted(wrong))})"
            )
        if link.type != "REPAIRS" and link.answer.strip():
            errors.append(f"{where}: only REPAIRS names an answer")
        if (
            link.type == "DEEPENS"
            and source.difficulty
            and target.difficulty
            and target.difficulty < source.difficulty
        ):
            errors.append(f"{where}: DEEPENS must lead to a question at least as difficult")
        if not WHY_WORDS[0] <= len(link.why.split()) <= WHY_WORDS[1]:
            errors.append(f"{where}: why must have {WHY_WORDS[0]}-{WHY_WORDS[1]} words")
        errors += [f"{where}: {e}" for e in line_errors(link.line, source, target)]
    return errors


def links_of_reply(parsed: dict, q: LinkQuestion, asked: list[str], direction: str = "out") -> list[dict]:
    """The accepted reply as edges `{source, target, type, answer, why, line}`; `answer`
    is an index, None but for REPAIRS."""
    by_label = labels(asked)
    edges = []
    for link in LinksReply.model_validate(parsed).links:
        other = by_label[link.question]
        source, target = (other, q.id) if direction == "in" else (q.id, other)
        letter = link.answer.strip().upper()
        edges.append(
            {
                "source": source,
                "target": target,
                "type": link.type,
                "answer": ord(letter) - 65 if link.type == "REPAIRS" else None,
                "why": link.why.strip(),
                "line": link.line.strip(),
            }
        )
    return edges


# --- 3. the questions of one company -----------------------------------------------


def same_case_links(questions: list[LinkQuestion]) -> list[dict]:
    """The questions that share a scenario paragraph, each linked to the next in the
    order given (their teaching order). Not where the paragraph is the question's chapter
    (architect questions): dozens share it, so it joins nothing and would hide the gaps."""
    groups: dict[str, list[LinkQuestion]] = {}
    for q in questions:
        if q.paragraph and not has_chapters(q.doc):
            groups.setdefault(normalize(q.paragraph), []).append(q)
    return [
        {
            "source": a.id,
            "target": b.id,
            "type": SAME_CASE,
            "answer": None,
            "why": "Both questions are about the same company and setup.",
            "line": "The same team has another decision to make.",
        }
        for group in groups.values()
        for a, b in zip(group, group[1:])
    ]


# --- 4. all edges together -----------------------------------------------------------


def merge(edges: Iterable[dict]) -> list[dict]:
    """One edge per (source, target): the first wins, and SAME_CASE, given last, only
    fills a pair no other type joins."""
    kept: dict[tuple[str, str], dict] = {}
    for e in edges:
        kept.setdefault((e["source"], e["target"]), e)
    return list(kept.values())


def link_graph(ids: Iterable[str], edges: Iterable[dict]) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(ids)
    g.add_edges_from((e["source"], e["target"], e) for e in edges if e["source"] in g and e["target"] in g)
    return g


def gaps(ids: list[str], edges: Iterable[dict]) -> dict[str, list[str]]:
    """Who a player cannot reach or leave by a link: `no_way_in`, `no_way_out`, and
    `cut_off` from the largest group of linked questions (links read both ways, since
    the player can always go back)."""
    g = link_graph(ids, edges)
    main = max(nx.weakly_connected_components(g), key=lambda c: (len(c), min(c)), default=set())
    return {
        "no_way_in": [i for i in ids if g.in_degree(i) == 0],
        "no_way_out": [i for i in ids if g.out_degree(i) == 0],
        "cut_off": [i for i in ids if i not in main],
    }


def contradictions(edges: Iterable[dict]) -> list[tuple[str, str, str]]:
    """Pairs that lead to, or deepen, each other both ways: one direction is wrong."""
    have = {(e["source"], e["target"], e["type"]) for e in edges}
    return sorted(
        (a, b, t) for a, b, t in have if t in ("LEADS_TO", "DEEPENS") and a < b and (b, a, t) in have
    )


def against_order(edges: Iterable[dict], order: Iterable[str]) -> set[tuple[str, str, str]]:
    """Of each pair that leads both ways (`contradictions`), the link (source, target,
    type) to drop: the one that runs against the teaching order `order`."""
    at = {i: n for n, i in enumerate(order)}
    return {
        (b, a, t) if at.get(a, len(at)) <= at.get(b, len(at)) else (a, b, t)
        for a, b, t in contradictions(edges)
    }


# --- 5. the audit --------------------------------------------------------------------

BACKWARDS = "LEADS_BACK"

_AUDIT_SYSTEM = """\
You check how two cases of a certification exam game relate. Judge only from what the \
cases say, and be strict: sharing a topic is not a relation.

Nearly every case is at a different team with a different product. That never counts \
against a relation: read TO as if it came up at FROM's team, and judge the problems, \
causes and fixes.

RELATIONS, read from FROM to TO
{{MEANINGS}}
- LEADS_BACK: the other way round, TO's fix leaves open what FROM is about.

Name EVERY relation that clearly holds, or none. For REPAIRS, give the letters of the \
wrong answers of FROM it holds for.
Reply with ONLY one JSON object, no markdown fences:
{"holds": ["LEADS_TO"], "repairs": [], "reason": "one sentence"}\
"""


def audit_messages(source: LinkQuestion, target: LinkQuestion) -> tuple[str, str]:
    """A second reading of a pair, without the stored type, why or line."""
    system = _AUDIT_SYSTEM.replace(
        "{{MEANINGS}}", "\n".join(f"- {t}: {m}." for t, m in LINK_MEANINGS.items())
    )
    return system, f"FROM\n{case_block(source)}\n\nTO\n{case_block(target, wrong=False)}"


def audit_errors(parsed: dict) -> list[str]:
    holds, repairs = parsed.get("holds"), parsed.get("repairs", [])
    allowed = {*LINK_MEANINGS, BACKWARDS}
    if not isinstance(holds, list) or any(h not in allowed for h in holds):
        return [f'"holds" must list any of {", ".join(sorted(allowed))}']
    if not isinstance(repairs, list) or any(not re.fullmatch(r"[A-J]", str(r)) for r in repairs):
        return ['"repairs" must list answer letters']
    if ("REPAIRS" in holds) != bool(repairs):
        return ['"repairs" names letters exactly when REPAIRS holds']
    return []


def audit_verdict(edge: dict, parsed: dict) -> str:
    """AGREE, TYPE_DIFFERS (another relation holds), REVERSED or NONE."""
    holds = set(parsed["holds"])
    if edge["type"] in holds:
        if edge["type"] == "REPAIRS" and chr(65 + edge["answer"]) not in parsed["repairs"]:
            return "TYPE_DIFFERS"
        return "AGREE"
    if edge["type"] == "LEADS_TO" and BACKWARDS in holds:
        return "REVERSED"
    return "TYPE_DIFFERS" if holds - {BACKWARDS} else "NONE"


def settle(edge: dict, source: LinkQuestion, target: LinkQuestion) -> dict | None:
    """What an audited link becomes: itself when the audit agrees, the relation the audit
    found instead (`was` keeps the first type), or None to drop it. A REPAIRS link is
    never retyped: its line is written for one mistake. A link not audited yet stays."""
    audit = edge.get("audit")
    if not audit or audit["verdict"] == "AGREE":
        return edge
    if audit["verdict"] != "TYPE_DIFFERS" or edge["type"] == "REPAIRS":
        return None
    for kind in LINK_MEANINGS:
        if kind not in audit["holds"] or kind == "REPAIRS":
            continue
        if kind == "DEEPENS" and target.difficulty and target.difficulty < source.difficulty:
            continue
        return {**edge, "type": kind, "was": edge["type"], "audit": {**audit, "verdict": "AGREE"}}
    return None


# --- 6. links dropped for a wrong type ---------------------------------------------------


def recoverable(records: Iterable[dict]) -> list[tuple[dict, int]]:
    """The dropped links (record, index in its `dropped`) worth asking about again: the
    audit found another relation, no link joins the pair, and it was not asked before
    (`relabelled`). One per pair, whichever way it runs."""
    records = list(records)

    def pair(e: dict) -> frozenset[str]:
        return frozenset((e["source"], e["target"]))

    done = {pair(e) for r in records for e in r["links"]}
    done |= {pair(e) for r in records for e in r.get("dropped") or [] if e.get("relabelled")}
    found = []
    for r in records:
        for n, e in enumerate(r.get("dropped") or []):
            if (e.get("audit") or {}).get("verdict") == "TYPE_DIFFERS" and pair(e) not in done:
                done.add(pair(e))
                found.append((r, n))
    return found


def held(edge: dict) -> list[str]:
    """The relations an audit found to hold, without the one that runs backwards."""
    return [t for t in LINK_MEANINGS if t in edge["audit"]["holds"]]


def relabel_messages(source: LinkQuestion, target: LinkQuestion, holds: list[str]) -> tuple[str, str]:
    system, user = messages(source, [target])
    return system, (
        f"{user}\n\nA careful reader of these two cases found that this holds from FROM to TO: "
        f"{', '.join(holds)}. Return one link to C1 of {'one of these types' if len(holds) > 1 else 'this type'}, "
        "with a why and a line written for that relation; or an empty list if you see that it does not hold.\n"
        "The two cases may share a lesson: the line must not carry it over. Never write in it that "
        "something alone fails, falls short or cannot do the job: that rules out answers of TO."
    )


def relabel_errors(parsed: dict, source: LinkQuestion, target: LinkQuestion, holds: list[str]) -> list[str]:
    """The gate of any reply, and only the relations the audit found."""
    errors = reply_errors(parsed, source, [target])
    if not errors:
        errors = [
            f"link to {link['question']}: type must be one of {', '.join(holds)}"
            for link in parsed["links"]
            if link["type"] not in holds
        ]
    return errors
