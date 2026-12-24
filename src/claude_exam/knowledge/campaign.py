"""The main path of a section and the campaign told along it: pure logic.

- `main_path`: the section's questions in one order, act by act (an act is a problem
  hub, or a few small ones under the first one's key), so that as many steps as possible
  follow a question link (`question_links.py`). No model decides it. `act_orders` compares
  the orders of acts.
- `messages` / `reply_errors`: the one ICA call that drafts the texts around the path:
  goal, meter, acts, the lines that join two acts, endings. The user approves them. They
  are the only part that names the company, and are kept in the theme (`api/themes`);
  `with_texts` puts them on the path, so another theme changes nothing else.
- `short_campaign`: the same campaign for a player who picked only some of its problems,
  cut from the stored one when a round is read. `missing_joins` finds the steps any pick
  can bring together that no link joins; `short_messages` asks for the texts that replace
  those about the whole section, `alone_messages` for an act's texts without its neighbours.

What a player reads before an act's questions (title, goal, opening, an act's title and
intro, a line into an act) is written from their key-free symptoms and must not give an
answer away (`leaks.py`); an act's outro and the endings come after the answers.
"""

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, permutations

from pydantic import BaseModel, ValidationError

from claude_exam.api.content.leaks import answer_only, answer_words, leak, names_entity, points_at_correct
from claude_exam.api.content.settings import NOT_SETTING
from claude_exam.api.core.text import normalize
from claude_exam.api.questions.domain import correct_indices
from claude_exam.knowledge.question_links import SAME_CASE, LinkQuestion, line_errors

# What a step along a link is worth. REPAIRS counts for nothing: its line is only for a
# player who made that mistake, and the main path is the same for everyone.
STEP_VALUE = {"LEADS_TO": 4.0, "DEEPENS": 3.0, "CONTRASTS_WITH": 2.5, SAME_CASE: 1.5}
# What it costs to put a link's target before its source.
BACKWARDS = {"LEADS_TO": 3.0, "DEEPENS": 1.5}
# A step down in difficulty inside an act, per level.
EASIER = 0.25
MAX_ACTS = 6


@dataclass
class Path:
    acts: list[tuple[str, list[str]]]
    edges: dict[tuple[str, str], dict]

    @property
    def ids(self) -> list[str]:
        return [i for _, ids in self.acts for i in ids]

    @property
    def steps(self) -> list[tuple[str, str, dict | None]]:
        """Each step with the link it follows (None without a usable one)."""
        found = []
        for a, b in zip(self.ids, self.ids[1:]):
            e = self.edges.get((a, b))
            found.append((a, b, e if e and e["type"] in STEP_VALUE else None))
        return found

    @property
    def backwards(self) -> list[dict]:
        at = {i: n for n, i in enumerate(self.ids)}
        return [e for (a, b), e in self.edges.items() if e["type"] in BACKWARDS and at[a] > at[b]]


def _score(order: list[str], edges: dict, difficulty: dict[str, int], act: dict[str, str]) -> float:
    total = 0.0
    for a, b in zip(order, order[1:]):
        e = edges.get((a, b))
        total += STEP_VALUE.get(e["type"], 0.0) if e else 0.0
        if act[a] == act[b]:
            total -= EASIER * max(0, difficulty[a] - difficulty[b])
    at = {i: n for n, i in enumerate(order)}
    total -= sum(BACKWARDS.get(e["type"], 0.0) for (a, b), e in edges.items() if at[a] > at[b])
    return total


def main_path(questions: Sequence[LinkQuestion], edges: Sequence[dict], acts: Sequence[str]) -> Path:
    """The questions act by act. Starts from the order given (teaching order) sorted by
    difficulty, then moves one run of questions at a time within its act while that
    improves the path. Deterministic; a question of no listed act goes to the last."""
    act = {q.id: next((h for h in q.hubs if h in acts), acts[-1]) for q in questions}
    difficulty = {q.id: q.difficulty for q in questions}
    linked = {(e["source"], e["target"]): e for e in edges if e["source"] in act and e["target"] in act}
    groups = [
        [q.id for q in sorted((q for q in questions if act[q.id] == a), key=lambda q: q.difficulty)]
        for a in acts
    ]
    order = [i for g in groups for i in g]
    best = _score(order, linked, difficulty, act)
    improved = True
    while improved:
        improved = False
        start = 0
        for group in groups:
            end = start + len(group)
            top, change = best + 1e-9, None
            for i in range(start, end):
                for size in range(1, min(4, end - i) + 1):
                    run, rest = order[i : i + size], order[:i] + order[i + size :]
                    for j in range(start, end - size + 1):
                        if j == i:
                            continue
                        trial = rest[:j] + run + rest[j:]
                        value = _score(trial, linked, difficulty, act)
                        if value > top:
                            top, change = value, trial
            if change:
                order, best, improved = change, top, True
            start = end
    result, start = [], 0
    for a, group in zip(acts, groups):
        result.append((a, order[start : start + len(group)]))
        start += len(group)
    return Path(result, linked)


def crossing(edges: Sequence[dict], act: dict[str, str], acts: Sequence[str]) -> int:
    """LEADS_TO and DEEPENS links that run forward between acts, minus those that run back."""
    at = {a: n for n, a in enumerate(acts)}
    found = 0
    for e in edges:
        a, b = act.get(e["source"]), act.get(e["target"])
        if e["type"] in BACKWARDS and a in at and b in at and a != b:
            found += 1 if at[a] < at[b] else -1
    return found


def broken_needs(order: Sequence[str], needs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """The pairs of `needs` (an act, the act that needs it first) an order plays the wrong
    way round."""
    at = {a: n for n, a in enumerate(order)}
    return [(first, then) for first, then in needs if first in at and then in at and at[first] > at[then]]


def act_orders(
    edges: Sequence[dict], act: dict[str, str], acts: Sequence[str], needs: Collection[tuple[str, str]] = ()
) -> list[tuple[int, tuple[str, ...]]]:
    """Orders of the acts with their `crossing`, best first: those that break the fewest
    `needs` (`path_checks.act_needs`), among them those most links support. Every order of
    up to `MAX_ACTS` acts; of more, the best one and those one moved act away from it."""
    if len(acts) <= MAX_ACTS:
        orders = permutations(acts)
    else:
        best = _best_order(edges, act, acts, needs)
        rest = [(best[:i] + best[i + 1 :], a) for i, a in enumerate(best)]
        moved = (r[:j] + (a,) + r[j:] for r, a in rest for j in range(len(best)))
        orders = dict.fromkeys([best, *moved])
    return sorted(
        ((crossing(edges, act, o), o) for o in orders), key=lambda x: (len(broken_needs(x[1], needs)), -x[0])
    )


def _best_order(
    edges: Sequence[dict], act: dict[str, str], acts: Sequence[str], needs: Collection[tuple[str, str]] = ()
) -> tuple[str, ...]:
    """The order that breaks the fewest `needs`, then has the highest `crossing`, built up over the sets of acts already
    placed (2^n of them, not n! orders); among equals, the nearest to the order given."""
    at = {a: n for n, a in enumerate(acts)}
    size = len(acts)
    # gain[a][b]: what placing act a before act b is worth.
    gain = [[0] * size for _ in acts]
    for e in edges:
        a, b = at.get(act.get(e["source"])), at.get(act.get(e["target"]))
        if e["type"] in BACKWARDS and a is not None and b is not None and a != b:
            gain[a][b] += 1
            gain[b][a] -= 1
    # One broken need weighs more than all links together.
    for first, then in needs:
        if first in at and then in at:
            gain[at[then]][at[first]] -= 2 * len(edges) + 1
    best: list[tuple[int, tuple[int, ...]]] = [(0, ())]
    for placed in range(1, 1 << size):
        options = []
        for n in range(size):
            if placed >> n & 1:
                value, order = best[placed ^ (1 << n)]
                options.append((value + sum(gain[m][n] for m in order), (*order, n)))
        best.append(min(options, key=lambda o: (-o[0], o[1])))
    return tuple(acts[n] for n in best[-1][1])


# --- the texts ------------------------------------------------------------------------


class ActText(BaseModel):
    title: str
    intro: str
    outro: str


class MeterText(BaseModel):
    name: str
    # The states from best to worst, a word or two each.
    levels: list[str]


class EndingTexts(BaseModel):
    good: str
    mixed: str
    bad: str


class CampaignReply(BaseModel):
    title: str
    goal: str
    opening: str
    meter: MeterText
    acts: list[ActText]
    # One line into each act after the first.
    bridges: list[str]
    endings: EndingTexts


METER_LEVELS = 5
LIMITS = {
    "title": (2, 6),
    "goal": (5, 20),
    "opening": (20, 70),
    "act title": (2, 6),
    "intro": (15, 55),
    "outro": (10, 45),
    "bridge": (8, 32),
    "ending": (15, 55),
}

_SYSTEM = """\
You write the frame story of one section of a certification exam game about building on \
Claude. The player answers real exam questions in a fixed order, act by act. The \
questions are about many different companies and their texts never change. Your frame \
gives them one reason to be answered in this order.

THE FRAME
- One company, {{COMPANY}}, and one team in it, with ONE goal for the whole section: the \
one given as THE GOAL. The chapter is only the setting; leave its other aims out. Each \
question is a case from another team; {{COMPANY}}'s team works through it because it is \
about to make the same decision itself (the other team already faced it). Never claim that a case happened at {{COMPANY}}.
- The acts are given, in order. Each act moves the goal one real step on: its intro says \
what the team is trying to do now and why this comes next; its outro says what the team \
can now do, and hints at what is still open.
- The meter shows what is given as THE METER. A right answer moves it one level up, a \
wrong one a level down. Give it a name of one or two words and exactly {{LEVELS}} levels \
from best to worst, a word or two each, that describe that thing and nothing else. No \
money amounts and no percentages.
- "bridges": one line into each act after the first ({{BRIDGES}} in all), read after the \
last question of the act before: what is settled now, and the trouble that shows next.
- "endings": good (the meter ended high), mixed, bad. In the bad one the team still \
learned something and can go again.

VOICE
Plain, concrete, present tense, no jokes, no hype, second person never. Short sentences.

WHAT MUST NOT BE GIVEN AWAY
Everything but the outros and endings is read BEFORE the questions it introduces. There, \
describe only what is seen, wanted or in doubt. Never name or hint at a cause, a fix, a \
feature, a setting or a tool that solves it. Do not say which way a decision should go \
either: "far more machinery than the job needs" answers every question about how much it \
needs; "nobody agrees how much the job needs" does not. There, write "the agent" or "the \
assistant", never "Claude": some questions name it in their answers only. An act's title names its trouble, never the \
right habit or method ("Nobody Can Explain It", not "Measure First"); nor does the \
section's title ("Not What Was Asked", not "Say What You Mean"). An outro may say what its own act taught, \
but nothing of a later act.

LENGTHS, in words: {{LIMITS}}.
Reply with ONLY one JSON object, no markdown fences:
{{SKELETON}}\
"""


def messages(
    company: str, chapter: dict, goal: str, meter: str, acts: Sequence[dict], skeleton: str
) -> tuple[str, str]:
    """`chapter`: title, intro, outro. `goal`, `meter`: what the user set for the section.
    `acts`: per act its `problem` title, `count`,
    key-free `symptoms`, and `learned` (what its fixes made true, for the outro)."""
    system = _SYSTEM
    for name, value in {
        "COMPANY": company,
        "LEVELS": METER_LEVELS,
        "BRIDGES": len(acts) - 1,
        "SKELETON": skeleton,
        "LIMITS": ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in LIMITS.items()),
    }.items():
        system = system.replace("{{" + name + "}}", str(value))
    blocks = [
        f"ACT {n}: {a['problem']} ({a['count']} questions)\n"
        "What is seen in its cases:\n"
        + "\n".join(f"- {s}" for s in a["symptoms"])
        + "\nWhat the player knows after it (for its outro only):\n"
        + "\n".join(f"- {s}" for s in a["learned"])
        for n, a in enumerate(acts, 1)
    ]
    return system, (
        f"THE GOAL: {goal}\nTHE METER: {meter}\n\n"
        f"THE CHAPTER THIS SECTION BELONGS TO: {chapter['title']}\nIt opens: {chapter['intro']}\n"
        f"It ends: {chapter['outro']}\n\n" + "\n\n".join(blocks)
    )


_LETTERS = re.compile(r"\b(?i:option|answer|choice)s? +[A-J]\b")
_MONEY = re.compile(r"[$€£%]|\bpercent\b|\d")


# The frame story is about teams (`_SYSTEM` asks for it), so the bare word names nothing an
# answer proposes, even when a question's answers alone speak of "teams".
_FRAME = re.compile(r"\bteams?\b", re.IGNORECASE)


def _given_away(where: str, text: str, questions: Sequence[LinkQuestion]) -> list[str]:
    # An answer is looked for in the whole text, a name in the text without the frame's word.
    unframed = _FRAME.sub(" ", text)
    for q in questions:
        terms = answer_only(q.doc, q.decomposition).narrow()
        reason = leak(unframed, terms) or leak(text, replace(terms, entities=()))
        words = answer_words(unframed, q.doc, q.decomposition)
        if reason or words:
            what = reason or f"names {', '.join(words)}"
            # A name also counts inside a longer word: quote the one to change.
            named = normalize(names_entity(unframed, terms.entities))
            if named and (said := re.search(rf"\b{re.escape(named)}\w*", normalize(unframed))):
                what += f" (the text says {said.group()!r})"
            return [
                f"{where} gives away a question ({q.stem[:80]!r}): {what}. Say only what is seen or wanted"
            ]
    return []


def reply_errors(parsed: dict, act_questions: Sequence[Sequence[LinkQuestion]]) -> list[str]:
    """The gate of a draft, as sentences the model can act on (empty when it passes)."""
    try:
        c = CampaignReply.model_validate(parsed)
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]
    errors = []
    if len(c.acts) != len(act_questions):
        errors.append(f"{len(c.acts)} acts, exactly {len(act_questions)} are needed, in the order given")
    if len(c.bridges) != len(act_questions) - 1:
        errors.append(f"{len(c.bridges)} bridges, exactly {len(act_questions) - 1} are needed")
    if len(c.meter.levels) != METER_LEVELS or len({x.lower() for x in c.meter.levels}) != METER_LEVELS:
        errors.append(f"the meter needs exactly {METER_LEVELS} different levels, best first")
    if any(len(x.split()) > 3 for x in (c.meter.name, *c.meter.levels)):
        errors.append("the meter's name and levels have at most 3 words each")
    if errors:
        return errors
    for where, text, limit, unanswered in _texts(c, act_questions):
        errors += _text_errors(where, text, LIMITS[limit], unanswered)
    return errors


def _text_errors(
    where: str, text: str, limit: tuple[int, int], unanswered: Sequence[LinkQuestion]
) -> list[str]:
    errors = []
    lo, hi = limit
    words = len(text.split())
    if not lo <= words <= hi:
        errors.append(f"{where} has {words} words, {lo}-{hi} are allowed")
    if _LETTERS.search(text):
        errors.append(f"{where} names an answer letter")
    if _MONEY.search(text):
        errors.append(f"{where} has a number, amount or percentage")
    return errors + _given_away(where, text, unanswered)


def _texts(c: CampaignReply, act_questions: Sequence[Sequence[LinkQuestion]]) -> list[tuple]:
    """(where, text, limit, the questions still unanswered when it is read) of each text."""
    every = [q for qs in act_questions for q in qs]
    texts = [
        ("title", c.title, "title", every),
        ("goal", c.goal, "goal", every),
        ("opening", c.opening, "opening", every),
    ]
    for n, a in enumerate(c.acts):
        later = [q for qs in act_questions[n + 1 :] for q in qs]
        texts += [
            (f"act {n + 1} title", a.title, "act title", every),
            (f"act {n + 1} intro", a.intro, "intro", [*act_questions[n], *later]),
            (f"act {n + 1} outro", a.outro, "outro", later),
        ]
        if n:
            texts.append((f"bridge {n}", c.bridges[n - 1], "bridge", [*act_questions[n], *later]))
    texts += [(f"{k} ending", v, "ending", []) for k, v in c.endings.model_dump().items()]
    return texts


def hints(c: CampaignReply, act_questions: Sequence[Sequence[LinkQuestion]]) -> list[str]:
    """For the review, never a rejection: texts that share words with a correct answer of
    a question still unanswered. Against a whole section some always do by chance."""
    return [
        f"{where}: {pointed} ({q.stem[:80]!r})"
        for where, text, _, unanswered in _texts(c, act_questions)
        for q in unanswered
        if (pointed := points_at_correct([text], q.doc, correct_indices(q.doc), "it"))
    ]


# --- the texts of a short campaign -------------------------------------------------------


class ShortReply(BaseModel):
    opening: str
    endings: EndingTexts
    # One per problem that shares an act, in the order given.
    parts: list[ActText]


SHORT_LIMITS = {
    "opening": (15, 50),
    "act title": (2, 6),
    "intro": (15, 45),
    "outro": (10, 35),
    "ending": (12, 45),
}

_SHORT = """\
You write texts for one section of a certification exam game about building on Claude. \
The section has a frame story: one team of the company {{COMPANY}} works through cases of \
other teams because it is about to make the same decisions itself. The player answers \
the cases. A player may also pick only SOME of the section's topics and play a short \
version. You do not know which topics, so the opening and the endings must be true for \
any one of them alone.

WRITE
- "opening": who the team is, what it wants (THE GOAL), and that it looks at a part of \
the work this time. Name no topic of the section and promise none.
- "endings": good (the meter ended high), mixed, bad. Tell the scene the \
team is in now: how the thing THE METER stands for is doing, and what the part it looked \
at is worth to the goal. Never write "meter", its name or that something "ends high" or \
"low": that is the game talking, not the story. Never say that the whole goal is \
reached, and never name a topic, a trouble or a method: the player may not have met it. \
In the bad one the team still learned something and can go again.
- "parts": one for each TOPIC below, in that order, exactly {{PARTS}}{{NONE}}. Each is read when its \
topic is played without its neighbours: a title that names its trouble, an intro (what \
the team is trying to do and what is seen), an outro (what the team can now do). What \
comes after a topic is unknown, so an outro ends there: nothing about what is still open \
or comes next.

VOICE
Plain, concrete, present tense, no jokes, no hype, second person never. Short sentences.

WHAT MUST NOT BE GIVEN AWAY
The opening, the titles and the intros are read BEFORE the questions. There, describe \
only what is seen, wanted or in doubt. Never name or hint at a cause, a fix, a feature, a \
setting or a tool that solves it, and do not say which way a decision should go. Write \
"the agent" or "the assistant", never "Claude". A title names the trouble, never the \
right habit or method. An outro may say what its own topic taught, nothing of another.
Never claim that a case happened at {{COMPANY}}. No numbers, amounts or percentages.

LENGTHS, in words: {{LIMITS}}.
Reply with ONLY one JSON object, no markdown fences:
{{SKELETON}}\
"""


def short_messages(company: str, texts: dict, parts: Sequence[dict], skeleton: str) -> tuple[str, str]:
    """`texts`: the whole section's (`themes.CampaignTexts`, dumped). `parts`: per problem
    that shares an act its `problem` title, `symptoms` and `learned`, as in `messages`."""
    system = _SHORT
    for name, value in {
        "COMPANY": company,
        "PARTS": len(parts),
        "NONE": "" if parts else " (an empty list)",
        "SKELETON": skeleton,
        "LIMITS": ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in SHORT_LIMITS.items()),
    }.items():
        system = system.replace("{{" + name + "}}", str(value))
    blocks = [
        f"TOPIC {n}: {p['problem']}\nWhat is seen in its cases:\n"
        + "\n".join(f"- {s}" for s in p["symptoms"])
        + "\nWhat the player knows after it (for its outro only):\n"
        + "\n".join(f"- {s}" for s in p["learned"])
        for n, p in enumerate(parts, 1)
    ]
    return system, (
        f"THE SECTION: {texts['title']}\nTHE GOAL: {texts['goal']}\n"
        f"THE METER: {texts['meter']['name']} ({', '.join(texts['meter']['levels'])})\n"
        f"THE OPENING OF THE WHOLE SECTION, for the setting only: {texts['opening']}\n"
        "ITS TOPICS, which the opening and endings never name: "
        + "; ".join(a["title"] for a in texts["acts"].values())
        + "\n\n"
        + "\n\n".join(blocks)
    ).rstrip()


def short_errors(
    parsed: dict, every: Sequence[LinkQuestion], later: Sequence[Sequence[LinkQuestion]], meter: str
) -> list[str]:
    """The gate of `short_messages`. `every`: the section's questions; `later`: per part
    those of the acts after its own, still unanswered when its outro is read; `meter`: its
    name, which belongs to the game's screen and not into an ending."""
    try:
        c = ShortReply.model_validate(parsed)
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]
    if len(c.parts) != len(later):
        return [f"{len(c.parts)} parts, exactly {len(later)} are needed, in the order given"]
    texts = [("opening", c.opening, "opening", every)]
    for n, (part, after) in enumerate(zip(c.parts, later), 1):
        texts += [
            (f"part {n} title", part.title, "act title", every),
            (f"part {n} intro", part.intro, "intro", every),
            (f"part {n} outro", part.outro, "outro", after),
        ]
    texts += [(f"{k} ending", v, "ending", every) for k, v in c.endings.model_dump().items()]
    told = [
        f"{k} ending names the meter: tell how things stand instead"
        for k, v in c.endings.model_dump().items()
        if re.search(rf"\bmeter\b|\b{re.escape(meter)}\b", v, re.IGNORECASE)
    ]
    return told + [
        e
        for where, text, limit, unanswered in texts
        for e in _text_errors(where, text, SHORT_LIMITS[limit], unanswered)
    ]


# --- an act without its neighbours -----------------------------------------------------


class AloneText(BaseModel):
    intro: str
    outro: str


class AloneReply(BaseModel):
    # One per act, in the order given.
    acts: list[AloneText]


_ALONE = """\
You edit texts for one section of a certification exam game about building on Claude. \
The section has a frame story: one team of the company {{COMPANY}} works through cases of \
other teams because it is about to make the same decisions itself. It is told in acts. \
Each act has an intro, read before its questions, and an outro, read after them. They were \
written for a player who plays all acts in order. A player may also pick only SOME of the \
topics, and then an act can stand alone: the acts before and after it are not played.

Rewrite the intro and outro of each of the {{ACTS}} acts below so that they are true for \
an act played alone. Keep every sentence that already is, word for word. Change or drop \
only what is not:
- an intro that says or implies that something was done, learned or fixed before ("now", \
"next", "last", "with that in hand", "the shared server exists"), or that later work \
depends on this;
- an outro that says what is still open, undecided or untouched, or what comes next;
- an outro that says THE GOAL is reached, that the section can close, or that anything \
beyond this act's own topic is settled. It ends with what the team can do now.
Name no topic of another act. When a text gets too short, add what is SEEN IN ITS CASES to \
the intro, or what the player KNOWS AFTER IT to the outro. Add what several cases share, \
never the detail or the people of one case.

VOICE
Plain, concrete, present tense, no jokes, no hype, second person never. Short sentences.

WHAT MUST NOT BE GIVEN AWAY
An intro is read BEFORE the questions. It describes only what is seen, wanted or in doubt, \
never a cause, a fix, a feature, a setting or a tool that solves it, nor which way a \
decision should go. Never claim that a case happened at {{COMPANY}}. No numbers, amounts \
or percentages.

LENGTHS, in words: {{LIMITS}}.
Reply with ONLY one JSON object, no markdown fences:
{{SKELETON}}\
"""


def alone_messages(company: str, texts: dict, acts: Sequence[dict], skeleton: str) -> tuple[str, str]:
    """`texts`: the section's (`themes.CampaignTexts`, dumped). `acts`: in play order, each
    act's `key`, `symptoms` and `learned`."""
    system = _ALONE
    for name, value in {
        "COMPANY": company,
        "ACTS": len(acts),
        "SKELETON": skeleton,
        "LIMITS": ", ".join(
            f"{k} {lo}-{hi}" for k, (lo, hi) in SHORT_LIMITS.items() if k in ("intro", "outro")
        ),
    }.items():
        system = system.replace("{{" + name + "}}", str(value))
    blocks = [
        f"ACT {n}: {texts['acts'][a['key']]['title']}\nINTRO: {texts['acts'][a['key']]['intro']}\n"
        f"OUTRO: {texts['acts'][a['key']]['outro']}\nSEEN IN ITS CASES:\n"
        + "\n".join(f"- {s}" for s in a["symptoms"])
        + "\nKNOWS AFTER IT:\n"
        + "\n".join(f"- {s}" for s in a["learned"])
        for n, a in enumerate(acts, 1)
    ]
    return system, f"THE SECTION: {texts['title']}\nTHE GOAL: {texts['goal']}\n\n" + "\n\n".join(blocks)


# What only makes sense with the act before or after.
_LEANS_BACK = re.compile(
    r"\b(in hand|by now|previous(ly)?|earlier (act|work|step)s?|(is|are) in place|last step|last,|comes? first)\b"
    r"|(^|[.!?] )(Now|Next|Last|Finally|Then)\b",
    re.IGNORECASE,
)
_LEANS_ON = re.compile(
    r"\b(still|remains?|not yet|yet to|untouched|undecided|unsolved|comes? next|up next|next (step|act)|every later)\b",
    re.IGNORECASE,
)


def alone_errors(
    parsed: dict, every: Sequence[LinkQuestion], later: Sequence[Sequence[LinkQuestion]]
) -> list[str]:
    """The gate of `alone_messages`. `every` and `later` as in `short_errors`, by act."""
    try:
        c = AloneReply.model_validate(parsed)
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]
    if len(c.acts) != len(later):
        return [f"{len(c.acts)} acts, exactly {len(later)} are needed, in the order given"]
    errors = []
    for n, (act, after) in enumerate(zip(c.acts, later), 1):
        for where, text, unanswered, leans, to in (
            ("intro", act.intro, every, _LEANS_BACK, "an act before it"),
            ("outro", act.outro, after, _LEANS_ON, "something open or to come"),
        ):
            errors += _text_errors(f"act {n} {where}", text, SHORT_LIMITS[where], unanswered)
            if found := leans.search(text):
                errors.append(
                    f"act {n} {where} points at {to} ({found.group().strip(' .!?')!r}), which may not be played"
                )
    return errors


# --- the steps no link joins -----------------------------------------------------------


class PassagesReply(BaseModel):
    lines: list[str]


_PASSAGES = """\
You write the lines between two questions of a certification exam game about building on \
Claude. The player has answered FROM and goes on to TO, a separate case at another team. \
The two are NOT related, so never claim that one causes, follows from, resembles or \
repeats the other.

For each step write ONE plain sentence of 10-24 words, present tense, that takes the \
player to TO: who is there, and what they see or must decide. Leave FROM behind; name it \
only when a word or two makes the change easier to follow. Write like a storyteller \
moving to the next scene, and vary how the lines are built: no two start alike, and no \
"X is settled; now Y" pattern.

The player has not answered TO yet. Never name or hint at its cause, its fix, or a \
feature, setting or tool that solves it. Where TO is a choice, never show which way it \
should go: no "heavy", "really", "still" or "already" about one side, no verdict on what \
somebody proposes. No company or product names, no answer letters, no numbers. Stay inside the scene: never write "the player" or "you", and leave out that \
somebody "must choose" or "has to pick". Never use the words FROM and TO in capitals.

Reply with ONLY one JSON object, no markdown fences, one line per step, in order:
{"lines": ["...", "..."]}\
"""


def passage_messages(pairs: Sequence[tuple[LinkQuestion, LinkQuestion]]) -> tuple[str, str]:
    blocks = [
        f"STEP {n}\nFROM ended with: {a.case['fixed']}\nTO asks: {b.stem}\nTO, what is seen: {b.case['symptom']}"
        for n, (a, b) in enumerate(pairs, 1)
    ]
    return _PASSAGES, "\n\n".join(blocks)


def _named(line: str, q: LinkQuestion) -> str | None:
    """The company a line names, when the scenario opens with it ("Dunmore Bank adds
    ..."): `setting_names` knows only the forms a case may not repeat."""
    first = re.match(r"[A-Z][a-z]{3,}\b", q.paragraph)
    if first and first.group().lower() not in NOT_SETTING and re.search(rf"\b{first.group()}\b", line):
        return first.group()
    return None


def passage_errors(parsed: dict, pairs: Sequence[tuple[LinkQuestion, LinkQuestion]]) -> list[str]:
    try:
        lines = PassagesReply.model_validate(parsed).lines
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]
    if len(lines) != len(pairs):
        return [f"{len(lines)} lines, exactly {len(pairs)} are needed, one per step"]
    errors = []
    openings: dict[str, list[int]] = {}
    for n, line in enumerate(lines, 1):
        openings.setdefault(" ".join(line.lower().split()[:2]), []).append(n)
        if ";" in line or "settled" in line.lower():
            errors.append(f'step {n}: no ";" and no "settled": write it as one natural sentence')
        if re.search(r"\b(?:the player|you|your)\b", line, re.IGNORECASE):
            errors.append(f'step {n}: tell the scene, without "the player" or "you"')
        if name := next((x for q in pairs[n - 1] if (x := _named(line, q))), None):
            errors.append(f"step {n}: names a company ({name}): say what kind of place it is")
    errors += [
        f"steps {', '.join(map(str, ns))} all start with {o!r}: vary them"
        for o, ns in openings.items()
        if len(ns) > 2
    ]
    return errors + [
        f"step {n}: {e}"
        for n, (line, (a, b)) in enumerate(zip(lines, pairs), 1)
        for e in line_errors(line, a, b)
    ]


# The type of a line written for a step of the path that no link joins.
NEXT = "NEXT"


def doors(path: Path, passages: dict[tuple[str, str], str]) -> dict[str, list[dict]]:
    """Per question what a player may go on to once it is scored: the step to the next
    question of the path first (its link, or its passage), then the other links."""
    follows = dict(zip(path.ids, path.ids[1:]))
    found: dict[str, list[dict]] = {i: [] for i in path.ids}
    for (a, b), line in passages.items():
        if follows.get(a) == b:
            found[a].append({"target": b, "type": NEXT, "answer": None, "line": line})
    for (a, b), e in path.edges.items():
        found[a].append({"target": b, "type": e["type"], "answer": e["answer"], "line": e["line"]})
    for a, items in found.items():
        items.sort(key=lambda d: (d["target"] != follows.get(a), list(DOOR_ORDER).index(d["type"])))
    return found


DOOR_ORDER = (NEXT, "LEADS_TO", "REPAIRS", "CONTRASTS_WITH", "DEEPENS", SAME_CASE)


TEXTS = ("title", "goal", "opening", "meter", "endings")


def with_texts(campaign: dict, texts: dict) -> dict:
    """A campaign (its `acts` have a `hub`) told with a theme's texts
    (`themes.CampaignTexts`, dumped): the acts' and bridges' by act key. Path and doors
    are not touched. `short` holds the texts of a short campaign, when the theme has them.
    KeyError when the texts lack an act."""
    acts = [{**a, **texts["acts"][a["hub"]]} for a in campaign["acts"]]
    bridges = [texts["bridges"][a["hub"]] for a in campaign["acts"][:-1]]
    told = {k: v for k, v in campaign.items() if k != "short"}
    if short := texts.get("short"):
        told["short"] = {f: short[f] for f in ("opening", "endings", "parts", "acts")}
    return {**told, **{f: texts[f] for f in TEXTS}, "acts": acts, "bridges": bridges}


def hubs_of(act: dict) -> list[str]:
    """The problems of an act; only one of several problems lists them."""
    return list(act.get("hubs") or [act["hub"]])


def shared_hubs(acts: Sequence[dict]) -> list[str]:
    """The problems that share an act: each needs texts of its own in a short campaign."""
    return [h for a in acts if len(hubs_of(a)) > 1 for h in hubs_of(a)]


def picked_acts(
    acts: Sequence[dict], picked: Collection[str], members: Mapping[str, Collection[str]]
) -> list[dict]:
    """The acts a pick of problems leaves, each with its picked problems (`hubs`, the first
    is its key) and their questions in the campaign's order. `members`: each problem's
    questions. A question played in an act that is not picked closes the one of its
    picked problem."""
    allowed = {i for h in picked for i in members.get(h, ())}
    left, moved = [], []
    for a in acts:
        hubs = [h for h in hubs_of(a) if h in picked]
        ids = [i for i in a["question_ids"] if i in allowed]
        if hubs:
            left.append({**a, "hub": hubs[0], "hubs": hubs, "question_ids": ids})
        else:
            moved += ids
    for i in moved:
        for a in left:
            if any(i in members.get(h, ()) for h in a["hubs"]):
                a["question_ids"].append(i)
                break
    return left


def _leads_on(doors_: Sequence[dict], target: str) -> bool:
    """Whether one of a question's doors takes every player to `target`: one about a
    mistake is only for those who made it."""
    return any(d["target"] == target and d["answer"] is None for d in doors_)


def missing_joins(
    acts: Sequence[dict], doors_: Mapping[str, Sequence[dict]], members: Mapping[str, Collection[str]]
) -> list[tuple[str, str]]:
    """The steps inside an act that some pick of problems makes and no door takes, in the
    campaign's order."""
    hubs = [h for a in acts for h in hubs_of(a)]
    found = {
        (a, b)
        for size in range(1, len(hubs))
        for picked in combinations(hubs, size)
        for act in picked_acts(acts, picked, members)
        for a, b in zip(act["question_ids"], act["question_ids"][1:])
        if not _leads_on(doors_.get(a) or (), b)
    }
    at = {i: n for n, i in enumerate(i for a in acts for i in a["question_ids"])}
    return sorted(found, key=lambda step: (at[step[0]], at[step[1]]))


def short_campaign(
    campaign: dict, picked: Collection[str], members: Mapping[str, Collection[str]]
) -> dict | None:
    """A stored campaign for a player who picked only some of its problems: their
    questions and the doors among them, with the short opening and endings. A step no door
    takes gets its line from `joins`. An act played in part is told with its picked
    problems' own texts. A bridge stays only between two whole acts that follow each other
    in the campaign too. A whole act keeps its campaign texts only between such
    neighbours: its intro may lean on the act before and its outro name what the next one
    is about, or, in the last act, say that the goal is reached. Elsewhere it has its texts
    for an act alone (`short.acts`; a campaign loaded before it had any keeps its own). The
    campaign itself when all its problems are picked; None when it has no short texts or
    none of its problems is picked."""
    whole = {a["hub"]: hubs_of(a) for a in campaign["acts"]}
    if all(h in picked for hubs in whole.values() for h in hubs):
        return campaign
    short, left = campaign.get("short"), picked_acts(campaign["acts"], picked, members)
    if not short or not left:
        return None
    place = {h: n for n, a in enumerate(campaign["acts"]) for h in hubs_of(a)}
    complete = [a["hubs"] == hubs_of(campaign["acts"][place[a["hub"]]]) for a in left]
    # Whether each act runs on into the next one as in the whole campaign.
    runs_on = [
        complete[n] and complete[n + 1] and place[b["hub"]] == place[a["hub"]] + 1
        for n, (a, b) in enumerate(zip(left, left[1:]))
    ] + [False]
    acts = []
    for n, (a, full) in enumerate(zip(left, complete)):
        if full:
            led_up_to = runs_on[n - 1] if n else place[a["hub"]] == 0
            if not (led_up_to and runs_on[n]):
                a = {**a, **(short.get("acts") or {}).get(a["hub"], {})}
        else:
            if any(h not in short["parts"] for h in a["hubs"]):
                return None
            parts = [short["parts"][h] for h in a["hubs"]]
            a = {**a, **{f: " ".join(p[f] for p in parts) for f in ("intro", "outro")}}
            if len(parts) == 1:
                a["title"] = parts[0]["title"]
        acts.append(a)
    bridges = [
        (campaign.get("bridges") or [])[place[a["hub"]]] if on else "" for a, on in zip(acts[:-1], runs_on)
    ]
    kept = {i for a in acts for i in a["question_ids"]}
    follows = {a: b for act in acts for a, b in zip(act["question_ids"], act["question_ids"][1:])}
    doors_ = {}
    for i in kept:
        target = follows.get(i)
        items = [
            d
            for d in (campaign.get("doors") or {}).get(i) or []
            if d["target"] in kept and (d["type"] != NEXT or d["target"] == target)
        ]
        if target and not _leads_on(items, target):
            items += [
                {"target": target, "type": NEXT, "answer": None, "line": j["line"]}
                for j in (campaign.get("joins") or {}).get(i) or []
                if j["target"] == target
            ]
        doors_[i] = sorted(items, key=lambda d: d["target"] != target)
    return {
        **campaign,
        "opening": short["opening"],
        "endings": short["endings"],
        "acts": acts,
        "bridges": bridges,
        "doors": doors_,
    }


def stored(finished: dict, texts: dict, id_of: dict[str, str]) -> tuple[dict, list[str]]:
    """What `campaigns` holds of a finished campaign file told with `texts`, for a
    database whose questions have the ids `id_of` (by text hash), and the file's ids no
    question there matches (gone or edited): those leave the path, and so do the doors to
    them. `hashes` is kept by the new ids, so the game can tell when a question is edited
    later. An act of several problems has them all in `hubs`; `hub`, the first, is its
    key and station."""
    here = {i: id_of[h] for i, h in finished["hashes"].items() if h in id_of}
    acts = [
        {**p, "question_ids": [here[i] for i in p["question_ids"] if i in here]} for p in finished["path"]
    ]

    def moved(steps: dict[str, list[dict]]) -> dict[str, list[dict]]:
        return {
            here[a]: [{**d, "target": here[d["target"]]} for d in items if d["target"] in here]
            for a, items in steps.items()
            if a in here
        }

    hashes = {here[i]: h for i, h in finished["hashes"].items() if i in here}
    doc = {
        "domain": finished["domain"],
        "kind": finished["kind"],
        "acts": acts,
        "doors": moved(finished["doors"]),
        "joins": moved(finished.get("joins") or {}),
        "hashes": hashes,
    }
    return with_texts(doc, texts), [i for i in finished["hashes"] if i not in here]
