"""Question notes: reading an old one, checking a raw question and rendering its note."""

import os
import re

from qlib.text import folder_ok, link, md, plain, slug, yq

# Synonym tags merged into one canonical tag (used by normalize_tags.py and
# applied to default tags of new notes).
TAG_SYNONYMS = {
    "applications-and-integration": "applications-integration-orchestration",
    "agent-sdk": "claude-agent-sdk",
    "typescript-sdk": "sdk-typescript",
    "compaction": "context-compaction",
    "context-degradation": "context-window-degradation",
    "context-engineering-strategies": "context-engineering",
    "few-shot-prompting": "few-shot",
    "human-in-the-loop-approvals": "human-in-the-loop",
    "stop-reasons": "stop-reason",
    "structured-outputs": "structured-output",
    "sub-agents": "subagents",
    "tool-result": "tool-results",
    "retry-logic": "retries",
    "batch-api": "message-batches",
    "prompt-caching-mechanics": "prompt-caching",
    "customer-support-agent": "customer-support",
    "privacy": "data-privacy",
    "rollout": "staged-rollout",
}


TEMPLATE_REL = os.path.join("Templates", "Question_Template.md")


def parse_old(text):
    """Return (tags, rating) from an existing note."""
    tags, rating = [], None
    m = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S)
    if m:
        fm = m.group(1)
        tm = re.search(r"^tags:\s*\n((?:\s+- .+\n?)+)", fm + "\n", re.M)
        if tm:
            tags = re.findall(r"^\s+- (.+?)\s*$", tm.group(1), re.M)
        rm = re.search(r"^rating:\s*(\d+)", fm, re.M)
        if rm:
            rating = int(rm.group(1))
    return tags, rating


def default_tags(d):
    scen = d.get("scenario") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    tags = [slug(d["folder"]), scen.get("key") or "", f"domain-{dm.group(1)}" if dm else ""]
    out = []
    for t in tags:
        t = TAG_SYNONYMS.get(t, t)
        if t and t not in out:
            out.append(t)
    return out


REQUIRED = ("id", "section", "folder", "source", "assessment_type", "stem", "explanation", "answers")


def validate(d):
    """Return an error string, or None if the record can be rendered."""
    if not isinstance(d, dict):
        return "not a JSON object"
    for k in REQUIRED:
        if not d.get(k):
            return f"missing '{k}'"
    if not re.fullmatch(r"\w+", str(d["id"])) or re.fullmatch(r"[0-9]+(e[0-9]+)?", str(d["id"]), re.I):
        return "id has unexpected characters or would be read as a number by YAML"
    if not folder_ok(d["folder"]):
        return "folder is not a single plain directory name"
    for k in ("section", "assessment_type"):
        if not isinstance(d[k], str):
            return f"'{k}' must be a string"
    scen = d.get("scenario") or {}
    story = d.get("story") or {}
    for k in ("key", "title"):  # null when no chapter claims the scenario paragraph
        if not isinstance(scen.get(k) or "", str):
            return f"scenario.{k} must be a string"
    if not isinstance(story.get("stage") or "", str):
        return "story.stage must be a string"
    for k in ("objectives", "game"):
        if d.get(k) is not None and not isinstance(d[k], dict):
            return f"'{k}' must be an object or null"
    ans = d["answers"]
    if not isinstance(ans, list) or not all(
        isinstance(a, dict) and a.get("letter") and a.get("text") for a in ans
    ):
        return "answers need 'letter' and 'text'"
    right = [a["letter"] for a in ans if a.get("correct")]
    if not right:
        return "no correct answer"
    cr = d.get("correct_response")
    if cr is not None and sorted(cr) != sorted(right):
        return f"correct_response {cr} disagrees with answers {right}"
    return None


_OPEN = re.compile(r"^<!-- (\w+) -->$")


_PH = re.compile(r'("?)\{\{(\w+)\}\}("?)')


_WHOLE = re.compile(r"\{\{(\w+)\}\}")


IMPACT_CALLOUT = {"success": "success", "partial": "warning", "failure": "failure"}


def _outcome_body(o, misconception):
    """The lines of one strategy's callout (without the leading '> ')."""
    lines = [f"- *{b['kind']}*: {md(b['text'])}" for b in o.get("beats") or [] if plain(b.get("text"))]
    for label, value in (
        ("Consequence", o.get("consequence")),
        ("Finding", o.get("finding")),
        ("Next move", o.get("next_move")),
        ("Why", o.get("reason")),
        ("Misconception", misconception),
    ):
        if plain(value):
            lines += ["", f"**{label}:** {md(value)}"]
    gaps = [md(g) for g in o.get("gaps") or [] if plain(g)]
    if gaps:
        lines += ["", "**Gaps:**"] + [f"- {g}" for g in gaps]
    return "\n".join(lines).strip("\n")


def _explainer_block(d):
    """The "In simple words" callout (`pipeline/steps/explainer.py`); an explainer from
    before 2026-12-24 takes the cause and the result of each wrong answer from the
    question's case. [] without an explainer."""
    e = d.get("explainer")
    if not e:
        return []
    case = d.get("case") or {}
    correct = {a["letter"] for a in d["answers"] if a.get("correct")}

    def cell(text):
        return md(text).replace("|", "\\|").replace("\n", " ")

    def items(lines):
        return "\n".join(f"- {line}" for line in lines)

    table = [
        "| Option | " + " | ".join(cell(t) for t in e["tests"]) + " |",
        "| --- |" + " --- |" * len(e["tests"]),
    ]
    for o in e["options"]:
        name = f"**{o['answer']}** (correct)" if o["answer"] in correct else o["answer"]
        cells = [("✅ " if r["passes"] else "❌ ") + cell(r["result"]) for r in o["results"]]
        table.append(f"| {name} | " + " | ".join(cells) + " |")
    cause = e.get("problem") or case.get("cause")
    if e.get("problem"):
        said = [(o["answer"], o.get("why")) for o in e["options"]]
    else:
        said = [(w["answer"], w["then"]) for w in case.get("if_wrong") or []]
    wrong = [f"**{a}**: {md(text)}" for a, text in said if plain(text) and a not in correct]
    terms = [f"**{md(t['term'])}**: {md(t['meaning'])}" for t in e.get("terms") or []]
    ignore = [md(i) for i in e.get("ignore") or []]
    return [
        {
            "cause": md(cause),
            "fact": md(e.get("fact")),
            "explainer_picture": md(e.get("analogy")),
            "explainer_table": "\n".join(table),
            "if_wrong": items(wrong),
            "trap_letter": e["trap"]["answer"],
            "trap_shared": md(e["trap"]["shared"]),
            "trap_difference": md(e["trap"]["difference"]),
            "terms": items(terms),
            "ignore": items(ignore),
            "explainer_rule": md(e["rule"]),
            "_blocks": {
                "explainer_cause": [{}] if plain(cause) else [],
                "explainer_fact": [{}] if plain(e.get("fact")) else [],
                "explainer_analogy": [{}] if plain(e.get("analogy")) else [],
                "explainer_wrong": [{}] if wrong else [],
                "explainer_terms": [{}] if terms else [],
                "explainer_ignore": [{}] if ignore else [],
            },
        }
    ]


def build_context(d, title, tags, rating):
    story = d.get("story") or {}
    scen = d.get("scenario") or {}
    obj = d.get("objectives") or {}
    game = d.get("game") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    answers = d["answers"]
    correct = [a for a in answers if a.get("correct")]
    misconceptions = {x["answer"]: x for x in obj.get("distractors") or [] if plain(x.get("misconception"))}
    objective_titles = [k["title"] for k in obj.get("keys") or [] if k.get("title")]
    ctx = {
        "id": d["id"],
        "title": title,
        "tags": "\n".join(f"  - {t}" for t in tags),
        "rating": None if rating is None else f"rating: {rating}",
        "domain": d["section"],
        "domain_num": dm.group(1) if dm else "0",
        "category": d["folder"],
        "scenario": scen.get("key") or "",
        "scenario_title": scen.get("title") or "",
        "chapter_link": link(scen.get("title")),
        "stage": story.get("stage") or "",
        "order": "" if story.get("order") is None else str(story["order"]),
        "objective_links": "\n".join(f'  - "{yq(link(t))}"' for t in objective_titles),
        "objectives_inline": ", ".join(link(t) for t in objective_titles),
        "difficulty": "" if obj.get("difficulty") is None else str(obj["difficulty"]),
        "level": obj.get("level") or "",
        "story_win": md(story.get("win")),
        "story_fail": md(story.get("fail")),
        "ask": md(game.get("ask")),
        "rule": md(game.get("rule")),
        "type": d["assessment_type"],
        "correct": "[" + ", ".join(a["letter"] for a in correct) + "]",
        "source": os.path.splitext(d["source"])[0],
        "scenario_paragraph": md(scen.get("paragraph")),
        "stem": md(d["stem"]),
        "answer": "\n".join(f"**{a['letter']}.** {md(a['text'])}" for a in correct),
        "explanation": md(d["explanation"]),
        "story_beat": md(story.get("beat")),
    }
    blocks = {
        "scenario": [{}] if ctx["scenario_paragraph"] else [],
        "story": [{}] if ctx["story_beat"] else [],
        "options": [
            {"letter": a["letter"], "text": md(a["text"]), "mark": "✅" if a.get("correct") else "❌"}
            for a in answers
        ],
        "explainer": _explainer_block(d),
        "feedback": [
            {
                "letter": a["letter"],
                "callout_kind": "success" if a.get("correct") else "failure",
                "callout_label": f"{a['letter']} — " + ("why correct" if a.get("correct") else "why not"),
                "feedback": md(a.get("feedback")),
            }
            for a in answers
            if plain(a.get("feedback"))
        ],
        "misconceptions_section": [{}] if misconceptions else [],
        "misconceptions": [
            {
                "letter": x["answer"],
                "misconception": md(x["misconception"]),
                "confused": f" · confused with {link(x['confused_with_title'])}"
                if x.get("confused_with_title")
                else "",
            }
            for x in misconceptions.values()
        ],
        "outcomes_section": [{}] if game.get("outcomes") else [],
        "outcomes": [
            {
                "letter": o["answer"],
                "label": md(o.get("label")) or "(strategy)",
                "impact": o.get("impact") or "",
                "outcome_kind": IMPACT_CALLOUT.get(o.get("impact"), "note"),
                "outcome_body": _outcome_body(
                    o, (misconceptions.get(o["answer"]) or {}).get("misconception")
                ),
                # The steps the answer would take, as the game shows them before answering.
                "_blocks": {
                    "steps": [{"steps_mermaid": o["steps_mermaid"]}] if o.get("steps_mermaid") else []
                },
            }
            for o in game.get("outcomes") or []
        ],
        "playthrough": [{}] if game else [],
        "rule": [{}] if plain(game.get("rule")) else [],
        "briefing": [
            {"role": p["role"].replace("_", " "), "text": md(p["text"])} for p in game.get("briefing") or []
        ],
        "map": [{"map_mermaid": game["map_mermaid"]}] if game.get("map_mermaid") else [],
        "resolution": [{"resolution_mermaid": game["resolution_mermaid"]}]
        if game.get("resolution_mermaid")
        else [],
        "requirements": [{"requirement": md(r)} for r in game.get("answer_requirements") or []],
        # The payoff of the briefing's analogy, shown after answering.
        "analogy": [{"analogy_payoff": md(game["analogy"])}] if plain(game.get("analogy")) else [],
        "story_lines": [{}] if story.get("win") or story.get("fail") else [],
    }
    return ctx, blocks


def _line(ln, ctx):
    """Render one template line into a list of output lines."""
    m = _WHOLE.fullmatch(ln.strip())
    if m and m.group(1) in ctx:
        v = ctx[m.group(1)]
        return v.split("\n") if v else []
    empty = []

    def sub(mm):
        name = mm.group(2)
        if name not in ctx or ctx[name] is None:
            return mm.group(0)
        v = ctx[name]
        if not v:
            empty.append(name)
        if mm.group(1) and mm.group(3):  # "{{x}}" -> YAML-escaped quoted scalar
            return '"' + yq(v) + '"'
        if ln.startswith(">"):
            v = v.replace("\n", "\n> ")
        return mm.group(1) + v + mm.group(3)

    res = _PH.sub(sub, ln)
    parts = res.split("\n")
    if ln.startswith(">") or empty:
        parts = [p.rstrip() for p in parts]
    return parts


def _render(lines, ctx, blocks):
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        m = _OPEN.match(ln.strip())
        if m:
            name = m.group(1)
            if name not in blocks:
                raise ValueError(f"template block '{name}' is not known")
            close = f"<!-- /{name} -->"
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == close), None)
            if end is None:
                raise ValueError(f"template block '{name}' is not closed")
            for sub_ctx in blocks[name]:
                # An item may carry blocks of its own ("_blocks"), rendered per item.
                inner = {k: v for k, v in sub_ctx.items() if k != "_blocks"}
                out += _render(lines[i + 1 : end], {**ctx, **inner}, {**blocks, **sub_ctx.get("_blocks", {})})
            i = end + 1
            continue
        out += _line(ln, ctx)
        i += 1
    return out


def load_template(vault):
    with open(os.path.join(vault, TEMPLATE_REL), encoding="utf8") as fh:
        return fh.read().replace("\r\n", "\n")


def render_template(tpl, d, title, tags, rating):
    ctx, blocks = build_context(d, title, tags, rating)
    return "\n".join(_render(tpl.split("\n"), ctx, blocks)).rstrip("\n") + "\n"
