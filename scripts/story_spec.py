"""A chapter's study spec, in the order the game's route round plays it (read-only).

Usage:
  uv run [--extra rag] python scripts/story_spec.py [DATABASE_URL] --chapter KEY
      [--kind developer] [--max-answers 6] [--vault DIR] [--out FILE] [--export] [--no-similar]

The chapter's questions of one exam (`--kind`, developer by default), in the order an
ordered round with `walk: "route"` serves them (`CardService.route_walk`, the code the game
runs): station by station along the chapter's route (`knowledge/routes.py`: what a problem
needs first, contrast partners next to each other inside a learning tier, then tier, stage,
vault order), each problem's questions in its teaching order (the hub's "What sets each one
apart" list, pushed as its question order), the questions in no problem last.

For each station: its route position, tier, stage, the reviewed relations it has on the
route (with their why), its "Order of checks" and passages (other chapters with the same
problem). For each question: stage and beat (the beat is the question's own case; the
chapter's story is framing), scenario, question and answers, then the key, the explanation,
why each tempting answer fails (the objectives step's misconceptions), the background facts
and the analogy, the hub's line for it, and with the search index (`--extra rag`) its
nearest cases (`similar` on the case text, score >= 0.75). Everything comes from the
database and the vault's `raw/` export: no model call, nothing written but the markdown.

`--out` defaults to `docs/<chapter>-<kind>-story-spec.md`; `--export` also writes it to the
vault's `exports/`. Question exports hold the answer key: this is a study file.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from pymongo import AsyncMongoClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlib  # noqa: E402

from claude_exam.api.config import database_url  # noqa: E402
from claude_exam.api.game.card_findings import CardFindings  # noqa: E402
from claude_exam.api.game.card_repository import CardRepository, Scope  # noqa: E402
from claude_exam.api.game.card_service import CardService  # noqa: E402
from claude_exam.api.game.domain import ASSESSMENT_ANY  # noqa: E402
from claude_exam.api.game.repository import RoundRepository  # noqa: E402
from claude_exam.api import collections as names  # noqa: E402
from claude_exam.api.findings.repository import (  # noqa: E402
    CapabilityMapRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.scenario_catalog import BY_KEY, STAGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIMILAR_MIN = 0.75
RELATION_WORDS = {
    "REQUIRES": ("needs", "is needed by"),
    "ADVANCED_OF": ("is a harder case of", "has a harder case in"),
    "LEADS_TO": ("leads to", "follows from"),
    "CONTRASTS_WITH": ("contrasts with", "contrasts with"),
    "SAME_PRINCIPLE": ("shares its principle with", "shares its principle with"),
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--chapter", required=True)
    p.add_argument("--kind", default="developer")
    p.add_argument("--max-answers", type=int, default=6)
    p.add_argument("--vault", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--export", action="store_true")
    p.add_argument("--no-similar", action="store_true")
    return p.parse_args(argv)


# ---------- reading ----------


def apart_lines(synthesis: str) -> dict[str, str]:
    """The hub's "What sets each one apart" item per linked note title."""
    start = synthesis.find(qlib.APART_HEADING)
    lines = {}
    if start == -1:
        return lines
    for line in synthesis[start + len(qlib.APART_HEADING) :].splitlines():
        if line.startswith("#"):
            break
        m = re.match(r"^\s*-\s*\[\[([^\]|#]+)(?:\|[^\]]*)?\]\](.*)$", line)
        if m:
            lines[m.group(1).strip()] = m.group(2).lstrip(" :").strip()
    return lines


def order_of_checks(synthesis: str) -> str:
    m = re.search(r"^(Order of checks:.*|Rule:.*|Ask which layer fails:.*)$", synthesis, re.M)
    return m.group(1).strip() if m else ""


def explanation(raw: dict) -> str:
    text = (raw.get("explanation") or "").strip()
    return re.split(r"\s*References?:", text)[0].strip()


def nearest(index, raw_of: dict, qid: str, kind: str, chapter: str) -> list[str]:
    from claude_exam.rag.search import similar  # needs --extra rag

    by_title = {r.get("title"): r for r in raw_of.values()}
    out = []
    for hit in similar(index, qid, kind="question", section_kind="case", limit=6):
        if hit.score < SIMILAR_MIN:
            break
        other = by_title.get(hit.title) or {}
        where = ""
        if other.get("kind") != kind or (other.get("scenario") or {}).get("key") != chapter:
            where = (
                f" ({other.get('kind', '?')}, {(other.get('scenario') or {}).get('title') or 'no chapter'})"
            )
        out.append(f"[[{hit.title}]]{where} · {hit.score:.2f}")
    return out


# ---------- writing ----------


def step_block(n: str, raw: dict, stage: str, hub_line: str, near: list[str] | None) -> list[str]:
    story = raw.get("story") or {}
    game = raw.get("game") or {}
    letters = raw.get("correct_response") or []
    multi = raw.get("assessment_type") == "multi-select"
    out = [f"### {n}. {raw.get('title') or raw['id']}", ""]
    tags = [t.split("/", 1)[1] for t in raw.get("tags") or [] if t.startswith("pattern/")]
    meta = [
        f"`{raw['id']}`",
        f"stage **{stage or '?'}**",
        f"difficulty {(raw.get('objectives') or {}).get('difficulty', '?')}",
    ]
    if multi:
        meta.append("multi-select")
    if tags:
        meta.append("patterns: " + ", ".join(tags))
    out += ["- " + " · ".join(meta)]
    objectives = [o.get("title") or o.get("key") for o in (raw.get("objectives") or {}).get("keys") or []]
    if objectives:
        out.append("- **Objectives:** " + "; ".join(objectives))
    if story.get("beat"):
        out.append(f"- **Beat** (key-free, the question's own case): {story['beat']}")
    out += ["", "**Question**", "", (raw.get("question") or "").strip(), ""]
    for a in raw.get("answers") or []:
        out.append(f"- **{a['letter']}.** {a['text']}")
    out += ["", "<details><summary>Answer</summary>", ""]
    correct = [a for a in raw.get("answers") or [] if a["letter"] in letters]
    out.append("**Correct:** " + "; ".join(f"**{a['letter']}.** {a['text']}" for a in correct))
    out += ["", "**Why:** " + explanation(raw), ""]
    tempting = (raw.get("objectives") or {}).get("distractors") or []
    if tempting:
        out.append("**Why the tempting answers fail**")
        for d in tempting:
            if d.get("misconception"):
                out.append(f"- **{d['answer']}.** {d['misconception']}")
        out.append("")
    facts = [b["text"] for b in game.get("briefing") or [] if b.get("role") == "background"]
    if facts:
        out += ["**Facts**", *[f"- {f}" for f in facts], ""]
    if game.get("analogy"):
        out += [f"**Analogy:** {game['analogy']}", ""]
    if hub_line:
        out += [f"**What sets it apart (hub note):** {hub_line}", ""]
    if near:
        out += ["**≈ Nearest cases** (vault `similar`, case text, score ≥ 0.75): " + "; ".join(near), ""]
    out += ["</details>", ""]
    return out


def relation_lines(key: str, links: list[dict], title: dict[str, str]) -> list[str]:
    out = []
    for link in links:
        words = RELATION_WORDS.get(link["type"], (link["type"], link["type"]))
        if link["source"] == key:
            other, word = link["target"], words[0]
        elif link["target"] == key:
            other, word = link["source"], words[1]
        else:
            continue
        out.append(f"- {word} *{title.get(other, other)}*: {link['why']}")
    return out


def mermaid(stations, links, title) -> list[str]:
    node = {s.key: f"s{i + 1}" for i, s in enumerate(stations)}
    out = ["```mermaid", "flowchart LR"]
    for s in stations:
        label = title.get(s.key, s.key).replace('"', "'")
        out.append(f'  {node[s.key]}["{node[s.key][1:]} · {label}"]')
    arrows = {
        "LEADS_TO": "-- leads to -->",
        "REQUIRES": "-- needs -->",
        "ADVANCED_OF": "-- harder case of -->",
        "SAME_PRINCIPLE": "== same principle ==>",
        "CONTRASTS_WITH": "-. contrasts .-",
    }
    for link in links:
        if link["source"] in node and link["target"] in node:
            out.append(f"  {node[link['source']]} {arrows.get(link['type'], '---')} {node[link['target']]}")
    return out + ["```"]


async def build(args: argparse.Namespace) -> str:
    vault = args.vault or qlib.default_vault()
    mongo = AsyncMongoClient(database_url(args.database_url))
    try:
        db = mongo.get_default_database()
        findings = CardFindings(
            ProblemRepository(db[names.PROBLEMS]),
            QuestionFindingsRepository(db[names.QUESTION_FINDINGS]),
            ProblemColourRepository(db[names.PROBLEM_COLOURS]),
            CapabilityMapRepository(db[names.CAPABILITY_MAP]),
            KnowledgeRelationRepository(db[names.KNOWLEDGE_RELATIONS]),
        )
        service = CardService(
            CardRepository(db[names.GAME_QUESTION]), RoundRepository(db[names.ROUNDS]), findings=findings
        )
        scope = Scope(ASSESSMENT_ANY, args.kind, args.max_answers)
        stations, docs = await service.route_walk(args.chapter, scope)
        route = await service.route(args.chapter, scope)
        problems = {p["key"]: p async for p in db[names.PROBLEMS].find({}, {"_id": 0})}
    finally:
        await mongo.close()

    raw_of = {}
    for d in docs:
        path = os.path.join(vault, "raw", f"{d['question_id']}.json")
        with open(path, encoding="utf-8") as fh:
            raw_of[d["question_id"]] = json.load(fh)
    index = None
    if not args.no_similar:
        try:
            from claude_exam.rag.settings import get_rag_settings
            from claude_exam.rag.store import VaultIndex

            rag = get_rag_settings()
            index = VaultIndex(rag.index_path, rag.embed_dims)
        except ImportError:
            print("no search index (run with --extra rag): nearest cases left out", file=sys.stderr)

    chapter = BY_KEY[args.chapter]
    title = {k: p.get("title", k) for k, p in problems.items()}
    station_of: dict[str, str] = {}
    for s in stations:
        for qid in problems.get(s.key, {}).get("question_ids") or []:
            station_of.setdefault(qid, s.key)
    by_station: dict[str, list[str]] = {}
    for d in docs:
        by_station.setdefault(station_of.get(d["question_id"], ""), []).append(d["question_id"])
    # The stage the game serves (the raw export can lag a re-staging until the next export).
    stage_of = {d["question_id"]: d.get("stage") or "" for d in docs}
    stages = Counter(stage_of.values())

    out = [
        "---",
        f'title: "{chapter.title}: {args.kind} questions in route order"',
        "type: study-spec",
        f"chapter: {args.chapter}",
        f"kind: {args.kind}",
        f"questions: {len(docs)}",
        f"stations: {len(stations)}",
        f"generated: {date.today().isoformat()}",
        "source: scripts/story_spec.py (MongoDB game documents, problems, relations; vault raw/)",
        "---",
        "",
        f"# {chapter.title}: the {args.kind} questions in route order",
        "",
        f"*{chapter.intro}*" if getattr(chapter, "intro", "") else "",
        "",
        f"**{len(docs)} {args.kind} questions** of the chapter, in **{len(stations)} stations**, in the order "
        "the game's route round plays them (`POST /v2/game/rounds` with `ordered`, "
        f'`scenario: {args.chapter}`, `walk: "route"`, `kind: {args.kind}`). Stages: '
        + ", ".join(f"{s.key} {stages[s.key]}" for s in STAGES)
        + ".",
        "",
        "## How to use this file",
        "",
        "1. Walk the stations in order. Open each with its relations, its order of checks and passages.",
        "2. For each question show the beat and the question, let the learner answer, then open *Answer*.",
        "3. Use *Why the tempting answers fail* to ask why a wrong option sounds right; *What sets it apart* "
        "to tell the question from its siblings.",
        "",
        "**What is data and what is framing.** Every line comes from the database or the vault. The beat "
        "is written key-free from the question itself, so it keeps the question's own case; the chapter's "
        "story above is framing. Nothing in the knowledge graph links one question to another: the links are "
        "between problems (stations) and objectives; *Nearest cases* are search scores, study aids only. "
        "Win / fail lines and resolutions are off since 2026-12-20.",
        "",
        "## The walk",
        "",
        "| # | Station (problem hub) | Tier | Stage (low median) | Questions | Passages |",
        "|---|---|---|---|---|---|",
    ]
    passages: dict[str, list[str]] = {}
    for p in route.passages:
        passages.setdefault(p.problem, []).append(
            f"{BY_KEY[p.chapter].title if p.chapter in BY_KEY else p.chapter} {p.count}"
        )
    for i, s in enumerate(stations):
        out.append(
            f"| {i + 1} | {title.get(s.key, s.key)} | {s.tier} | {s.stage} | "
            f"{len(by_station.get(s.key, []))} | {', '.join(passages.get(s.key, [])) or '-'} |"
        )
    if by_station.get(""):
        out.append(f"| - | in no problem | | | {len(by_station[''])} | |")
    links = [link.model_dump() for link in route.links]
    out += [
        "",
        "**Order rule** (`knowledge/routes.py`): a problem comes after what it needs (REQUIRES and "
        "ADVANCED_OF put the target first, LEADS_TO the source); a CONTRASTS_WITH partner follows its "
        "station when that skips no learning tier; otherwise tier, stage, vault order. Inside a station: "
        "the hub's *What sets each one apart* list.",
        "",
        "## The relations (reviewed)",
        "",
        *mermaid(stations, links, title),
        "",
    ]

    n = 0
    for i, s in enumerate(stations):
        ids = by_station.get(s.key, [])
        if not ids:
            continue
        synthesis = problems.get(s.key, {}).get("synthesis") or ""
        hub_lines = apart_lines(synthesis)
        out += [
            "---",
            "",
            f"## Station {i + 1}. {title.get(s.key, s.key)}",
            "",
            f"- **Route position {i + 1} of {len(stations)}**, tier {s.tier}, stage {s.stage}, "
            f"{len(ids)} questions.",
        ]
        if problems.get(s.key, {}).get("summary"):
            out.append(f"- **The problem:** {problems[s.key]['summary']}")
        rel = relation_lines(s.key, links, title)
        if rel:
            out += ["- **How it connects:**", *[f"  {r}" for r in rel]]
        checks = order_of_checks(synthesis)
        if checks:
            out.append(f"- **{checks}**")
        if passages.get(s.key):
            out.append(f"- **Passages** (the same problem in other chapters): {', '.join(passages[s.key])}")
        out.append("")
        for qid in ids:
            n += 1
            raw = raw_of[qid]
            near = nearest(index, raw_of, qid, args.kind, args.chapter) if index is not None else None
            out += step_block(f"{n:03d}", raw, stage_of[qid], hub_lines.get(raw.get("title", ""), ""), near)
    if by_station.get(""):
        out += ["---", "", "## In no problem", ""]
        for qid in by_station[""]:
            n += 1
            out += step_block(f"{n:03d}", raw_of[qid], stage_of[qid], "", None)

    out += [
        "---",
        "",
        "## Appendix: ids in walk order",
        "",
        "| # | Station | Stage | Question id | Title |",
        "|---|---|---|---|---|",
    ]
    n = 0
    for i, s in enumerate(stations):
        for qid in by_station.get(s.key, []):
            n += 1
            out.append(f"| {n:03d} | {i + 1} | {stage_of[qid]} | `{qid}` | {raw_of[qid].get('title', '')} |")
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.chapter not in BY_KEY:
        print(f"unknown chapter {args.chapter!r}; one of: {', '.join(BY_KEY)}")
        return 2
    text = asyncio.run(build(args))
    out = Path(args.out or ROOT / "docs" / f"{args.chapter}-{args.kind}-story-spec.md")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    if args.export:
        exported = Path(args.vault or qlib.default_vault()) / "exports" / out.name
        exported.parent.mkdir(exist_ok=True)
        exported.write_text(text, encoding="utf-8")
        print(f"wrote {exported}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
