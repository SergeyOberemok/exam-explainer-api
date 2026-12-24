"""Draft new story chapters for the developer questions, from the capability map.

Developer questions have no shared scenario paragraph, so they are in no chapter. The
knowledge graph places them through what the vault already curated: a question's first
hub (vault order), the hub's capability-map domain, and a group of neighbouring domains
that becomes one chapter of Copperline's story (`docs/narrative_knowledge_graph_report.md`,
the user's decisions of 2026-12-20).

This prints, per group of domains, how many developer questions it would hold, its
hubs, and a `ScenarioDef(...)` drafted by ICA in the style of the existing chapters
(title, district, intro, outro; no people, no marker: these chapters are placed by
domain, not by a paragraph). Nothing is written: a chapter is what a person approves
into `src/claude_exam/api/scenario_catalog.py`.

Usage: uv run python scripts/propose_dev_chapters.py [DATABASE_URL]
           [--groups "api,cost;eval,output,prompts;..."] [--samples N] [--model M] [--dry-run]
  --groups   domain keys, one group per `;` (default: GROUPS below, from the domain
             pairs the graph links through the developer questions' confusions and
             shared objectives)
  --dry-run  print the groups and the prompt of the first one, ask no model
"""

import argparse
import asyncio
import re
import sys
from collections import Counter

from pymongo import MongoClient

from claude_exam.api.config import database_url, get_settings
from claude_exam.api.kinds import DEVELOPER, kind_of
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.scenario_catalog import COMPANY, COMPANY_INTRO, SCENARIOS
from claude_exam.knowledge import graph as kg

sys.path.insert(0, __file__.rsplit("scripts", 1)[0] + "scripts")
import graph_report  # noqa: E402  (the loader of the graph's records)

# Domains merged into chapters (graph_report 2026-12-20: Leiden at resolution 1.5 on the
# domain graph, with Tool use (36 questions) joined to agents and context, and the
# configuration group split in two). Ordered by the domains' prerequisite tiers.
GROUPS = "api,cost;eval,output,prompts;agents,context,tools;hooks,security,mcp;cc,ci"

SYSTEM = (
    "You write chapters of a game's story. The game teaches the Claude developer exam "
    "through one company. Each chapter is one team of the company with one system to "
    "build on Claude; its questions are the decisions and incidents that team brings to "
    "the player. Write in the voice of the existing chapters: plain, concrete, a little "
    "dry; the intro says which team wants what, in the company's words, and names the "
    "kind of system, never the fixes or the right practices (the player has to find "
    "those); the outro says what is better when the chapter is done. Name no person. "
    "Reply with one JSON object only."
)

KEY_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--groups", default=GROUPS)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def prompt(group: list[dict], hubs: list[tuple[str, int]], stems: list[str]) -> str:
    examples = "\n".join(
        f'- key "{s.key}", title "{s.title}", district "{s.district}"\n  intro: {s.intro}\n  outro: {s.outro}'
        for s in SCENARIOS
    )
    domains = "\n".join(f"- {d['title']}: {d['summary']}" for d in group)
    hub_lines = "\n".join(f"- {title} ({n} questions)" for title, n in hubs)
    stem_lines = "\n".join(f"- {s}" for s in stems)
    return (
        f"COMPANY - {COMPANY}\n{COMPANY_INTRO}\n\n"
        f"EXISTING CHAPTERS (style examples; the new one must not repeat their teams, titles or districts):\n{examples}\n\n"
        f"WHAT THIS CHAPTER'S QUESTIONS ARE ABOUT (capability-map domains):\n{domains}\n\n"
        f"THE PROBLEMS ITS QUESTIONS POSE:\n{hub_lines}\n\n"
        f"SOME OF ITS QUESTIONS (situations only):\n{stem_lines}\n\n"
        "Write one new chapter whose team and system could plausibly bring all of these "
        "questions to the player. Reply as JSON:\n"
        '{"key": "kebab-case, 1-3 words", "title": "2-5 words", "district": "a place on '
        'the company map, 1-3 words", "intro": "at most 55 words", "outro": "at most 25 words"}'
    )


def errors_of(parsed: dict, taken: set[str]) -> list[str]:
    out = []
    for field, most in (("key", 3), ("title", 5), ("district", 3), ("intro", 55), ("outro", 25)):
        value = parsed.get(field)
        if not isinstance(value, str) or not value.strip():
            out.append(f"{field} is missing")
        elif len(value.split()) > most:
            out.append(f"{field} has {len(value.split())} words, at most {most}")
    key = parsed.get("key") or ""
    if isinstance(key, str) and not KEY_PATTERN.match(key):
        out.append("key must be kebab-case")
    for field in ("key", "title", "district"):
        if isinstance(parsed.get(field), str) and parsed[field].lower() in taken:
            out.append(f"{field} {parsed[field]!r} is already used by another chapter")
    return out


def stem(doc: dict) -> str:
    text = " ".join(((doc.get("prompt") or {}).get("question") or "").split())
    return text[:240]


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    db = MongoClient(database_url(args.database_url)).get_default_database()
    g = kg.build_graph(graph_report.load(db))
    cmap = db["capability_map"].find_one({"key": "claude"}) or {}
    domains = {d["key"]: d for d in cmap.get("domains") or []}
    groups = [
        [k.strip() for k in part.split(",") if k.strip()] for part in args.groups.split(";") if part.strip()
    ]
    unknown = [k for grp in groups for k in grp if k not in domains]
    if unknown:
        print(f"unknown domain keys: {', '.join(unknown)} (known: {', '.join(domains)})")
        return 2
    missing = [k for k in domains if not any(k in grp for grp in groups)]

    docs = {str(d["_id"]): d for d in db["examination"].find() if kind_of(d) == DEVELOPER}
    by_domain: dict[str, list[str]] = {}
    for qid in docs:
        q = kg.node("q", qid)
        if q not in g or not (hub := kg.question_hub(g, q)):
            continue
        for cap in kg.targets(g, hub, "PART_OF"):
            for dom in kg.targets(g, cap, "PART_OF"):
                by_domain.setdefault(g.nodes[dom]["key"], []).append(qid)

    taken = {v.lower() for s in SCENARIOS for v in (s.key, s.title, s.district)}
    llm = None if args.dry_run else build_llm(get_settings())
    print(
        f"{len(docs)} developer questions; groups: {len(groups)}"
        + (f"; domains in no group: {', '.join(missing)}" if missing else "")
    )
    try:
        for number, grp in enumerate(groups, 1):
            qids = [q for k in grp for q in by_domain.get(k, [])]
            hubs = Counter(g.nodes[h]["title"] for q in qids for h in kg.targets(g, kg.node("q", q), "POSES"))
            print(
                f"\n=== {number}. {' + '.join(domains[k]['title'] for k in grp)}: {len(qids)} questions, {len(hubs)} hubs"
            )
            for title, n in hubs.most_common():
                print(f"   {n:>3}  {title}")
            step = max(1, len(qids) // args.samples)
            user = prompt(
                [domains[k] for k in grp],
                hubs.most_common(),
                [stem(docs[q]) for q in qids[::step][: args.samples]],
            )
            if args.dry_run:
                if number == 1:
                    print("\n--- prompt ---\n" + user)
                continue
            parsed, _ = await ask_validated(
                llm,
                args.model,
                user,
                system=SYSTEM,
                what="chapter",
                validate=lambda p: errors_of(p, taken),
                label=f"group {number}",
            )
            taken.update(parsed[f].lower() for f in ("key", "title", "district"))
            print(
                "\n    ScenarioDef(\n"
                f'        "{parsed["key"]}", "{parsed["title"]}", "{parsed["district"]}",\n'
                f'        "{parsed["intro"]}",\n'
                f'        "{parsed["outro"]}",\n'
                '        "",  # no marker: placed by domain\n'
                f"        domains=({', '.join(repr(k) for k in grp)},),\n"
                "    ),"
            )
    finally:
        if llm is not None:
            await llm.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
