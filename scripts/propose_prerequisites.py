"""Propose REQUIRES relations between learning objectives with ICA, into Wiki/relations.json.

The learning order of phase 2 (`docs/narrative_knowledge_graph_report.md`; the tiers
of phase 3 come from it). One call per objective: the model reads the objective, a few
of its questions, and the other objectives of the same exam (architect or developer;
`dev-` keys), and names at most three it needs understood first, each with a why
(`knowledge.relations.objective_reply_errors` is the gate). How often the bank's wrong
answers confuse two objectives is shown as a hint, not as a vote.

The replies are joined so that the order stays a DAG: a pair each side names as its
prerequisite is contested and left out (both directions listed for review), and an edge
that would close a cycle is dropped (`relations.merge`). Existing edges are never changed,
and an objective that already has a REQUIRES edge out is not asked again (`--recheck`
asks every one). Proposals are `status: "proposed"`; the user reviews them
(relation-linker skill), then build_wiki.py and push_findings.py.

Usage: uv run python scripts/propose_prerequisites.py [--vault DIR] [--only KEY[,KEY]]
           [--concurrency 4] [--model M] [--recheck] [--dry-run] [--write]
"""

import argparse
import asyncio
import datetime
import os
import re
import sys
from collections import Counter

from claude_exam.api.config import get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.objective_catalog import OBJECTIVES
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import relations as kr
from claude_exam.knowledge import vault as kv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlib  # noqa: E402

SYSTEM = (
    "You order the learning objectives of a Claude certification exam (Claude Code, the "
    "Claude API, the Agent SDK, MCP, prompt engineering, tool use, agent design) so a "
    "learner meets each one after what it builds on. Be strict: name an objective only "
    "when this one cannot be understood without it, not when they merely share a topic. "
    "Many objectives need none. Reply with one JSON object only."
)
QUESTIONS_SHOWN = 3


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vault")
    p.add_argument("--only", default="")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--recheck", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--write", action="store_true")
    return p.parse_args(argv)


def exam_of(key):
    return "developer" if key.startswith("dev-") else "architect"


def clip(text, n):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def prompt(objective, others, stems, confusions):
    lo, hi = kr.WHY_WORDS
    lines = [
        f"OBJECTIVE\n{objective.title} [{objective.key}]\n{objective.statement}",
        "",
        "SOME OF ITS QUESTIONS",
        *[f"- {clip(s, 260)}" for s in stems],
        "",
        "OTHER OBJECTIVES OF THE SAME EXAM - key: title. statement",
        *[f"- {o.key}: {o.title}. {o.statement}" for o in others],
    ]
    if confusions:
        lines += [
            "",
            "HOW OFTEN WRONG ANSWERS MIX IT UP WITH ANOTHER (a hint only: being confused is "
            "not the same as being needed first)",
            *[f"- {k}: {n}" for k, n in confusions.most_common(6)],
        ]
    lines += [
        "",
        "WHAT TO RETURN",
        '- "requires": the objectives above (0 to 3) a learner must understand BEFORE this one '
        "makes sense. An empty list is a good answer.",
        f'- each with "why": {lo}-{hi} words naming what this objective takes from it.',
        "",
        '{"requires": [{"key": "<key>", "why": "..."}]}',
    ]
    return "\n".join(lines)


async def main(argv):
    args = parse_args(argv)
    vault = qlib.resolve_vault(args.vault)
    current, errors = qlib.load_relations(vault)
    if errors:
        print("\n".join(errors))
        return 1
    current = current or {"hubs": [], "objectives": [], "extra": {}}
    done = {e["source"] for e in current["objectives"] if e["type"] == "REQUIRES"}

    g = kg.build_graph(kv.graph_inputs(vault))
    records = kv.records(vault)
    stems = {}
    for d in records.values():
        keys = (d.get("objectives") or {}).get("keys") or []
        if keys:
            stems.setdefault(keys[0]["key"], []).append(d.get("stem") or d.get("question") or "")
    confusions = {}
    for (main, other), n in kg.confusion_pairs(g).items():
        a, b = g.nodes[main]["key"], g.nodes[other]["key"]
        confusions.setdefault(a, Counter())[b] += n
        confusions.setdefault(b, Counter())[a] += n

    only = {k for k in args.only.split(",") if k}
    todo = [o for o in OBJECTIVES if (not only or o.key in only) and (args.recheck or o.key not in done)]
    print(f"{len(OBJECTIVES)} objectives, {len(todo)} to ask ({len(done)} already have prerequisites)")

    def ask_parts(o):
        others = [x for x in OBJECTIVES if x.key != o.key and exam_of(x.key) == exam_of(o.key)]
        same = Counter(
            {k: n for k, n in (confusions.get(o.key) or Counter()).items() if exam_of(k) == exam_of(o.key)}
        )
        sample = stems.get(o.key, [])
        step = max(1, len(sample) // QUESTIONS_SHOWN)
        return others, prompt(o, others, sample[::step][:QUESTIONS_SHOWN], same)

    if args.dry_run:
        if todo:
            print("\n--- prompt ---\n" + ask_parts(todo[0])[1])
        return 0

    llm = build_llm(get_settings())
    sem = asyncio.Semaphore(args.concurrency)

    async def ask(o):
        others, user = ask_parts(o)
        allowed = {x.key for x in others}
        async with sem:
            parsed, _ = await ask_validated(
                llm,
                args.model,
                user,
                system=SYSTEM,
                what="prerequisites",
                validate=lambda p: kr.objective_reply_errors(p, allowed),
                label=o.key,
            )
        return [
            {
                "source": o.key,
                "target": i["key"],
                "type": "REQUIRES",
                "why": re.sub(r"\s+", " ", i["why"]).strip(),
                "evidence": [],
                "status": "proposed",
            }
            for i in parsed["requires"]
        ]

    try:
        results = await asyncio.gather(*(ask(o) for o in todo), return_exceptions=True)
    finally:
        await llm.aclose()

    title = {o.key: o.title for o in OBJECTIVES}
    proposed, failed = [], 0
    for o, result in zip(todo, results):
        if isinstance(result, Exception):
            failed += 1
            print(f"FAILED   {o.title}: {str(result)[:200]}")
            continue
        if not result:
            print(f"NONE     {o.title}")
        for e in result:
            proposed.append(e)
            print(f"REQUIRES {o.title} -> {title[e['target']]}: {e['why']}")
    pairs = {(e["source"], e["target"]) for e in proposed}
    contested = {p for p in pairs if (p[1], p[0]) in pairs}
    for a, b in sorted(p for p in contested if p[0] < p[1]):
        print(f"CONTESTED {title[a]} <-> {title[b]} (each named the other first; left out, decide by hand)")
    merged, dropped = kr.merge(
        current["objectives"], [e for e in proposed if (e["source"], e["target"]) not in contested]
    )
    for e, why in dropped:
        print(f"DROPPED  {title[e['source']]} -> {title[e['target']]}: {why}")
    for e in kr.redundant_requires(merged):
        print(
            f"REDUNDANT {title[e['source']]} -> {title[e['target']]} (a longer path implies it; consider deleting it)"
        )
    added = len(merged) - len(current["objectives"])
    print(
        f"\n{len(todo)} asked: {added} prerequisite(s) proposed, {len(contested) // 2} contested pair(s), {failed} failed"
    )
    if args.write:
        current["objectives"] = [{**e, "extra": e.get("extra", {})} for e in merged]
        current["extra"] = {**current["extra"], "updated": datetime.date.today().isoformat()}
        qlib.write_relations_file(os.path.join(vault, qlib.RELATIONS_REL), current)
        print(
            f"written: {qlib.RELATIONS_REL} (review the proposed ones, then build_wiki.py and push_findings.py)"
        )
    else:
        print("nothing written (add --write)")
    return 1 if failed and not added else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
