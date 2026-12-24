"""Propose typed relations between problem hubs with ICA, into Wiki/relations.json.

Phase 2 of the knowledge graph (`docs/narrative_knowledge_graph_report.md`). The pairs
come from the graph built from the vault (`knowledge.vault.graph_inputs`): for each hub
its nearest others by confusions between them, shared main objectives and a shared
capability-map domain (`knowledge.relations.hub_candidates`). For each pair the model
reads the two hubs (title, summary, synthesis with its contrast block, a few questions
with their correct answers) and returns NONE or one or two relations:
REQUIRES, CONTRASTS_WITH, SAME_PRINCIPLE, LEADS_TO, ADVANCED_OF, each with a why and
evidence question ids from both hubs (`knowledge.relations.hub_reply_errors` is the gate).

Accepted edges are merged as `status: "proposed"` (`relations.merge`: nothing listed
twice, no REQUIRES / ADVANCED_OF cycle; existing edges are never changed), and a NONE
pair is recorded under `unrelated`, so a rerun asks only new pairs (`--recheck` asks
them again). The user reviews the proposals (relation-linker skill: mark `reviewed`,
or delete), then build_wiki.py and push_findings.py.

Usage: uv run python scripts/propose_relations.py [--vault DIR] [--per-hub 4]
           [--hub KEY] [--limit N] [--concurrency 4] [--model M] [--recheck]
           [--dry-run] [--write]
  --dry-run  list the candidate pairs and print the first prompt, ask no model
  --write    merge the proposals into Wiki/relations.json (else print them only)
"""

import argparse
import asyncio
import datetime
import json
import os
import re
import sys
from pathlib import Path

from claude_exam.api.config import get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import relations as kr
from claude_exam.knowledge import vault as kv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlib  # noqa: E402

SYSTEM = (
    "You curate a study wiki for a Claude certification exam (Claude Code, the Claude API, "
    "the Agent SDK, MCP, prompt engineering, tool use, agent design). Its questions are "
    "grouped into problem hubs: a problem that recurs across questions. You say how two "
    "hubs relate, so a learner can walk from one to the other. Be strict: most pairs of "
    "hubs that merely share a topic have NO relation worth a link. Reply with one JSON "
    "object only."
)
SYNTHESIS_CHARS = 1800
QUESTIONS_SHOWN = 4


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vault")
    p.add_argument("--per-hub", type=int, default=4)
    p.add_argument("--hub", help="only pairs of this hub key")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--recheck", action="store_true", help="ask pairs recorded as unrelated again")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--write", action="store_true")
    return p.parse_args(argv)


def clip(text, n):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def hub_text(vault, hub, records):
    """The hub as the model reads it, and the ids of the questions shown."""
    page = Path(vault, qlib.PROBLEMS_DIR, f"{hub['title']}.md")
    synthesis = qlib.hub_synthesis(page.read_text(encoding="utf8")) if page.exists() else ""
    ids = [i for i in hub["question_ids"] if i in records][:QUESTIONS_SHOWN]
    lines = [f"Title: {hub['title']}", f"Summary: {hub['summary'] or '-'}"]
    if hub["see"]:
        lines.append("Principles: " + "; ".join(hub["see"]))
    if synthesis:
        lines.append("Synthesis: " + clip(synthesis, SYNTHESIS_CHARS))
    lines.append(f"Questions ({len(hub['question_ids'])} in all, {len(ids)} shown):")
    for i in ids:
        d = records[i]
        correct = [a["text"] for a in d.get("answers") or [] if a.get("correct")]
        lines.append(f"- [{i}] {clip(d.get('stem') or d.get('question'), 300)}")
        lines.append(f"  Correct: {clip(' / '.join(correct), 240)}")
    return "\n".join(lines), set(ids)


def prompt(cand, a_text, b_text, titles):
    meanings = "\n".join(f"- {t}: {m}" for t, m in kr.HUB_TYPE_MEANINGS.items())
    signals = [f"wrong answers in one hub that would be right in the other: {cand.confusions}"]
    if cand.shared_objectives:
        signals.append(
            "shared main objectives: " + ", ".join(titles.get(o, o) for o in cand.shared_objectives)
        )
    if cand.same_domain:
        signals.append("both sit in the same capability-map domain")
    lo, hi = kr.WHY_WORDS
    return (
        f"HUB A\n{a_text}\n\nHUB B\n{b_text}\n\n"
        "WHAT THE BANK ALREADY SAYS\n" + "\n".join(f"- {s}" for s in signals) + "\n\n"
        f"RELATION TYPES\n{meanings}\n- NONE: no relation a learner would gain from\n\n"
        "WHAT TO RETURN\n"
        "- NONE alone, or one or two relations of different types.\n"
        '- "direction": "A->B" or "B->A" (for CONTRASTS_WITH and SAME_PRINCIPLE it is ignored). '
        "A->B means A is the source: A REQUIRES B, A LEADS_TO B, A ADVANCED_OF B.\n"
        f'- "why": {lo}-{hi} words a learner reads after answering: name what tells the two '
        "apart or what links them, concretely. It is read on each hub's page, so never call a "
        'hub "A" or "B": name each by a short phrase of its problem (for example "a personal '
        'file" vs "a rule loaded at the wrong time"). Do not restate the titles.\n'
        f'- "evidence": 1-{kr.MAX_EVIDENCE} ids of the questions shown, at least one from each hub.\n\n'
        '{"relations": [{"type": "...", "direction": "A->B", "why": "...", "evidence": ["<id>", "<id>"]}]}'
    )


async def ask_pair(llm, model, sem, vault, cand, hubs, records, titles):
    a_text, a_ids = hub_text(vault, hubs[cand.a], records)
    b_text, b_ids = hub_text(vault, hubs[cand.b], records)
    async with sem:
        parsed, _ = await ask_validated(
            llm,
            model,
            prompt(cand, a_text, b_text, titles),
            system=SYSTEM,
            what="relation",
            validate=lambda p: kr.hub_reply_errors(p, a_ids, b_ids),
            label=kr.pair_key(cand.a, cand.b),
        )
    return kr.edges_of_reply(parsed, cand.a, cand.b)


async def main(argv):
    args = parse_args(argv)
    vault = qlib.resolve_vault(args.vault)
    current, errors = qlib.load_relations(vault)
    if errors:
        print("\n".join(errors))
        return 1
    current = current or {"hubs": [], "objectives": [], "extra": {}}
    unrelated = set(current["extra"].get("unrelated") or [])
    related = {kr.pair_key(e["source"], e["target"]) for e in current["hubs"]}

    inputs = kv.graph_inputs(vault)
    g = kg.build_graph(inputs)
    records = kv.records(vault)
    hubs = {p["key"]: p for p in inputs.problems}
    candidates = kr.hub_candidates(g, args.per_hub)
    if args.hub:
        candidates = [c for c in candidates if args.hub in (c.a, c.b)]
    todo = [
        c
        for c in candidates
        if kr.pair_key(c.a, c.b) not in related and (args.recheck or kr.pair_key(c.a, c.b) not in unrelated)
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(
        f"{len(hubs)} hubs, {len(candidates)} candidate pairs, {len(todo)} to ask "
        f"({len(related)} pairs already related, {len(unrelated)} recorded unrelated)"
    )
    if args.dry_run:
        for c in todo:
            print(
                f"  {c.score:>6}  {hubs[c.a]['title']}  <->  {hubs[c.b]['title']}"
                f"  (confusions {c.confusions}, shared objectives {len(c.shared_objectives)}"
                f"{', same domain' if c.same_domain else ''})"
            )
        if todo:
            c = todo[0]
            print(
                "\n--- prompt ---\n"
                + prompt(
                    c,
                    hub_text(vault, hubs[c.a], records)[0],
                    hub_text(vault, hubs[c.b], records)[0],
                    inputs.objective_titles,
                )
            )
        return 0

    llm = build_llm(get_settings())
    sem = asyncio.Semaphore(args.concurrency)
    try:
        results = await asyncio.gather(
            *(ask_pair(llm, args.model, sem, vault, c, hubs, records, inputs.objective_titles) for c in todo),
            return_exceptions=True,
        )
    finally:
        await llm.aclose()

    proposed, failed = [], 0
    for c, result in zip(todo, results):
        title = f"{hubs[c.a]['title']}  <->  {hubs[c.b]['title']}"
        if isinstance(result, Exception):
            failed += 1
            print(f"FAILED   {title}: {str(result)[:200]}")
        elif not result:
            unrelated.add(kr.pair_key(c.a, c.b))
            print(f"NONE     {title}")
        else:
            unrelated.discard(kr.pair_key(c.a, c.b))
            for e in result:
                proposed.append(e)
                print(
                    f"{e['type']:<15} {hubs[e['source']]['title']} -> {hubs[e['target']]['title']}: {e['why']}"
                )
    merged, dropped = kr.merge(current["hubs"], proposed)
    for e, why in dropped:
        print(f"DROPPED  {e['type']} {e['source']} -> {e['target']}: {why}")
    for e in kr.redundant_requires(merged):
        print(
            f"REDUNDANT {e['source']} REQUIRES {e['target']} (a longer path implies it; consider deleting it)"
        )
    added = len(merged) - len(current["hubs"])
    print(
        f"\n{len(todo)} asked: {added} relation(s) proposed, {len(todo) - failed - len({kr.pair_key(e['source'], e['target']) for e in proposed})} none, {failed} failed"
    )
    if args.write:
        current["hubs"] = [{**e, "extra": e.get("extra", {})} for e in merged]
        current["extra"] = {
            **current["extra"],
            "updated": datetime.date.today().isoformat(),
            "unrelated": sorted(unrelated),
        }
        qlib.write_relations_file(os.path.join(vault, qlib.RELATIONS_REL), current)
        print(
            f"written: {qlib.RELATIONS_REL} (review the proposed ones, then build_wiki.py and push_findings.py)"
        )
    else:
        print("nothing written (add --write)")
    return 1 if failed and not added else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
