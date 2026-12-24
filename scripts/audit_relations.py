"""Audit the curated relations of Wiki/relations.json with ICA: how accurate are they?

Three probes, none of which sees what the review decided before it answers:

- **rejudge** (hub edges): the pair is asked again with the proposal prompt of
  `propose_relations.py`, the hubs in random order and the stored edge not shown. The
  reply is compared with the stored edge (`relations.rejudge_verdict`): AGREE,
  TYPE_DIFFERS, DIRECTION_FLIPPED or MODEL_SAYS_NONE.
- **grounding** (every edge): the stored claim (type, ends, why) with its evidence
  questions (hub edges: their stem, correct answer and explanation) or, for an objective
  edge, a few questions of each objective; the model says whether they show it
  (`supported` yes / partly / no, with a reason).
- **direction** (objective REQUIRES): "must a learner understand Y before X?" asked both
  ways (`relations.direction_verdict`): AGREE, BOTH, REVERSED or NOT_NEEDED.

Accuracy here is agreement: the share of edges the blind rejudge, the grounding and
the direction probe all back. A disagreement is a question for the review (the
relation-linker skill), not a verdict: Claude reads the notes and the user decides; this
script never changes an edge. A stronger model (`--model`) than the one that proposed
the edges makes the rejudge more independent.

Writes nothing to the vault or the database; `--json PATH` saves the results.

Usage: uv run python scripts/audit_relations.py [--vault DIR] [--side hubs|objectives|both]
           [--status reviewed|proposed|all] [--only KEY[,KEY]] [--probes rejudge,grounding,direction]
           [--limit N] [--concurrency 4] [--model M] [--seed 7] [--json PATH] [--dry-run]
  --dry-run  list the edges and print one prompt of each probe, ask no model
"""

import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter

from claude_exam.api.config import get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL
from claude_exam.api.objective_catalog import BY_KEY as OBJECTIVE_BY_KEY
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import relations as kr
from claude_exam.knowledge import vault as kv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import propose_relations as pr  # noqa: E402
import qlib  # noqa: E402

GROUNDING_SYSTEM = (
    "You check a study wiki for a Claude certification exam (Claude Code, the Claude API, "
    "the Agent SDK, MCP, prompt engineering, tool use, agent design). A curator linked two "
    "of its items with a typed relation. You judge only from the questions shown whether "
    "they show that relation; a plausible link they do not show is 'partly' or 'no'. "
    "Reply with one JSON object only."
)
DIRECTION_SYSTEM = (
    "You order the learning objectives of a Claude certification exam so a learner meets "
    "each after what it builds on. Be strict: say an objective is needed first only when "
    "the other cannot be understood without it, not when they merely share a topic. Reply "
    "with one JSON object only."
)
QUESTIONS_PER_OBJECTIVE = 3
HUB_MEANINGS = {  # the hub types read with the ends named, not A and B
    "REQUIRES": "understanding the fix of '{s}' needs '{t}' understood first",
    "CONTRASTS_WITH": "'{s}' and '{t}' look alike (the same symptom or setting) but need different fixes",
    "SAME_PRINCIPLE": "one general rule fixes both '{s}' and '{t}', though they look different",
    "LEADS_TO": "applying the fix of '{s}' commonly opens the problem of '{t}' next",
    "ADVANCED_OF": "'{s}' is a harder, more specific case of '{t}'",
}


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vault")
    p.add_argument("--side", choices=("hubs", "objectives", "both"), default="both")
    p.add_argument("--status", choices=("reviewed", "proposed", "all"), default="reviewed")
    p.add_argument("--only", default="", help="only edges naming one of these keys")
    p.add_argument("--probes", default="rejudge,grounding,direction")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=7, help="the A/B order of the rejudge")
    p.add_argument("--json", dest="json_path")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def question_text(d: dict) -> str:
    correct = [a["text"] for a in d.get("answers") or [] if a.get("correct")]
    return (
        f"- [{d['id']}] {pr.clip(d.get('stem') or d.get('question'), 400)}\n"
        f"  Correct: {pr.clip(' / '.join(correct), 240)}\n"
        f"  Explanation: {pr.clip(d.get('explanation'), 400)}"
    )


def objective_text(key: str, stems: dict[str, list[dict]]) -> str:
    o = OBJECTIVE_BY_KEY.get(key)
    head = f"{o.title} [{key}]: {o.statement}" if o else key
    sample = stems.get(key, [])
    step = max(1, len(sample) // QUESTIONS_PER_OBJECTIVE)
    lines = [head, "Some of its questions:"]
    lines += [
        f"- {pr.clip(d.get('stem') or d.get('question'), 260)}"
        for d in sample[::step][:QUESTIONS_PER_OBJECTIVE]
    ]
    return "\n".join(lines)


def grounding_prompt(side: str, e: dict, hubs: dict, records: dict, stems: dict) -> str:
    lo, hi = kr.AUDIT_REASON_WORDS
    if side == "hubs":
        s, t = hubs[e["source"]], hubs[e["target"]]
        claim = HUB_MEANINGS[e["type"]].format(s=s["title"], t=t["title"])
        shown = [records[i] for i in e.get("evidence") or [] if i in records]
        body = (
            f"PROBLEM '{s['title']}': {s['summary'] or '-'}\n"
            f"PROBLEM '{t['title']}': {t['summary'] or '-'}\n\n"
            f"CLAIMED RELATION ({e['type']}): {claim}.\n"
            f"The curator's reason: {e['why']}\n\n"
            "EVIDENCE QUESTIONS\n" + ("\n".join(question_text(d) for d in shown) or "(none)")
        )
    else:
        body = (
            f"OBJECTIVE '{_title(e['source'])}'\n{objective_text(e['source'], stems)}\n\n"
            f"OBJECTIVE '{_title(e['target'])}'\n{objective_text(e['target'], stems)}\n\n"
            f"CLAIMED RELATION (REQUIRES): a learner must understand '{_title(e['target'])}' "
            f"before '{_title(e['source'])}' makes sense.\n"
            f"The curator's reason: {e['why']}"
        )
    return (
        body + "\n\nWHAT TO RETURN\n"
        '- "supported": "yes" when what is shown makes the claim and the reason clearly true, '
        '"partly" when only some of it holds or it is plausible but not shown, "no" when it '
        "does not hold or the type is the wrong one.\n"
        f'- "reason": {lo}-{hi} words: what in the questions decides it.\n\n'
        '{"supported": "...", "reason": "..."}'
    )


def _title(key: str) -> str:
    o = OBJECTIVE_BY_KEY.get(key)
    return o.title if o else key


def direction_prompt(x: str, y: str, stems: dict) -> str:
    """Asked both ways, so the objectives are named by title (letters would swap meaning
    between the two asks and make the reasons hard to read side by side)."""
    lo, hi = kr.AUDIT_REASON_WORDS
    tx, ty = _title(x), _title(y)
    return (
        f"OBJECTIVE '{tx}'\n{objective_text(x, stems)}\n\nOBJECTIVE '{ty}'\n{objective_text(y, stems)}\n\n"
        f"QUESTION\nMust a learner understand '{ty}' before '{tx}' can make sense?\n\n"
        "WHAT TO RETURN\n"
        f"- \"needed\": true only when '{tx}' cannot be understood without '{ty}'; false when "
        f"they merely share a topic, or when it is '{ty}' that builds on '{tx}'.\n"
        f'- "reason": {lo}-{hi} words; name the objectives by their titles.\n\n'
        '{"needed": true, "reason": "..."}'
    )


async def ask(llm, model, sem, user, system, what, validate, label):
    async with sem:
        parsed, _ = await ask_validated(
            llm, model, user, system=system, what=what, validate=validate, label=label
        )
    return parsed


async def rejudge(llm, model, sem, vault, e, hubs, records, titles, candidates, rng_swap):
    a, b = (e["target"], e["source"]) if rng_swap else (e["source"], e["target"])
    cand = candidates.get(kr.pair_key(a, b)) or kr.Candidate(a, b, 0.0)
    cand = kr.Candidate(a, b, cand.score, cand.confusions, cand.shared_objectives, cand.same_domain)
    a_text, a_ids = pr.hub_text(vault, hubs[a], records)
    b_text, b_ids = pr.hub_text(vault, hubs[b], records)
    parsed = await ask(
        llm,
        model,
        sem,
        pr.prompt(cand, a_text, b_text, titles),
        pr.SYSTEM,
        "relation",
        lambda p: kr.hub_reply_errors(p, a_ids, b_ids),
        kr.pair_key(a, b),
    )
    found = kr.edges_of_reply(parsed, a, b)
    return {
        "verdict": kr.rejudge_verdict(e, found),
        "found": [f"{f['source']} {f['type']} {f['target']}: {f['why']}" for f in found],
    }


async def audit_edge(llm, model, sem, probes, side, e, ctx):
    out = {
        "side": side,
        "source": e["source"],
        "target": e["target"],
        "type": e["type"],
        "status": e.get("status", "proposed"),
        "why": e.get("why", ""),
    }
    jobs = {}
    if "rejudge" in probes and side == "hubs":
        jobs["rejudge"] = rejudge(
            llm,
            model,
            sem,
            ctx["vault"],
            e,
            ctx["hubs"],
            ctx["records"],
            ctx["titles"],
            ctx["candidates"],
            ctx["swap"](e),
        )
    if "grounding" in probes:
        jobs["grounding"] = ask(
            llm,
            model,
            sem,
            grounding_prompt(side, e, ctx["hubs"], ctx["records"], ctx["stems"]),
            GROUNDING_SYSTEM,
            "grounding",
            kr.grounding_errors,
            f"{e['source']}>{e['target']}",
        )
    if "direction" in probes and side == "objectives" and e["type"] == "REQUIRES":
        jobs["forward"] = ask(
            llm,
            model,
            sem,
            direction_prompt(e["source"], e["target"], ctx["stems"]),
            DIRECTION_SYSTEM,
            "direction",
            kr.needed_errors,
            f"{e['source']}>{e['target']}",
        )
        jobs["backward"] = ask(
            llm,
            model,
            sem,
            direction_prompt(e["target"], e["source"], ctx["stems"]),
            DIRECTION_SYSTEM,
            "direction",
            kr.needed_errors,
            f"{e['target']}>{e['source']}",
        )
    results = dict(zip(jobs, await asyncio.gather(*jobs.values(), return_exceptions=True)))
    errors = {k: str(v)[:200] for k, v in results.items() if isinstance(v, Exception)}
    if errors:
        out["errors"] = errors
    if isinstance(results.get("rejudge"), dict):
        out["rejudge"] = results["rejudge"]
    if isinstance(results.get("grounding"), dict):
        out["grounding"] = {
            "supported": results["grounding"]["supported"],
            "reason": results["grounding"]["reason"],
        }
    fwd, bwd = results.get("forward"), results.get("backward")
    if isinstance(fwd, dict) and isinstance(bwd, dict):
        out["direction"] = {
            "verdict": kr.direction_verdict(fwd["needed"], bwd["needed"]),
            "forward": fwd["reason"],
            "backward": bwd["reason"],
        }
    return out


def backed(r: dict) -> bool | None:
    """Every probe that answered backs the edge (None when none answered)."""
    votes = []
    if "rejudge" in r:
        votes.append(r["rejudge"]["verdict"] == "AGREE")
    if "grounding" in r:
        votes.append(r["grounding"]["supported"] == "yes")
    if "direction" in r:
        votes.append(r["direction"]["verdict"] == "AGREE")
    return all(votes) if votes else None


def report(results: list[dict]) -> None:
    for side in ("hubs", "objectives"):
        rows = [r for r in results if r["side"] == side]
        if not rows:
            continue
        print(f"\n{side}: {len(rows)} edges")
        for probe, field in (("rejudge", "verdict"), ("grounding", "supported"), ("direction", "verdict")):
            counts = Counter(r[probe][field] for r in rows if probe in r)
            if counts:
                print(f"  {probe:<10} " + ", ".join(f"{k} {n}" for k, n in counts.most_common()))
        votes = [b for r in rows if (b := backed(r)) is not None]
        if votes:
            print(
                f"  backed by every probe: {sum(votes)} of {len(votes)} ({100 * sum(votes) / len(votes):.0f}%)"
            )
        failed = sum(1 for r in rows if r.get("errors"))
        if failed:
            print(f"  failed asks: {failed} edges (rerun with --only)")
    doubts = [r for r in results if backed(r) is False]
    if doubts:
        print(f"\nfor the review ({len(doubts)}): an edge a probe does not back")
    for r in doubts:
        print(f"\n  {r['source']} -{r['type']}-> {r['target']}  [{r['status']}]")
        print(f"    why: {r['why']}")
        if "rejudge" in r and r["rejudge"]["verdict"] != "AGREE":
            print(
                f"    rejudge {r['rejudge']['verdict']}: "
                + ("; ".join(r["rejudge"]["found"]) or "no relation")
            )
        if "grounding" in r and r["grounding"]["supported"] != "yes":
            print(f"    grounding {r['grounding']['supported']}: {r['grounding']['reason']}")
        if "direction" in r and r["direction"]["verdict"] != "AGREE":
            d = r["direction"]
            print(f"    direction {d['verdict']}: forward: {d['forward']} | backward: {d['backward']}")


async def main(argv):
    args = parse_args(argv)
    probes = {p for p in args.probes.split(",") if p}
    unknown = probes - {"rejudge", "grounding", "direction"}
    if unknown:
        print(f"unknown probe(s): {', '.join(sorted(unknown))}")
        return 2
    vault = qlib.resolve_vault(args.vault)
    current, errors = qlib.load_relations(vault)
    if errors:
        print("\n".join(errors))
        return 1
    if not current:
        print(f"no {qlib.RELATIONS_REL} in the vault")
        return 1

    inputs = kv.graph_inputs(vault)
    g = kg.build_graph(inputs)
    records = kv.records(vault)
    hubs = {p["key"]: p for p in inputs.problems}
    stems: dict[str, list[dict]] = {}
    for d in records.values():
        keys = (d.get("objectives") or {}).get("keys") or []
        if keys:
            stems.setdefault(keys[0]["key"], []).append(d)
    rng = random.Random(args.seed)
    swaps: dict[tuple, bool] = {}
    ctx = {
        "vault": vault,
        "hubs": hubs,
        "records": records,
        "stems": stems,
        "titles": inputs.objective_titles,
        "candidates": {kr.pair_key(c.a, c.b): c for c in kr.hub_candidates(g, per_hub=len(hubs))},
        "swap": lambda e: swaps.setdefault((e["source"], e["target"], e["type"]), rng.random() < 0.5),
    }
    only = {k for k in args.only.split(",") if k}
    sides = ("hubs", "objectives") if args.side == "both" else (args.side,)
    todo = [
        (side, e)
        for side in sides
        for e in current[side]
        if (args.status == "all" or e.get("status", "proposed") == args.status)
        and (not only or e["source"] in only or e["target"] in only)
        and (side == "objectives" or (e["source"] in hubs and e["target"] in hubs))
    ]
    if args.limit:
        todo = todo[: args.limit]
    asks = sum(
        (
            ("rejudge" in probes and s == "hubs")
            + ("grounding" in probes)
            + 2 * ("direction" in probes and s == "objectives" and e["type"] == "REQUIRES")
        )
        for s, e in todo
    )
    print(f"{len(todo)} edges to audit ({', '.join(sorted(probes))}), {asks} asks, model {args.model}")
    if args.dry_run:
        for side, e in todo:
            print(f"  {side:<10} {e['source']} -{e['type']}-> {e['target']}  [{e.get('status', 'proposed')}]")
        hub = next((e for s, e in todo if s == "hubs"), None)
        obj = next((e for s, e in todo if s == "objectives"), None)
        if hub:
            print("\n--- grounding prompt (hub) ---\n" + grounding_prompt("hubs", hub, hubs, records, stems))
        if obj:
            print(
                "\n--- direction prompt (objective) ---\n"
                + direction_prompt(obj["source"], obj["target"], stems)
            )
        return 0

    llm = build_llm(get_settings())
    sem = asyncio.Semaphore(args.concurrency)
    try:
        results = await asyncio.gather(
            *(audit_edge(llm, args.model, sem, probes, s, e, ctx) for s, e in todo)
        )
    finally:
        await llm.aclose()
    report(results)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"model": args.model, "probes": sorted(probes), "results": results},
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(f"\nsaved: {args.json_path}")
    print("\nnothing written to the vault or the database; review the doubts with the relation-linker skill")
    return 1 if any(r.get("errors") for r in results) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
