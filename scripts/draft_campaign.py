"""Order one capability-map domain's questions into a main path, and draft its campaign
with ICA (`knowledge/campaign.py`). Needs its links first (`scripts/link_questions.py`).

The path is computed, without a model. `--draft` asks once for the texts around it and
writes everything to a file for the user to approve; nothing is stored in the database.
`--finish` then splits the approved draft: the path with its doors goes to the campaign
file, which names no company, and the texts go into the theme's file (`api/themes`).

Usage: uv run python scripts/draft_campaign.py [DATABASE_URL] --domain KEY
           [--kind developer] [--acts HUB,HUB,...] [--compare] [--show]
           [--finish FILE.json] [--draft --goal TEXT --meter TEXT] [--dry-run] [--model M] [--out FILE.json]
           [--theme KEY]
  --acts     the acts' order (problem keys); default: the order most links support. A few
             small problems can share an act: a,b+c,d (b is the act's key). With --compare
             it only says which problems share an act
  --goal     what the section is for, one phrase (the user sets it)
  --meter    what the meter shows, one phrase
  --compare  build the path for every order of the acts and rank them (more than 6 acts:
             the order most links support and those one moved act away from it)
  --show     print the path
  --theme    the theme the texts are written for (default: the built-in one)
  --finish   take an approved draft: ask ICA for a line for each step no link joins, write
             the path, every question's doors and the text hashes to --out (default
             data/campaigns/<domain>-<kind>.json) and the texts into the theme, both for
             scripts/load_campaign.py
  --dry-run  print the prompt of --draft; ask no model
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api import collections, themes
from claude_exam.api.config import database_url, get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.scenario_catalog import CHAPTERS, text_hash
from claude_exam.knowledge import campaign as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from link_questions import Linker, load_questions  # noqa: E402
from load_campaign import FILES  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--domain", required=True)
    p.add_argument("--kind", default="developer")
    p.add_argument("--acts")
    p.add_argument("--goal")
    p.add_argument("--meter")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--finish", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--out", type=Path)
    p.add_argument("--theme", default=themes.DEFAULT, choices=themes.theme_keys())
    # Read by the helpers of link_questions.
    p.set_defaults(ids=None, chapter=None, concurrency=1)
    args = p.parse_args(argv)
    if (args.draft or args.dry_run) and not (args.goal and args.meter):
        p.error("--draft needs --goal and --meter")
    return args


def describe(path: cp.Path) -> str:
    steps = path.steps
    kinds = Counter(e["type"] for *_, e in steps if e)
    joins = sum(1 for (_, a), (_, b) in zip(path.acts, path.acts[1:]) if a and b
                and (e := path.edges.get((a[-1], b[0]))) and e["type"] in cp.STEP_VALUE)
    return (f"{sum(kinds.values())}/{len(steps)} steps follow a link ({', '.join(f'{k} {n}' for k, n in kinds.most_common())}); "
            f"{joins}/{len(path.acts) - 1} act changes do; {len(path.backwards)} links run backwards")


def act_groups(spec: str | None, hubs: list[str]) -> dict[str, list[str]]:
    """The problems of each act by its key, in order: from `--acts`, else one act each."""
    groups = [g.split("+") for g in spec.split(",")] if spec else [[h] for h in hubs]
    if sorted(h for g in groups for h in g) != sorted(hubs):
        sys.exit(f"--acts must name exactly: {', '.join(hubs)}")
    return {g[0]: g for g in groups}


def path_entry(hubs: list[str], ids: list[str]) -> dict:
    """An act of the path; `hubs` only when it holds several problems."""
    return {"hub": hubs[0], **({"hubs": hubs} if len(hubs) > 1 else {}), "question_ids": ids}


async def write_texts(
    llm, model: str, theme: themes.Theme, domain: str, goal: str, meter: str,
    path: list[dict], by_id: dict, titles: dict[str, str], dry_run: bool = False,
) -> themes.CampaignTexts | None:
    """The frame texts of a path (`path_entry` items) for a theme, asked of ICA and
    checked against every question. Prints the prompt instead with `dry_run`."""
    chapter = theme.chapters[next(c.key for c in CHAPTERS if domain in c.domains)]
    acts = [{
        "problem": " / ".join(titles[h] for h in p.get("hubs") or [p["hub"]]), "count": len(p["question_ids"]),
        "symptoms": [by_id[i].case["symptom"] for i in p["question_ids"]],
        "learned": [by_id[i].case["fixed"] for i in p["question_ids"]],
    } for p in path]
    system, user = cp.messages(
        theme.company, chapter.model_dump(), goal, meter, acts, schema_skeleton(cp.CampaignReply))
    if dry_run:
        print(f"\n--- prompt ---\n{system}\n\n{user}")
        return None
    act_questions = [[by_id[i] for i in p["question_ids"]] for p in path]
    others = [c for k in themes.theme_keys() if k != theme.key and (c := themes.load_theme(k).company) != theme.company]

    def errors(parsed: dict) -> list[str]:
        named = themes.names_of(json.dumps(parsed, ensure_ascii=False), others)
        return cp.reply_errors(parsed, act_questions) + [f"names {n}, another company" for n in named]

    parsed, meta = await ask_validated(
        llm, model, user, system=system, what="campaign", max_attempts=5, validate=errors,
        schema=cp.CampaignReply, label=domain)
    reply = cp.CampaignReply.model_validate(parsed)
    print(f"{domain}: {meta.attempts} attempt(s), {meta.total_tokens} tokens")
    for hint in cp.hints(reply, act_questions):
        print(f"look at: {hint}")
    keys = [p["hub"] for p in path]
    return themes.CampaignTexts.model_validate({
        **reply.model_dump(include=set(cp.TEXTS)), "ica": meta.model_dump(),
        "acts": dict(zip(keys, (a.model_dump() for a in reply.acts))), "bridges": dict(zip(keys, reply.bridges)),
    })


async def finish(args, questions, edges) -> int:
    draft = json.loads(args.finish.read_text(encoding="utf-8"))
    texts = themes.CampaignTexts.model_validate({**draft["texts"], "status": "approved"})
    by_id = {q.id: q for q in questions}
    ids = [i for a in draft["path"] for i in a["question_ids"]]
    if sorted(ids) != sorted(by_id):
        sys.exit("the draft's path does not hold exactly this section's questions: draft it again")
    path = cp.Path([(a["hub"], a["question_ids"]) for a in draft["path"]],
                   {(e["source"], e["target"]): e for e in edges})
    last = {ids[-1] for _, ids in path.acts}
    # An act change has its bridge.
    pairs = [(by_id[a], by_id[b]) for a, b, e in path.steps if e is None and a not in last]
    passages, meta = {}, None
    if pairs:
        system, user = cp.passage_messages(pairs)
        llm = build_llm(get_settings())
        try:
            parsed, meta = await ask_validated(
                llm, args.model, user, system=system, what="passages", max_attempts=5,
                validate=lambda p: cp.passage_errors(p, pairs), schema=cp.PassagesReply, label=args.domain)
        finally:
            await llm.aclose()
        lines = cp.PassagesReply.model_validate(parsed).lines
        passages = {(a.id, b.id): line.strip() for (a, b), line in zip(pairs, lines)}
    campaign = {
        **{k: draft[k] for k in ("domain", "kind")}, "status": "approved",
        **{k: draft[k] for k in ("goal_brief", "meter_brief", "path")},
        "ica": meta.model_dump() if meta else None,
        "doors": cp.doors(path, passages),
        # A question's id differs between databases; its text hash does not.
        "hashes": {q.id: text_hash(q.doc) for q in questions},
    }
    key = themes.campaign_key(args.domain, args.kind)
    out = args.out or FILES / f"{key}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(campaign, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    theme = themes.load_theme(draft["theme"])
    theme.campaigns[key] = texts
    print(f"{len(passages)} lines, {meta.attempts if meta else 0} attempt(s); wrote {out} and {themes.save_theme(theme)}")
    for (a, b), line in passages.items():
        print(f"- {line}\n    to: {by_id[b].stem[:130]}")
    return 0


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        questions, missing = await load_questions(db, args)
        if missing:
            print(f"{len(missing)} questions have no current case")
        edges = await Linker(db, None, questions, args).edges()
        titles = {p["key"]: p["title"] async for p in db[collections.PROBLEMS].find({})}
        domain = next(d for d in (await db[collections.CAPABILITY_MAP].find_one({}))["domains"] if d["key"] == args.domain)
        hubs = [k for c in domain["capabilities"] for k in c["problem_keys"]]
        # A question of two problems counts under its first, as on the board.
        first = {q.id: next(h for h in hubs if h in q.hubs) for q in questions}
        groups = act_groups(args.acts, [h for h in hubs if h in first.values()])
        key_of = {h: key for key, group in groups.items() for h in group}
        act = {i: key_of[h] for i, h in first.items()}
        for q in questions:
            q.hubs = (act[q.id],)
        hubs = list(groups)
        ranked = cp.act_orders(edges, act, hubs) if args.compare or not args.acts else []
        if args.compare:
            built = [(cross, cp.main_path(questions, edges, order)) for cross, order in ranked]
            for cross, path in built:
                print(f"{cross:+3} | {' > '.join(titles[a][:14] for a, _ in path.acts)} | {describe(path)}")
            return 0
        order = hubs if args.acts else list(ranked[0][1])
        path = cp.main_path(questions, edges, order)
        by_id = {q.id: q for q in questions}
        print(f"{len(path.ids)} questions; {describe(path)}")
        if args.show:
            follows = {b: e for _, b, e in path.steps}
            for n, (hub, ids) in enumerate(path.acts, 1):
                print(f"\nACT {n} {' / '.join(titles[h] for h in groups[hub])} ({len(ids)})")
                for i in ids:
                    e = follows.get(i)
                    print(f"  {e['type'] if e else '-':<15}{i[-5:]} d{by_id[i].difficulty} {by_id[i].stem[:95]}")
        if not (args.draft or args.dry_run or args.finish):
            return 0
        if args.finish:
            return await finish(args, questions, edges)
        entries = [path_entry(groups[hub], ids) for hub, ids in path.acts]
        if args.out:
            # Before the call: its reply must not be lost to a missing folder.
            args.out.parent.mkdir(parents=True, exist_ok=True)
        llm = build_llm(get_settings())
        try:
            texts = await write_texts(
                llm, args.model, themes.load_theme(args.theme), args.domain, args.goal, args.meter,
                entries, by_id, titles, args.dry_run)
        finally:
            await llm.aclose()
        if texts is None:
            return 0
        draft = {
            "domain": args.domain, "kind": args.kind, "theme": args.theme,
            "goal_brief": args.goal, "meter_brief": args.meter, "path": entries,
            "texts": texts.model_dump(),
        }
        if args.out:
            args.out.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"wrote {args.out}")
        print(json.dumps(texts.model_dump(exclude={"ica", "status"}), ensure_ascii=False, indent=2))
        return 0
    finally:
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
