"""Order one capability-map domain's questions into a main path, and draft its campaign
with ICA (`knowledge/campaign.py`). Needs its links first (`scripts/link_questions.py`).

The path is computed, without a model. `--draft` asks once for the texts around it and
writes everything to a file for the user to approve; nothing is stored in the database.
`--finish` then splits the approved draft: the path with its doors goes to the campaign
file, which names no company, and the texts go into the theme's file (`api/themes`).
`--refresh` builds a finished campaign's path and doors again after its links changed.
`--joins` (also the last step of the two) prepares it for a player who picks only some of
its problems: a line for each step such a pick brings together and no door takes.

Usage: uv run python scripts/draft_campaign.py [DATABASE_URL] --domain KEY
           [--kind developer] [--acts HUB,HUB,...] [--compare] [--show]
           [--finish FILE.json] [--draft --goal TEXT --meter TEXT] [--dry-run] [--model M] [--out FILE.json]
           [--theme KEY] [--attempts 5] [--refresh] [--joins]
  --acts     the acts' order (problem keys); default: the order that breaks the fewest
             reviewed REQUIRES / ADVANCED_OF relations, then the one most links support. A few
             small problems can share an act: a,b+c,d (b is the act's key). With --compare
             it only says which problems share an act
  --goal     what the section is for, one phrase (the user sets it)
  --meter    what the meter shows, one phrase
  --compare  build the path for the 12 best act orders and rank them the same way (more
             than 6 acts: the best order and those one moved act away from it)
  --show     print the path
  --theme    the theme the texts are written for (default: the built-in one)
  --finish   take an approved draft: ask ICA for a line for each step no link joins, write
             the path, every question's doors and the text hashes to --out (default
             data/campaigns/<domain>-<kind>.json) and the texts into the theme, both for
             scripts/load_campaign.py
  --refresh  take the campaign file instead of a draft: same acts in the same order, same
             questions in each, no text of any theme touched. The order inside the acts and
             the doors follow the links of today; a line between two unrelated questions
             that still follow each other is kept, only new steps get a new one. Nothing is
             written when nothing changed
  --joins    ask ICA for the lines only a short campaign needs (`joins` in the campaign
             file); those it has and still needs are kept. Path and doors stay as they are
  --attempts how many replies --draft may take to pass its gate; a section of many
             questions needs more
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

from claude_exam.api.catalogs import themes
from claude_exam.api.catalogs.scenarios import CHAPTERS, text_hash
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.knowledge import campaign as cp
from claude_exam.knowledge.path_checks import act_needs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from link_questions import Linker, load_questions
from load_campaign import FILES

# Act orders --compare builds a path for: one path of a large section takes seconds.
COMPARED = 12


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
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--joins", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--out", type=Path)
    p.add_argument("--attempts", type=int, default=5)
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
    joins = sum(
        1
        for (_, a), (_, b) in zip(path.acts, path.acts[1:])
        if a and b and (e := path.edges.get((a[-1], b[0]))) and e["type"] in cp.STEP_VALUE
    )
    return (
        f"{sum(kinds.values())}/{len(steps)} steps follow a link ({', '.join(f'{k} {n}' for k, n in kinds.most_common())}); "
        f"{joins}/{len(path.acts) - 1} act changes do; {len(path.backwards)} links run backwards"
    )


def compare(questions, edges, ranked: list, titles: dict[str, str], needs=()) -> list[str]:
    """One line per act order, best first, for the `COMPARED` best of `ranked`."""
    built = [(cross, cp.main_path(questions, edges, order)) for cross, order in ranked[:COMPARED]]
    return [
        f"{cross:+3} | {' > '.join(titles[a][:14] for a, _ in path.acts)} | "
        f"{len(cp.broken_needs([a for a, _ in path.acts], needs))} needs broken; {describe(path)}"
        for cross, path in built
    ]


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
    llm,
    model: str,
    theme: themes.Theme,
    domain: str,
    goal: str,
    meter: str,
    path: list[dict],
    by_id: dict,
    titles: dict[str, str],
    dry_run: bool = False,
    attempts: int = 5,
) -> themes.CampaignTexts | None:
    """The frame texts of a path (`path_entry` items) for a theme, asked of ICA and
    checked against every question. Prints the prompt instead with `dry_run`."""
    chapter = theme.chapters[next(c.key for c in CHAPTERS if domain in c.domains)]
    acts = [
        {
            "problem": " / ".join(titles[h] for h in p.get("hubs") or [p["hub"]]),
            "count": len(p["question_ids"]),
            "symptoms": [by_id[i].case["symptom"] for i in p["question_ids"]],
            "learned": [by_id[i].case["fixed"] for i in p["question_ids"]],
        }
        for p in path
    ]
    system, user = cp.messages(
        theme.company, chapter.model_dump(), goal, meter, acts, schema_skeleton(cp.CampaignReply)
    )
    if dry_run:
        print(f"\n--- prompt ---\n{system}\n\n{user}")
        return None
    act_questions = [[by_id[i] for i in p["question_ids"]] for p in path]
    others = [
        c
        for k in themes.theme_keys()
        if k != theme.key and (c := themes.load_theme(k).company) != theme.company
    ]

    def errors(parsed: dict) -> list[str]:
        named = themes.names_of(json.dumps(parsed, ensure_ascii=False), others)
        return cp.reply_errors(parsed, act_questions) + [f"names {n}, another company" for n in named]

    parsed, meta = await ask_validated(
        llm,
        model,
        user,
        system=system,
        what="campaign",
        max_attempts=attempts,
        validate=errors,
        schema=cp.CampaignReply,
        label=domain,
    )
    reply = cp.CampaignReply.model_validate(parsed)
    print(f"{domain}: {meta.attempts} attempt(s), {meta.total_tokens} tokens")
    for hint in cp.hints(reply, act_questions):
        print(f"look at: {hint}")
    keys = [p["hub"] for p in path]
    return themes.CampaignTexts.model_validate(
        {
            **reply.model_dump(include=set(cp.TEXTS)),
            "ica": meta.model_dump(),
            "acts": dict(zip(keys, (a.model_dump() for a in reply.acts))),
            "bridges": dict(zip(keys, reply.bridges)),
        }
    )


def lines_of(campaign: dict, questions) -> dict[tuple[str, str], str]:
    """The lines a finished campaign has between unrelated questions, by step, but those
    of a question edited since."""
    same = {q.id for q in questions if campaign["hashes"].get(q.id) == text_hash(q.doc)}
    return {
        (a, d["target"]): d["line"]
        for a, items in campaign["doors"].items()
        for d in items
        if d["type"] == cp.NEXT and {a, d["target"]} <= same
    }


async def ask_lines(args, pairs: list[tuple]) -> tuple[dict[tuple[str, str], str], object]:
    """A line for each step between two unrelated questions, asked of ICA."""
    system, user = cp.passage_messages(pairs)
    llm = build_llm(get_settings())
    try:
        parsed, meta = await ask_validated(
            llm,
            args.model,
            user,
            system=system,
            what="passages",
            max_attempts=5,
            validate=lambda p: cp.passage_errors(p, pairs),
            schema=cp.PassagesReply,
            label=args.domain,
        )
    finally:
        await llm.aclose()
    lines = cp.PassagesReply.model_validate(parsed).lines
    return {(a.id, b.id): line.strip() for (a, b), line in zip(pairs, lines)}, meta


def write_campaign(args, campaign: dict) -> Path:
    out = args.out or FILES / f"{themes.campaign_key(args.domain, args.kind)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(campaign, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


async def add_joins(args, questions, members: dict[str, list[str]], campaign: dict) -> int:
    """Give a finished campaign the lines a pick of its problems needs (`cp.missing_joins`),
    into its `joins`; those it has are kept while they are needed."""
    by_id = {q.id: q for q in questions}
    steps = cp.missing_joins(campaign["path"], campaign["doors"], members)
    if gone := {i for step in steps for i in step} - set(by_id):
        sys.exit(f"questions without a current case, or gone: {', '.join(sorted(gone))}")
    same = {i for i, q in by_id.items() if campaign["hashes"].get(i) == text_hash(q.doc)}
    had = {(a, d["target"]): d["line"] for a, items in (campaign.get("joins") or {}).items() for d in items}
    lines = {s: had[s] for s in steps if s in had and set(s) <= same}
    asked = [s for s in steps if s not in lines]
    if asked:
        found, meta = await ask_lines(args, [(by_id[a], by_id[b]) for a, b in asked])
        lines |= found
        print(f"{args.domain}: {meta.attempts} attempt(s), {meta.total_tokens} tokens")
    joins: dict[str, list[dict]] = {}
    for a, b in steps:
        joins.setdefault(a, []).append({"target": b, "line": lines[a, b]})
    if joins == campaign.get("joins"):
        print(f"{args.domain}: joins unchanged, {len(steps)} lines")
        return 0
    print(
        f"{args.domain}: {len(steps)} joins, {len(asked)} new; wrote {write_campaign(args, {**campaign, 'joins': joins})}"
    )
    for a, b in asked:
        print(f"- {lines[a, b]}\n    to: {by_id[b].stem[:130]}")
    return 0


async def finish(args, questions, edges, draft: dict, kept: dict[tuple[str, str], str] | None = None) -> int:
    """Write the campaign file of an approved draft, and its texts, when it brings any,
    into the theme. `kept` are lines to use again."""
    texts = (
        themes.CampaignTexts.model_validate({**draft["texts"], "status": "approved"})
        if "texts" in draft
        else None
    )
    by_id = {q.id: q for q in questions}
    ids = [i for a in draft["path"] for i in a["question_ids"]]
    if sorted(ids) != sorted(by_id):
        sys.exit("the draft's path does not hold exactly this section's questions: draft it again")
    path = cp.Path(
        [(a["hub"], a["question_ids"]) for a in draft["path"]], {(e["source"], e["target"]): e for e in edges}
    )
    last = {ids[-1] for _, ids in path.acts}
    # An act change has its bridge.
    steps = [(a, b) for a, b, e in path.steps if e is None and a not in last]
    passages, meta = {s: kept[s] for s in steps if s in (kept or {})}, None
    pairs = [(by_id[a], by_id[b]) for a, b in steps if (a, b) not in passages]
    if pairs:
        found, meta = await ask_lines(args, pairs)
        passages |= found
    campaign = {
        **{k: draft[k] for k in ("domain", "kind")},
        "status": "approved",
        **{k: draft[k] for k in ("goal_brief", "meter_brief", "path")},
        "ica": meta.model_dump() if meta else draft.get("ica"),
        "doors": cp.doors(path, passages),
        # A question's id differs between databases; its text hash does not.
        "hashes": {q.id: text_hash(q.doc) for q in questions},
        # Checked against the new path by `add_joins`.
        **({"joins": draft["joins"]} if "joins" in draft else {}),
    }
    key = themes.campaign_key(args.domain, args.kind)
    new = {(a.id, b.id) for a, b in pairs}
    out = write_campaign(args, campaign)
    print(f"{len(passages)} lines, {len(new)} new, {meta.attempts if meta else 0} attempt(s); wrote {out}")
    if texts:
        theme = themes.load_theme(draft["theme"])
        theme.campaigns[key] = texts
        print(f"wrote {themes.save_theme(theme)}")
    for (a, b), line in passages.items():
        if (a, b) in new:
            print(f"- {line}\n    to: {by_id[b].stem[:130]}")
    return 0


def unchanged(campaign: dict, path: cp.Path, questions) -> bool:
    """Whether a campaign file already has this path, these links and these texts."""

    def linked(doors: dict) -> dict:
        return {a: [d for d in items if d["type"] != cp.NEXT] for a, items in doors.items()}

    return (
        [a["question_ids"] for a in campaign["path"]] == [ids for _, ids in path.acts]
        and linked(campaign["doors"]) == linked(cp.doors(path, {}))
        and campaign["hashes"] == {q.id: text_hash(q.doc) for q in questions}
    )


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    campaign, file = None, FILES / f"{themes.campaign_key(args.domain, args.kind)}.json"
    if args.refresh or args.joins:
        campaign = json.loads(file.read_text(encoding="utf-8"))
        args.acts = ",".join("+".join(a.get("hubs") or [a["hub"]]) for a in campaign["path"])
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        questions, missing = await load_questions(db, args)
        if missing:
            print(f"{len(missing)} questions have no current case")
        members: dict[str, list[str]] = {}
        for q in questions:
            for h in q.hubs:
                members.setdefault(h, []).append(q.id)
        if args.joins:
            return await add_joins(args, questions, members, campaign)
        edges = await Linker(db, None, questions, args).edges()
        titles = {p["key"]: p["title"] async for p in db[collections.PROBLEMS].find({})}
        domain = next(
            d
            for d in (await db[collections.CAPABILITY_MAP].find_one({}))["domains"]
            if d["key"] == args.domain
        )
        hubs = [k for c in domain["capabilities"] for k in c["problem_keys"]]
        # A question of two problems counts under its first, as on the board.
        first = {q.id: next(h for h in hubs if h in q.hubs) for q in questions}
        groups = act_groups(args.acts, [h for h in hubs if h in first.values()])
        key_of = {h: key for key, group in groups.items() for h in group}
        act = {i: key_of[h] for i, h in first.items()}
        for q in questions:
            q.hubs = (act[q.id],)
        hubs = list(groups)
        needs = act_needs(await db[collections.KNOWLEDGE_RELATIONS].find_one({"key": "claude"}), groups)
        ranked = cp.act_orders(edges, act, hubs, needs) if args.compare or not args.acts else []
        if args.compare:
            print("\n".join(compare(questions, edges, ranked, titles, needs)))
            return 0
        order = hubs if args.acts else list(ranked[0][1])
        path = cp.main_path(questions, edges, order)
        by_id = {q.id: q for q in questions}
        print(f"{len(path.ids)} questions; {describe(path)}")
        for first, then in sorted(cp.broken_needs(order, needs)):
            print(f"act order: {titles[then]} comes before {titles[first]}, which it needs")
        if args.show:
            follows = {b: e for _, b, e in path.steps}
            for n, (hub, ids) in enumerate(path.acts, 1):
                print(f"\nACT {n} {' / '.join(titles[h] for h in groups[hub])} ({len(ids)})")
                for i in ids:
                    e = follows.get(i)
                    print(
                        f"  {e['type'] if e else '-':<15}{i[-5:]} d{by_id[i].difficulty} {by_id[i].stem[:95]}"
                    )
        entries = [path_entry(groups[hub], ids) for hub, ids in path.acts]
        if campaign:
            if unchanged(campaign, path, questions):
                print("nothing changed")
            else:
                await finish(
                    args, questions, edges, {**campaign, "path": entries}, lines_of(campaign, questions)
                )
                campaign = json.loads((args.out or file).read_text(encoding="utf-8"))
            return await add_joins(args, questions, members, campaign)
        if not (args.draft or args.dry_run or args.finish):
            return 0
        if args.finish:
            await finish(args, questions, edges, json.loads(args.finish.read_text(encoding="utf-8")))
            return await add_joins(
                args, questions, members, json.loads((args.out or file).read_text(encoding="utf-8"))
            )
        if args.out:
            # Before the call: its reply must not be lost to a missing folder.
            args.out.parent.mkdir(parents=True, exist_ok=True)
        llm = build_llm(get_settings())
        try:
            texts = await write_texts(
                llm,
                args.model,
                themes.load_theme(args.theme),
                args.domain,
                args.goal,
                args.meter,
                entries,
                by_id,
                titles,
                args.dry_run,
                args.attempts,
            )
        finally:
            await llm.aclose()
        if texts is None:
            return 0
        draft = {
            "domain": args.domain,
            "kind": args.kind,
            "theme": args.theme,
            "goal_brief": args.goal,
            "meter_brief": args.meter,
            "path": entries,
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
