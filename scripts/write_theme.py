"""Write a theme with ICA: the same game told at another company. First the company and
its chapters (`knowledge/theme_draft.py`), then the frame texts of every campaign in
`data/campaigns/` (`knowledge/campaign.py`), on the path and doors they already have, and
the short texts of each, for a player who picks only some of its problems (`short`), and
last each act's texts for when it is played without its neighbours (`short.acts`).

It writes `src/claude_exam/api/themes/<key>.json` as `proposed` and nothing else; what the
file already holds is kept, so a rerun writes only what is missing (a campaign added
later). Read it, set every "status" to "approved", then
`scripts/load_campaign.py --theme KEY` makes the game show it.

Usage: uv run python scripts/write_theme.py [DATABASE_URL] --key KEY [--brief TEXT]
           [--only-chapters] [--campaigns KEY,KEY] [--attempts 5] [--model M] [--dry-run] [--out FILE]
  --brief          who the company is, one or two sentences (needed for a new theme)
  --only-chapters  the company and chapters, not the campaigns
  --campaigns      only these campaigns (`<domain>-<kind>`)
  --attempts       how many replies the short texts may take to pass their gate
  --dry-run        print the prompts; ask no model, write nothing
  --out FILE       write there instead, for a trial

Check `scripts/ica_health.py` first.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api.catalogs import themes
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.core.errors import ApiError
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.knowledge import campaign as cp
from claude_exam.knowledge import theme_draft as td

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from draft_campaign import write_texts
from link_questions import load_questions
from load_campaign import campaign_files


async def section_of(db, campaign: dict) -> tuple[list[dict], list, dict[str, str]]:
    """The part of a campaign's path this database still has, the section's questions and
    the problems' titles."""
    section = argparse.Namespace(ids=None, chapter=None, domain=campaign["domain"], kind=campaign["kind"])
    questions, _ = await load_questions(db, section)
    by_hash = {text_hash(q.doc): q for q in questions}
    here = {i: by_hash[h].id for i, h in campaign["hashes"].items() if h in by_hash}
    if len(here) < len(campaign["hashes"]):
        print(
            f"{campaign['domain']}: {len(campaign['hashes']) - len(here)} questions are gone, edited or without a case"
        )
    path = [
        {**p, "question_ids": [here[i] for i in p["question_ids"] if i in here]} for p in campaign["path"]
    ]
    titles = {p["key"]: p["title"] async for p in db[collections.PROBLEMS].find({})}
    return path, questions, titles


async def campaign_texts(db, llm, args, theme: themes.Theme, campaign: dict) -> themes.CampaignTexts | None:
    """One campaign's texts."""
    path, questions, titles = await section_of(db, campaign)
    return await write_texts(
        llm,
        args.model,
        theme,
        campaign["domain"],
        campaign["goal_brief"],
        campaign["meter_brief"],
        path,
        {q.id: q for q in questions},
        titles,
        args.dry_run,
    )


async def short_texts(
    db, llm, args, theme: themes.Theme, key: str, campaign: dict
) -> themes.ShortTexts | None:
    """The texts of one campaign played in part. Prints the prompt instead with `dry_run`."""
    path, questions, titles = await section_of(db, campaign)
    by_id = {q.id: q for q in questions}
    parts, later = [], []
    for n, act in enumerate(path):
        for hub in cp.shared_hubs([act]):
            ids = [i for i in act["question_ids"] if hub in by_id[i].hubs]
            parts.append(
                {
                    "key": hub,
                    "problem": titles[hub],
                    "symptoms": [by_id[i].case["symptom"] for i in ids],
                    "learned": [by_id[i].case["fixed"] for i in ids],
                }
            )
            later.append([by_id[i] for a in path[n + 1 :] for i in a["question_ids"]])
    every = [by_id[i] for a in path for i in a["question_ids"]]
    system, user = cp.short_messages(
        theme.company, theme.campaigns[key].model_dump(), parts, schema_skeleton(cp.ShortReply)
    )
    if args.dry_run:
        print(f"\n--- prompt ---\n{system}\n\n{user}")
        return None
    others = [c for k in themes.theme_keys() if (c := themes.load_theme(k).company) != theme.company]

    def errors(parsed: dict) -> list[str]:
        named = themes.names_of(json.dumps(parsed, ensure_ascii=False), others)
        return cp.short_errors(parsed, every, later, theme.campaigns[key].meter.name) + [
            f"names {n}, another company" for n in named
        ]

    parsed, meta = await ask_validated(
        llm,
        args.model,
        user,
        system=system,
        what="short campaign",
        max_attempts=args.attempts,
        validate=errors,
        schema=cp.ShortReply,
        label=key,
    )
    reply = cp.ShortReply.model_validate(parsed)
    print(f"{key}: short texts, {meta.attempts} attempt(s), {meta.total_tokens} tokens")
    return themes.ShortTexts.model_validate(
        {
            "opening": reply.opening,
            "endings": reply.endings.model_dump(),
            "ica": meta.model_dump(),
            "parts": {p["key"]: t.model_dump() for p, t in zip(parts, reply.parts)},
        }
    )


async def alone_texts(
    db, llm, args, theme: themes.Theme, key: str, campaign: dict
) -> tuple[dict, dict] | None:
    """Each act's texts for when it is played without its neighbours, and the call that
    wrote them. Prints the prompt instead with `dry_run`."""
    path, questions, _ = await section_of(db, campaign)
    by_id = {q.id: q for q in questions}
    cases = [[by_id[i] for i in act["question_ids"]] for act in path]
    acts = [
        {
            "key": act["hub"],
            "symptoms": [q.case["symptom"] for q in qs],
            "learned": [q.case["fixed"] for q in qs],
        }
        for act, qs in zip(path, cases)
    ]
    system, user = cp.alone_messages(
        theme.company, theme.campaigns[key].model_dump(), acts, schema_skeleton(cp.AloneReply)
    )
    if args.dry_run:
        print(f"\n--- prompt ---\n{system}\n\n{user}")
        return None
    every = [q for qs in cases for q in qs]
    later = [[q for qs in cases[n + 1 :] for q in qs] for n in range(len(cases))]
    parsed, meta = await ask_validated(
        llm,
        args.model,
        user,
        system=system,
        what="acts alone",
        max_attempts=args.attempts,
        validate=lambda reply: cp.alone_errors(reply, every, later),
        schema=cp.AloneReply,
        label=key,
    )
    reply = cp.AloneReply.model_validate(parsed)
    print(f"{key}: acts alone, {meta.attempts} attempt(s), {meta.total_tokens} tokens")
    return {a["key"]: t.model_dump() for a, t in zip(acts, reply.acts)}, meta.model_dump()


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--key", required=True)
    p.add_argument("--brief")
    p.add_argument("--only-chapters", action="store_true")
    p.add_argument("--campaigns", default="")
    p.add_argument("--attempts", type=int, default=5)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    out = args.out or themes.path_of(args.key)
    model = themes.load_theme()
    theme = themes.Theme.model_validate_json(out.read_text(encoding="utf-8")) if out.exists() else None
    if theme is None and not args.brief:
        p.error("a new theme needs --brief")
    llm = build_llm(get_settings())
    client = AsyncMongoClient(database_url(args.database_url))
    try:
        if theme is None:
            system, user = td.messages(model, args.brief, schema_skeleton(td.ThemeReply))
            if args.dry_run:
                print(f"--- prompt ---\n{system}\n\n{user}")
                theme = model  # the campaigns' prompts below then show the built-in company
            else:
                others = [themes.load_theme(k).company for k in themes.theme_keys()]
                parsed, meta = await ask_validated(
                    llm,
                    args.model,
                    user,
                    system=system,
                    what="theme",
                    max_attempts=5,
                    validate=lambda reply: td.reply_errors(reply, model, others),
                    schema=td.ThemeReply,
                    label=args.key,
                )
                theme = td.theme_of(parsed, args.key, list(model.chapters))
                print(
                    f"{theme.company}: {meta.attempts} attempt(s), {meta.total_tokens} tokens; wrote {themes.save_theme(theme, out)}"
                )
        campaigns = {} if args.only_chapters else campaign_files()
        if args.campaigns:
            campaigns = {k: campaigns[k] for k in args.campaigns.split(",")}
        for key, campaign in campaigns.items():
            if key in theme.campaigns and not (args.dry_run and theme is model):
                continue
            texts = await campaign_texts(client.get_default_database(), llm, args, theme, campaign)
            if texts is not None:
                theme.campaigns[key] = texts
                # The theme has something new to read.
                theme.status = "proposed"
                print(f"wrote {key} to {themes.save_theme(theme, out)}")
        at_once, failed = asyncio.Semaphore(4), []

        async def shorten(key: str, campaign: dict) -> None:
            db, own = client.get_default_database(), theme.campaigns[key]
            async with at_once:
                try:
                    if own.short is None and (
                        texts := await short_texts(db, llm, args, theme, key, campaign)
                    ):
                        own.short = texts
                        print(f"wrote {key}'s short texts to {themes.save_theme(theme, out)}")
                    if (own.short is None or not own.short.acts) and (
                        alone := await alone_texts(db, llm, args, theme, key, campaign)
                    ):
                        acts, ica = alone
                        # Something new to read, also when the rest was approved.
                        own.short = themes.ShortTexts.model_validate(
                            {**own.short.model_dump(), "status": "proposed", "acts": acts, "acts_ica": ica}
                        )
                        print(f"wrote {key}'s acts alone to {themes.save_theme(theme, out)}")
                except ApiError as exc:
                    # The others are kept; a rerun asks for this one again.
                    failed.append(key)
                    print(f"{key}: short texts are missing: {exc}")

        await asyncio.gather(
            *(
                shorten(k, c)
                for k, c in campaigns.items()
                if k in theme.campaigns
                and (theme.campaigns[k].short is None or not theme.campaigns[k].short.acts)
                and sum(len(cp.hubs_of(p)) for p in c["path"]) > 1
            )
        )
        return 1 if failed else 0
    finally:
        await llm.aclose()
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
