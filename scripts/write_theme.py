"""Write a theme with ICA: the same game told at another company. First the company and
its chapters (`knowledge/theme_draft.py`), then the frame texts of every campaign in
`data/campaigns/` (`knowledge/campaign.py`), on the path and doors they already have.

It writes `src/claude_exam/api/themes/<key>.json` as `proposed` and nothing else; what the
file already holds is kept, so a rerun writes only what is missing (a campaign added
later). Read it, set every "status" to "approved", then
`scripts/load_campaign.py --theme KEY` makes the game show it.

Usage: uv run python scripts/write_theme.py [DATABASE_URL] --key KEY [--brief TEXT]
           [--only-chapters] [--model M] [--dry-run] [--out FILE]
  --brief          who the company is, one or two sentences (needed for a new theme)
  --only-chapters  the company and chapters, not the campaigns
  --dry-run        print the prompts; ask no model, write nothing
  --out FILE       write there instead, for a trial

Check `scripts/ica_health.py` first.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api import collections, themes
from claude_exam.api.config import database_url, get_settings
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.prompting import schema_skeleton
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.knowledge import theme_draft as td

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from draft_campaign import write_texts  # noqa: E402
from link_questions import load_questions  # noqa: E402
from load_campaign import campaign_files  # noqa: E402


async def campaign_texts(db, llm, args, theme: themes.Theme, campaign: dict) -> themes.CampaignTexts | None:
    """One campaign's texts, on the part of its path this database still has."""
    section = argparse.Namespace(ids=None, chapter=None, domain=campaign["domain"], kind=campaign["kind"])
    questions, _ = await load_questions(db, section)
    by_hash = {text_hash(q.doc): q for q in questions}
    here = {i: by_hash[h].id for i, h in campaign["hashes"].items() if h in by_hash}
    if len(here) < len(campaign["hashes"]):
        print(f"{campaign['domain']}: {len(campaign['hashes']) - len(here)} questions are gone, edited or without a case")
    path = [{**p, "question_ids": [here[i] for i in p["question_ids"] if i in here]} for p in campaign["path"]]
    titles = {p["key"]: p["title"] async for p in db[collections.PROBLEMS].find({})}
    return await write_texts(
        llm, args.model, theme, campaign["domain"], campaign["goal_brief"], campaign["meter_brief"], path,
        {q.id: q for q in questions}, titles, args.dry_run)


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--key", required=True)
    p.add_argument("--brief")
    p.add_argument("--only-chapters", action="store_true")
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
                    llm, args.model, user, system=system, what="theme", max_attempts=5,
                    validate=lambda reply: td.reply_errors(reply, model, others), schema=td.ThemeReply, label=args.key)
                theme = td.theme_of(parsed, args.key, list(model.chapters))
                print(f"{theme.company}: {meta.attempts} attempt(s), {meta.total_tokens} tokens; wrote {themes.save_theme(theme, out)}")
        for key, campaign in ({} if args.only_chapters else campaign_files()).items():
            if key in theme.campaigns and not (args.dry_run and theme is model):
                continue
            texts = await campaign_texts(client.get_default_database(), llm, args, theme, campaign)
            if texts is not None:
                theme.campaigns[key] = texts
                # The theme has something new to read.
                theme.status = "proposed"
                print(f"wrote {key} to {themes.save_theme(theme, out)}")
        return 0
    finally:
        await llm.aclose()
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
