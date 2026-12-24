"""Load the approved campaigns of `data/campaigns/*.json`, told with one theme's texts
(`src/claude_exam/api/themes/<key>.json`), and make that theme the one the game shows.

This is also how the setting is swapped: `--theme coffee-shop` replaces the company, the
chapters' texts and every campaign's frame texts, and nothing else. The questions, paths,
doors and rounds stay as they are; a round being played shows the new texts from its next
read. Everything is checked first, and an incomplete or unapproved theme writes nothing.

`campaigns` holds each campaign with its texts, where a `campaign` round
(`POST /v2/game/rounds`) finds it by map domain and exam; `game_theme` the company and
chapter texts. Loading again replaces them. Campaign files come from
`scripts/draft_campaign.py --finish`, themes from `scripts/write_theme.py`. Questions are
matched by text hash, so a file fits any database that holds them; one that is gone or was
edited is listed and left out of the path.

Usage: uv run python scripts/load_campaign.py [DATABASE_URL] [--theme KEY] [--dry-run]
  --theme KEY  default: the theme the game shows now, else the built-in one
"""

import argparse
import json
import sys
from pathlib import Path

from pymongo import MongoClient, ReplaceOne

from claude_exam.api.catalogs import themes
from claude_exam.api.catalogs.scenarios import BY_KEY, text_hash
from claude_exam.api.core import collections
from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.config import database_url
from claude_exam.api.findings.repository import ThemeRepository
from claude_exam.knowledge import campaign as cp

FILES = Path(__file__).resolve().parents[1] / "data" / "campaigns"


def campaign_files(folder: Path = FILES) -> dict[str, dict]:
    """The approved campaign files by campaign key."""
    found = {}
    for file in sorted(folder.glob("*.json")):
        campaign = json.loads(file.read_text(encoding="utf-8"))
        if campaign.get("status") != "approved":
            print(f"{file.name}: not approved, skipped")
            continue
        found[themes.campaign_key(campaign["domain"], campaign["kind"])] = campaign
    return found


def faults(theme: themes.Theme, campaigns: dict[str, dict]) -> list[str]:
    """What keeps the theme from being loaded."""
    others = [themes.load_theme(k).company for k in themes.theme_keys() if k != theme.key]
    found = themes.theme_errors(
        theme,
        BY_KEY,
        {k: [p["hub"] for p in c["path"]] for k, c in campaigns.items()},
        others,
        {
            k: cp.shared_hubs(c["path"])
            for k, c in campaigns.items()
            if sum(len(cp.hubs_of(p)) for p in c["path"]) > 1
        },
    )
    # The vault names a campaign's page by its title.
    titled: dict[str, list[str]] = {}
    for k in campaigns:
        if k in theme.campaigns:
            titled.setdefault(theme.campaigns[k].title.strip().lower(), []).append(k)
    found += [f"{' and '.join(ks)} have the same title" for ks in titled.values() if len(ks) > 1]
    if theme.status != "approved":
        found.append('the theme is not approved: read it, then set its "status" to "approved"')
    found += [
        f"{k}: its texts are not approved" for k, t in theme.campaigns.items() if t.status != "approved"
    ]
    found += [
        f"{k}: its short texts are not approved"
        for k, t in theme.campaigns.items()
        if t.short and t.short.status != "approved"
    ]
    return found


def load(db, theme: themes.Theme, campaigns: dict[str, dict], dry_run: bool = False) -> list[str]:
    """Store the campaigns told with the theme, then the theme. Returns the faults, and
    writes nothing when there is one."""
    if found := faults(theme, campaigns):
        return found
    id_of = {text_hash(d): str(d["_id"]) for d in db[collections.EXAMINATION].find({}, {"prompt": 1})}
    now, writes = utc_now(), []
    for key, campaign in campaigns.items():
        doc, missing = cp.stored(campaign, theme.campaigns[key].model_dump(), id_of)
        count = sum(len(a["question_ids"]) for a in doc["acts"])
        print(f"{key}: {doc['title']!r}, {count} questions, {sum(map(len, doc['doors'].values()))} doors")
        for i in missing:
            print(f"  not here or edited: {i}")
        writes.append(
            ReplaceOne(
                {"domain": doc["domain"], "kind": doc["kind"]}, {**doc, "updated_at": now}, upsert=True
            )
        )
    if dry_run:
        return []
    if writes:
        db[collections.CAMPAIGNS].bulk_write(writes)
    shown = themes.ShownTheme.model_validate(theme.model_dump()).model_dump()
    db[collections.GAME_THEME].replace_one(
        {"_id": ThemeRepository.KEY}, {**shown, "updated_at": now}, upsert=True
    )
    return []


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--theme")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    client = MongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        active = (db[collections.GAME_THEME].find_one({"_id": ThemeRepository.KEY}) or {}).get("key")
        key = args.theme or active or themes.DEFAULT
        if key not in themes.theme_keys():
            sys.exit(f"no theme {key!r}; there are: {', '.join(themes.theme_keys())}")
        theme = themes.load_theme(key)
        print(f"theme {key} ({theme.company}); the game shows {active or themes.DEFAULT + ' (built in)'}")
        found = load(db, theme, campaign_files(), args.dry_run)
        for fault in found:
            print(f"FAULT {fault}")
        if found:
            print("nothing was written")
        return 1 if found else 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
