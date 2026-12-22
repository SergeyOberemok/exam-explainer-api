"""Load the approved campaigns of `data/campaigns/*.json` into `campaigns`, where a
`campaign` round (`POST /v2/game/rounds`) finds them by map domain and exam. Loading a
campaign again replaces it. Files come from `scripts/draft_campaign.py --finish`.

Questions are matched by text hash, so a file fits any database that holds them; one that
is gone or was edited is listed and left out of the path.

Usage: uv run python scripts/load_campaign.py [DATABASE_URL] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

from pymongo import MongoClient

from claude_exam.api import collections
from claude_exam.api.clock import utc_now
from claude_exam.api.config import database_url
from claude_exam.api.scenario_catalog import text_hash
from claude_exam.knowledge import campaign as cp

FILES = Path(__file__).resolve().parents[1] / "data" / "campaigns"


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    client = MongoClient(database_url(args.database_url))
    try:
        db = client.get_default_database()
        id_of = {text_hash(d): str(d["_id"]) for d in db[collections.EXAMINATION].find({}, {"prompt": 1})}
        for file in sorted(FILES.glob("*.json")):
            finished = json.loads(file.read_text(encoding="utf-8"))
            if finished.get("status") != "approved":
                print(f"{file.name}: not approved, skipped")
                continue
            doc, missing = cp.stored(finished, id_of)
            count = sum(len(a["question_ids"]) for a in doc["acts"])
            print(f"{file.name}: {doc['title']!r}, {count} questions, {sum(map(len, doc['doors'].values()))} doors")
            for i in missing:
                print(f"  not here or edited: {i}")
            if not args.dry_run:
                db[collections.CAMPAIGNS].replace_one(
                    {"domain": doc["domain"], "kind": doc["kind"]}, {**doc, "updated_at": utc_now()}, upsert=True)
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
