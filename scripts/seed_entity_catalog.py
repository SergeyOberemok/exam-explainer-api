"""Seed the vault's entity catalog (Wiki/entities.json) from a list of entities (one-off).

The 112 canonical Claude entities were first a Python registry (`entity_registry.py`,
commit af9bce3, removed with this script's first run). The catalog now lives in the vault,
curated with the entity-linker skill and pushed by push_findings.py; this script wrote its
first version. It refuses to overwrite an existing catalog.

Usage: uv run python scripts/seed_entity_catalog.py SEED.json [--vault DIR]
SEED.json is a list of {key, name, type, icon, aliases} (the registry's fields).
"""

import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlib.entities import ENTITIES_REL, write_entities_file
from qlib.vault import resolve_vault


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("seed")
    parser.add_argument("--vault")
    args = parser.parse_args(argv)
    vault = resolve_vault(args.vault)
    path = os.path.join(vault, ENTITIES_REL)
    if os.path.exists(path):
        print(f"refused: {ENTITIES_REL} exists")
        return 1
    with open(args.seed, encoding="utf8") as fh:
        seed = json.load(fh)
    entities = [
        {
            "key": e["key"],
            "name": e["name"],
            "kind": "claude",
            "type": e["type"],
            "icons": [e["icon"]],
            "aliases": list(e["aliases"]),
            "summary": "",
        }
        for e in seed
    ]
    write_entities_file(
        path,
        {
            "entities": entities,
            "extra": {
                "updated": datetime.date.today().isoformat(),
                "method": "seeded from entity_registry.py (af9bce3); curated with the entity-linker skill",
            },
        },
    )
    print(f"wrote {len(entities)} entities into {ENTITIES_REL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
