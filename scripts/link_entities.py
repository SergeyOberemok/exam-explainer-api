"""Propose entity links for the cards' cast members and actions, and report what the cards
draw (the entity catalog, `api/content/entity_catalog.py`).

Usage: uv run --extra rag python scripts/link_entities.py [VAULT] [--write] [--check]
                                                         [--no-vectors] [--min-score X]

Reads the vault's raw exports (`raw/<id>.json` `game.cast` / `game.actions`, with the
entity each was drawn as at the last compose), `Wiki/entities.json` (the catalog) and
`Wiki/entity_links.json` (the links). For every member, in this order:

- LINKED: a link still made for its name (a link for another name is STALE: the
  decomposition renamed the member since);
- MATCHED: its name is a catalog spelling (compose matches it without a link, so none
  is written);
- PROPOSE: one of its aliases is a catalog spelling (compose reads names only), else the
  catalog entity whose members its vector is nearest to (`distances --by entity`
  placements over the search index), when not `no_close_group` and at least
  `--min-score`; written with `--write`;
- UNLINKED: none of these (listed by how often the name recurs: a scene or action class
  to add, or an alias).

Then what the cards draw, from raw as exported (run the compose backfill and
`export_raw.py` after a push to see a change here):

- COLLISION: a Claude entity and another member share an icon in one card (the 83 that
  started the catalog);
- CLASH: two catalog entities share an icon in one card;
- SPLIT: one catalog entity drawn for two differently named members of one card (they
  look the same: fine for two subagents, wrong for a coordinator and its subagent).

`--write` writes the kept and proposed links into Wiki/entity_links.json (stale ones
dropped) and changes nothing else. `--check` exits 1 on any COLLISION or STALE link.
Read-only on the database and the search index (run `python -m claude_exam.rag index`
first so the entity rows are current).
"""

import argparse
import collections
import datetime
import json
import os
import sys
from pathlib import Path

from claude_exam.api.content.entity_catalog import catalog_of
from claude_exam.api.core.text import normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlib.entities import (
    ENTITIES_REL,
    ENTITY_LINKS_REL,
    load_entities,
    load_entity_links,
    write_entity_links_file,
)
from qlib.vault import raw_paths, resolve_vault

KINDS = (("entity", "cast"), ("action", "actions"))


def read_raw(vault: Path) -> dict[str, dict]:
    """{question id: {"cast": [...], "actions": [...]}} of every raw export with a game."""
    out = {}
    for path in raw_paths(str(vault)):
        try:
            with open(path, encoding="utf8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        game = data.get("game") if isinstance(data, dict) else None
        if isinstance(game, dict):
            out[str(data.get("id") or Path(path).stem)] = {
                key: [m for m in game.get(key) or [] if isinstance(m, dict) and m.get("ref")]
                for _, key in KINDS
            }
    return out


def vector_proposals(vault: Path, min_score: float) -> tuple[dict[str, tuple[str, float]], str]:
    """{entity row id: (catalog key, score)} from `distances --by entity` placements, and
    a warning ("" when fine)."""
    try:
        from claude_exam.rag.distances import distances
        from claude_exam.rag.settings import get_rag_settings
        from claude_exam.rag.store import VaultIndex
    except ImportError:
        return {}, "no vectors: run with `uv run --extra rag`"
    settings = get_rag_settings()
    index = VaultIndex(settings.index_path, settings.embed_dims)
    out = {}
    for kind, _ in KINDS:
        report = distances(index, vault, by="entity", section_kind=kind, limit=100000)
        for p in report.placements:
            if p.nearest and not p.no_close_group and p.nearest[0].score >= min_score:
                out[p.item] = (p.nearest[0].group, p.nearest[0].score)
    if not index.rows("kind = 'entity'"):
        return out, "the search index has no entity rows: run `python -m claude_exam.rag index`"
    return out, ""


def link(vault: Path, raw: dict, catalog: dict, links: dict, proposals: dict) -> dict:
    """Every member's status and the links to keep or write."""
    cat = catalog_of(catalog)
    kinds = {e.key: e.kind for e in cat.entities}
    result = {"linked": [], "matched": [], "propose": [], "unlinked": [], "stale": [], "links": {}}
    for qid, game in sorted(raw.items()):
        existing = {x["ref"]: x for x in links.get(qid, [])}
        kept = []
        for kind, key in KINDS:
            for m in game[key]:
                ref, name = m["ref"], m.get("name") or ""
                held = existing.pop(ref, None)
                if held and normalize(held["name"]) == normalize(name) and held["key"] in kinds:
                    kept.append(held)
                    result["linked"].append((qid, ref, name, held["key"]))
                    continue
                if held:
                    result["stale"].append((qid, ref, name, held))
                is_action = kind == "action"
                found = cat.match(name, action=is_action)
                if found:
                    result["matched"].append((qid, ref, name, found.key))
                    continue
                alias = next(
                    (
                        cat.match(a, action=is_action)
                        for a in m.get("aliases") or []
                        if cat.match(a, action=is_action)
                    ),
                    None,
                )
                proposal = (alias.key, 1.0) if alias else proposals.get(f"{qid}#{kind}#{ref}")
                if proposal and (kinds.get(proposal[0]) == "action") == (kind == "action"):
                    kept.append({"ref": ref, "name": name, "key": proposal[0]})
                    result["propose"].append((qid, ref, name, proposal[0], proposal[1]))
                else:
                    result["unlinked"].append((qid, kind, name))
        for ref, held in existing.items():  # a link to a member the card no longer has
            result["stale"].append((qid, ref, "", held))
        if kept:
            result["links"][qid] = kept
    return result


def drawn_report(raw: dict, catalog: dict) -> dict:
    """COLLISION, CLASH and SPLIT over what the exported cards draw."""
    kinds = {e["key"]: e["kind"] for e in catalog.get("entities", [])}
    out = {"collision": [], "clash": [], "split": []}
    for qid, game in sorted(raw.items()):
        cast = game["cast"]
        claude = {}
        for m in cast:
            if kinds.get(m.get("entity")) == "claude":
                claude.setdefault(m.get("icon"), m)
        for m in cast:
            icon = m.get("icon")
            if icon in claude and claude[icon] is not m and kinds.get(m.get("entity")) != "claude":
                out["collision"].append((qid, icon, claude[icon]["name"], m.get("name")))
        by_icon = collections.defaultdict(set)
        for m in cast:
            if m.get("entity"):
                by_icon[m.get("icon")].add(m["entity"])
        for icon, keys in by_icon.items():
            if len(keys) > 1:
                out["clash"].append((qid, icon, sorted(keys)))
        names = collections.defaultdict(set)
        for m in cast:
            if m.get("entity"):
                names[m["entity"]].add(m.get("name") or "")
        for key, found in names.items():
            if len({normalize(n) for n in found}) > 1:
                out["split"].append((qid, key, sorted(found)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("vault", nargs="?")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-vectors", action="store_true")
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args(argv)
    vault = Path(resolve_vault(args.vault))

    catalog, errors = load_entities(str(vault))
    if catalog is None:
        print("\n".join(f"ERROR  {e}" for e in errors) or f"ERROR  no {ENTITIES_REL}")
        return 1
    links, errors = load_entity_links(str(vault), {e["key"] for e in catalog["entities"]})
    if errors:
        print("\n".join(f"ERROR  {e}" for e in errors))
        return 1
    links = links or {}
    raw = read_raw(vault)
    proposals, warning = ({}, "") if args.no_vectors else vector_proposals(vault, args.min_score)
    if warning:
        print(f"WARNING  {warning}")

    result = link(vault, raw, catalog, links, proposals)
    for qid, ref, name, key, score in result["propose"]:
        print(f"PROPOSE  {qid} {ref} {name!r} -> {key} ({score:.3f})")
    for qid, ref, name, held in result["stale"]:
        print(
            f"STALE    {qid} {ref} link for {held['name']!r} -> {held['key']}"
            + (f" (now {name!r})" if name else " (no such member now)")
        )
    recurring = collections.Counter((kind, normalize(name)) for _, kind, name in result["unlinked"])
    for (kind, name), n in recurring.most_common(40):
        print(f"UNLINKED {n:4} {kind:6} {name}")
    drawn = drawn_report(raw, catalog)
    for qid, icon, a, b in drawn["collision"]:
        print(f"COLLISION {qid} '{icon}': {a} / {b}")
    for qid, icon, keys in drawn["clash"]:
        print(f"CLASH    {qid} '{icon}': {', '.join(keys)}")
    for qid, key, names in drawn["split"][:40]:
        print(f"SPLIT    {qid} {key}: {' / '.join(names)}")

    members = sum(len(g["cast"]) + len(g["actions"]) for g in raw.values())
    print(
        f"cards={len(raw)} members={members} linked={len(result['linked'])} "
        f"matched={len(result['matched'])} proposed={len(result['propose'])} "
        f"unlinked={len(result['unlinked'])} stale={len(result['stale'])} "
        f"collision={len(drawn['collision'])} clash={len(drawn['clash'])} split={len(drawn['split'])}"
    )
    if args.write:
        path = vault / ENTITY_LINKS_REL
        if result["links"] != links:
            write_entity_links_file(
                str(path), result["links"], {"updated": datetime.date.today().isoformat()}
            )
            print(f"WROTE    {ENTITY_LINKS_REL} ({sum(map(len, result['links'].values()))} links)")
        else:
            print(f"UNCHANGED {ENTITY_LINKS_REL}")
    if args.check and (drawn["collision"] or result["stale"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
