"""The entity catalog and its links, `Wiki/entities.json` and `Wiki/entity_links.json`."""

import json
import os
import re

from qlib.text import SLUG
from qlib.vault import read_json

ENTITIES_REL = os.path.join("Wiki", "entities.json")


ENTITY_LINKS_REL = os.path.join("Wiki", "entity_links.json")


ENTITIES_DIR = os.path.join("Wiki", "Entities")


RAW_ENTITIES_REL = os.path.join("raw", "_entities.json")


RAW_ENTITY_LINKS_REL = os.path.join("raw", "_entity_links.json")


ENTITY_KINDS = ("claude", "scene", "action")


def load_entities(vault, rel=ENTITIES_REL):
    """The entity catalog in `rel` as (catalog, errors): catalog is None when the file is
    missing or malformed (errors say why):

        {"entities": [{"key": slug, "name": str, "kind": "claude"|"scene"|"action",
          "type": str, "icons": [icon key], "aliases": [str], "summary": str}]}

    Other top-level keys are kept in "extra". The icon keys and the spellings are checked
    by the push (`findings.rules.entity_catalog_faults`), which has the icon catalog."""
    data, errors = read_json(vault, rel)
    if data is None:
        return None, errors
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        return None, [f"{rel}: expected an object with an 'entities' list"]
    out, keys = [], set()
    for n, e in enumerate(data["entities"], 1):
        where = f"{rel} entity {n}"
        if not isinstance(e, dict):
            errors.append(f"{where}: not an object")
            continue
        key = e.get("key")
        if not isinstance(key, str) or not SLUG.fullmatch(key):
            errors.append(f"{where}: 'key' must be a slug (kebab-case)")
            continue
        if key in keys:
            errors.append(f"{where}: key '{key}' used twice")
        keys.add(key)
        if not isinstance(e.get("name"), str) or not e["name"].strip():
            errors.append(f"{where} ({key}): no name")
        if e.get("kind") not in ENTITY_KINDS:
            errors.append(f"{where} ({key}): 'kind' must be one of {', '.join(ENTITY_KINDS)}")
        icons = e.get("icons")
        if not isinstance(icons, list) or not icons or not all(isinstance(i, str) and i for i in icons):
            errors.append(f"{where} ({key}): 'icons' must be a non-empty list of icon keys")
        aliases = e.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            errors.append(f"{where} ({key}): 'aliases' must be a list of strings")
        out.append(
            {
                "key": key,
                "name": (e.get("name") or "").strip(),
                "kind": e.get("kind"),
                "type": e.get("type") or "",
                "icons": icons if isinstance(icons, list) else [],
                "aliases": aliases if isinstance(aliases, list) else [],
                "summary": e.get("summary") or "",
            }
        )
    if errors:
        return None, errors
    return {"entities": out, "extra": {k: v for k, v in data.items() if k != "entities"}}, []


def load_entity_links(vault, keys=None, rel=ENTITY_LINKS_REL):
    """Each question's entity links in `rel` as (links, errors): links is
    {question_id: [{"ref", "name", "key"}]} (None when the file is missing or malformed)
    from `{"questions": {question_id: [...]}}`. With `keys`, a key not in it is an error."""
    data, errors = read_json(vault, rel)
    if data is None:
        return None, errors
    if not isinstance(data, dict) or not isinstance(data.get("questions"), dict):
        return None, [f"{rel}: expected an object with a 'questions' object"]
    out = {}
    for question_id, links in sorted(data["questions"].items()):
        where = f"{rel} {question_id}"
        if not isinstance(links, list):
            errors.append(f"{where}: expected a list of links")
            continue
        clean = []
        for link in links:
            if not (
                isinstance(link, dict)
                and all(isinstance(link.get(f), str) and link[f] for f in ("ref", "name", "key"))
            ):
                errors.append(f"{where}: a link needs 'ref', 'name' and 'key'")
                continue
            if keys is not None and link["key"] not in keys:
                errors.append(
                    f"{where}: {link['ref']} links to '{link['key']}', which {ENTITIES_REL} has not"
                )
            clean.append({"ref": link["ref"], "name": link["name"], "key": link["key"]})
        if clean:
            out[question_id] = sorted(clean, key=lambda x: _ref_order(x["ref"]))
    return (None, errors) if errors else (out, [])


def _ref_order(ref):
    """e2 before e10, entities before events."""
    m = re.fullmatch(r"([a-z]+)(\d+)", ref)
    return (m.group(1), int(m.group(2))) if m else (ref, 0)


def write_entities_file(path, catalog):
    """Write an entity catalog (`load_entities`'s shape) back: its extra keys first."""
    data = {**catalog.get("extra", {}), "entities": catalog["entities"]}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_entity_links_file(path, links, extra=None):
    """Write entity links ({question_id: [link]}) as `load_entity_links` reads them."""
    data = {**(extra or {}), "questions": {q: links[q] for q in sorted(links)}}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
