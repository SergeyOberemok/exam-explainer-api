"""The capability map, `Wiki/capability_map.json`."""

import json
import os

from qlib.problems import PROBLEMS_REL, resolve_problem_ref
from qlib.text import SLUG

# The capability map Claude curates (domains, capabilities, the problems placed under them,
# how the domains depend on each other), its copy in raw/ after the last push
# (export_raw.py), and the synthesis page build_wiki.py renders it into.
CAPABILITY_MAP_REL = os.path.join("Wiki", "capability_map.json")


RAW_CAPABILITY_MAP_REL = os.path.join("raw", "_capability_map.json")


CAPABILITY_MAP_PAGE = "Claude capability map"


CAPABILITY_MAP_PAGE_REL = os.path.join("Wiki", "Synthesis", f"{CAPABILITY_MAP_PAGE}.md")


def load_capability_map(vault, rel=CAPABILITY_MAP_REL):
    """The capability map in `rel` as (map, errors): map is None when the file is missing
    or does not have this shape (then errors say why):

        {"root": str, "domains": [{"key": slug, "title": str, "summary": str,
          "capabilities": [{"title": str, "problems": [problem key, or title before its
          first push]}]}], "relations": [{"source": domain key, "target": domain key,
          "label": str}]}

    Other top-level keys (e.g. updated) are kept in "extra". Which problems exist, and that
    each is placed once, is checked by the callers against Wiki/problems.json."""
    path = os.path.join(vault, rel)
    if not os.path.exists(path):
        return None, []
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        return None, [f"{rel}: {e}"]
    if not isinstance(data, dict) or not isinstance(data.get("domains"), list):
        return None, [f"{rel}: expected an object with a 'domains' list"]
    errors, keys, titles, domains = [], set(), set(), []
    for n, d in enumerate(data["domains"], 1):
        where = f"{rel} domain {n}"
        if not isinstance(d, dict):
            errors.append(f"{where}: not an object")
            continue
        key, title = d.get("key"), d.get("title")
        if not isinstance(key, str) or not SLUG.fullmatch(key):
            errors.append(f"{where}: 'key' must be a slug (kebab-case)")
            key = ""
        elif key in keys:
            errors.append(f"{where}: key '{key}' used twice")
        else:
            keys.add(key)
        if not isinstance(title, str) or not title.strip():
            errors.append(f"{where}: no title")
        elif title.strip().lower() in titles:
            errors.append(f"{where}: title '{title.strip()}' used twice")
        else:
            titles.add(title.strip().lower())
        summary = d.get("summary") or ""
        if not isinstance(summary, str):
            errors.append(f"{where}: 'summary' must be a string")
        caps = d.get("capabilities")
        if not isinstance(caps, list) or not caps:
            errors.append(f"{where}: 'capabilities' must be a non-empty list")
            caps = []
        out_caps = []
        for c in caps:
            if (
                not isinstance(c, dict)
                or not isinstance(c.get("title"), str)
                or not c["title"].strip()
                or not isinstance(c.get("problems"), list)
                or not c["problems"]
                or not all(isinstance(p, str) and p.strip() for p in c["problems"])
            ):
                errors.append(
                    f"{where}: a capability needs a 'title' and a non-empty 'problems' list of keys"
                )
                continue
            out_caps.append({"title": c["title"].strip(), "problems": [p.strip() for p in c["problems"]]})
        domains.append(
            {
                "key": key,
                "title": (title or "").strip() if isinstance(title, str) else "",
                "summary": summary.strip() if isinstance(summary, str) else "",
                "capabilities": out_caps,
            }
        )
    relations = data.get("relations") or []
    if not isinstance(relations, list):
        errors.append(f"{rel}: 'relations' must be a list")
        relations = []
    out_rel, seen = [], set()
    for r in relations:
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("source"), str)
            or not isinstance(r.get("target"), str)
            or not isinstance(r.get("label", ""), str)
        ):
            errors.append(f"{rel}: a relation needs 'source' and 'target' domain keys and a 'label'")
            continue
        pair = (r["source"], r["target"])
        if r["source"] not in keys or r["target"] not in keys:
            errors.append(f"{rel}: relation {r['source']} -> {r['target']} names an unknown domain")
        if r["source"] == r["target"]:
            errors.append(f"{rel}: relation {r['source']} -> {r['target']}: a domain cannot build on itself")
        elif pair in seen:
            errors.append(f"{rel}: relation {r['source']} -> {r['target']} listed twice")
        elif pair[::-1] in seen:
            errors.append(
                f"{rel}: relation {r['source']} -> {r['target']}: the opposite relation is listed too"
            )
        seen.add(pair)
        out_rel.append({"source": r["source"], "target": r["target"], "label": r.get("label", "")})
    root = data.get("root") or "Claude"
    if not isinstance(root, str):
        errors.append(f"{rel}: 'root' must be a string")
        root = "Claude"
    if errors:
        return None, errors
    extra = {k: v for k, v in data.items() if k not in ("root", "domains", "relations")}
    return {"root": root, "domains": domains, "relations": out_rel, "extra": extra}, []


def capability_map_placement(cmap, problems):
    """Check a loaded map against the problems (`load_problems`): (key of each placed
    problem -> (domain key, capability title), errors for refs no problem has or problems
    placed twice, titles of problems placed nowhere). A ref is a key, or a title."""
    by_ref = {}
    for p in problems:
        if p["key"]:
            by_ref[p["key"]] = p
        by_ref.setdefault(p["title"].lower(), p)
    placed, errors = {}, []
    for d in cmap["domains"]:
        for c in d["capabilities"]:
            for ref in c["problems"]:
                p = resolve_problem_ref(by_ref, ref)
                if p is None:
                    errors.append(
                        f"{CAPABILITY_MAP_REL} '{c['title']}': no problem '{ref}' in {PROBLEMS_REL}"
                    )
                    continue
                ident = p["key"] or p["title"]
                if ident in placed:
                    errors.append(
                        f"{CAPABILITY_MAP_REL} '{c['title']}': '{ref}' is already placed under '{placed[ident][1]}'"
                    )
                    continue
                placed[ident] = (d["key"], c["title"])
    unplaced = [p["title"] for p in problems if (p["key"] or p["title"]) not in placed]
    return placed, errors, unplaced


def replace_capability_map_refs(path, new_ref):
    """Rewrite the problem refs of the capability map file at `path` in place: each ref
    becomes `new_ref(ref)`. Only the refs change: every other field, hand-added ones
    included, and the key order stay as they are. True when the file changed."""
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    changed = False
    for d in data.get("domains") or []:
        for c in (d.get("capabilities") or []) if isinstance(d, dict) else []:
            if isinstance(c, dict) and isinstance(c.get("problems"), list):
                refs = [new_ref(r) if isinstance(r, str) else r for r in c["problems"]]
                changed |= refs != c["problems"]
                c["problems"] = refs
    if changed:
        with open(path, "w", encoding="utf8", newline="\n") as fh:
            fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return changed


def write_capability_map_file(path, cmap):
    """Write a capability map (`load_capability_map`'s shape) back: its extra keys first."""
    data = {
        **cmap.get("extra", {}),
        "root": cmap["root"],
        "domains": [
            {"key": d["key"], "title": d["title"], "summary": d["summary"], "capabilities": d["capabilities"]}
            for d in cmap["domains"]
        ],
        "relations": cmap["relations"],
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
