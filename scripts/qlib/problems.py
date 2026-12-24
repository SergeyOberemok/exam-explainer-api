"""The problem hubs, `Wiki/problems.json`."""

import json
import os
import re

from qlib.text import page_name

PROBLEMS_REL = os.path.join("Wiki", "problems.json")


PROBLEMS_DIR = os.path.join("Wiki", "Problems")


# The problems as the database holds them after the last push (scripts/push_findings.py),
# exported by export_raw.py: the same shape as Wiki/problems.json, with each hub's synthesis.
RAW_PROBLEMS_REL = os.path.join("raw", "_problems.json")


def load_problems(vault, rel=PROBLEMS_REL):
    """The problem hubs Claude curated in Wiki/problems.json (or `rel`, e.g.
    RAW_PROBLEMS_REL), as (problems, errors).

    Each problem is {"title", "summary", "questions": [raw id, ...], "see": [page name, ...],
    "key": stable key or None (given by the first push), "synthesis": str ("" unless the
    file has one: the raw export does)}. No file means no problems and no error; a file
    that does not have this shape gives errors (strings) and no problems."""
    PROBLEMS_REL = rel
    path = os.path.join(vault, rel)
    if not os.path.exists(path):
        return [], []
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        return [], [f"{PROBLEMS_REL}: {e}"]
    items = data.get("problems") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return [], [f"{PROBLEMS_REL}: expected an object with a 'problems' list"]
    errors, seen, keys, out = [], set(), set(), []
    for n, p in enumerate(items, 1):
        where = f"{PROBLEMS_REL} problem {n}"
        if not isinstance(p, dict):
            errors.append(f"{where}: not an object")
            continue
        title = p.get("title")
        if not isinstance(title, str) or not title.strip():
            errors.append(f"{where}: no title")
            continue
        title = title.strip()
        where = f"{PROBLEMS_REL} '{title}'"
        if page_name(title) != title or title.lower().endswith(".md"):
            errors.append(f"{where}: a title may not hold \\ / : * ? \" < > | [ ] # ^ or end in '.' or '.md'")
        if title.lower() in seen:
            errors.append(f"{where}: title used twice")
        seen.add(title.lower())
        qs = p.get("questions")
        if not isinstance(qs, list) or not qs or not all(isinstance(q, str) and q for q in qs):
            errors.append(f"{where}: 'questions' must be a non-empty list of question ids")
            qs = []
        elif len(set(qs)) != len(qs):
            errors.append(f"{where}: a question is listed twice")
        summary = p.get("summary") or ""
        see = p.get("see") or []
        if not isinstance(summary, str):
            errors.append(f"{where}: 'summary' must be a string")
            summary = ""
        if not isinstance(see, list) or not all(isinstance(s, str) and s for s in see):
            errors.append(f"{where}: 'see' must be a list of page names")
            see = []
        key = p.get("key")
        if key is not None and (not isinstance(key, str) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", key)):
            errors.append(f"{where}: 'key' must be a slug (kebab-case)")
            key = None
        elif key is not None and key in keys:
            errors.append(f"{where}: key '{key}' used twice")
        if key is not None:
            keys.add(key)
        synthesis = p.get("synthesis") or ""
        if not isinstance(synthesis, str):
            errors.append(f"{where}: 'synthesis' must be a string")
            synthesis = ""
        out.append(
            {
                "title": title,
                "summary": summary.strip(),
                "questions": qs,
                "see": see,
                "key": key,
                "synthesis": synthesis.strip(),
            }
        )
    return ([], errors) if errors else (out, [])


def write_problems_file(path, problems, extra=None):
    """Write Wiki/problems.json: `extra` (e.g. method, updated) first, then the problems
    with their key (when they have one) and without synthesis (that lives in the hub page)."""
    items = []
    for p in problems:
        item = {"key": p["key"]} if p.get("key") else {}
        item.update(
            {"title": p["title"], "summary": p["summary"], "questions": p["questions"], "see": p["see"]}
        )
        items.append(item)
    data = {**(extra or {}), "problems": items}
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def resolve_problem_ref(by_ref, ref):
    """What a capability map ref names in `by_ref` (keys, and titles in lower case): a key,
    else a title in any case; None when nothing. The API resolves refs the same way
    (`findings.rules.resolve_ref`)."""
    return by_ref.get(ref) or by_ref.get(ref.lower())
