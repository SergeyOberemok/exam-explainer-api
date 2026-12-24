"""Shared helpers for the raw -> Obsidian question scripts.

Imported by import_raw.py, new_from_raw.py and normalize_tags.py.
Standard library only.
"""

import glob
import json
import os
import re

# Synonym tags merged into one canonical tag (used by normalize_tags.py and
# applied to default tags of new notes).
MAP = {
    "applications-and-integration": "applications-integration-orchestration",
    "agent-sdk": "claude-agent-sdk",
    "typescript-sdk": "sdk-typescript",
    "compaction": "context-compaction",
    "context-degradation": "context-window-degradation",
    "context-engineering-strategies": "context-engineering",
    "few-shot-prompting": "few-shot",
    "human-in-the-loop-approvals": "human-in-the-loop",
    "stop-reasons": "stop-reason",
    "structured-outputs": "structured-output",
    "sub-agents": "subagents",
    "tool-result": "tool-results",
    "retry-logic": "retries",
    "batch-api": "message-batches",
    "prompt-caching-mechanics": "prompt-caching",
    "customer-support-agent": "customer-support",
    "privacy": "data-privacy",
    "rollout": "staged-rollout",
}

TEMPLATE_REL = os.path.join("Templates", "Question_Template.md")

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ENV_FILE = os.path.join(REPO_ROOT, ".env")
# Where the vault is when VAULT_PATH is not set: the sibling folder of the repository.
DEFAULT_VAULT = os.path.normpath(os.path.join(REPO_ROOT, "..", "claude-exam-questions"))


def _env_file_value(name):
    """`name` as set in the repository's .env ("" without one). Reads no other value."""
    try:
        with open(ENV_FILE, encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()
    except FileNotFoundError:
        return ""
    value = ""
    for line in lines:
        m = re.match(rf"\s*(?:export\s+)?{name}\s*=\s*(.*)", line)
        if not m:
            continue
        raw = m.group(1).strip()
        quoted = re.match(r"""(["'])(.*?)\1""", raw)
        value = quoted.group(2) if quoted else re.split(r"(?:^|\s)#", raw)[0].strip()
    return value


def default_vault():
    """The vault the scripts work on without an argument: the VAULT_PATH environment
    variable, else VAULT_PATH in .env, else DEFAULT_VAULT. A relative path is taken
    from the repository folder; an empty value counts as unset."""
    value = os.environ.get("VAULT_PATH", "").strip() or _env_file_value("VAULT_PATH")
    if not value:
        return DEFAULT_VAULT
    return os.path.normpath(os.path.join(REPO_ROOT, os.path.expanduser(value)))


CATALOG_FILE = "_catalog.json"  # raw/ files starting with "_" are not questions

GENERATED_START = "<!-- generated:start (build_wiki.py rewrites this part; write outside it) -->"
GENERATED_END = "<!-- generated:end -->"


def parse_flags(argv, allowed, valued=()):
    """Split argv into (positionals, flags). Exits on an unknown flag, so a typo such as
    --dryrun never turns a preview into a real run. `valued` flags take the next item."""
    pos, flags = [], {}
    it = iter(argv)
    for a in it:
        if a in valued:
            v = next(it, None)
            if v is None:
                raise SystemExit(f"{a} expects a value")
            flags.setdefault(a, []).append(v)
        elif a in allowed:
            flags[a] = True
        elif a.startswith("--"):
            raise SystemExit(f"unknown option {a} (allowed: {', '.join(sorted({*allowed, *valued}))})")
        else:
            pos.append(a)
    return pos, flags


def raw_paths(vault):
    """The question files in raw/, without the catalog and other "_" files."""
    return sorted(
        p for p in glob.glob(os.path.join(vault, "raw", "*.json")) if not os.path.basename(p).startswith("_")
    )


def load_catalog(vault):
    path = os.path.join(vault, "raw", CATALOG_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as fh:
        return json.load(fh)


def page_name(title):
    """The file name (and so the wikilink target) of a wiki page with this title."""
    return safe_filename(title or "")


def link(title):
    name = page_name(title)
    return f"[[{name}]]" if name else ""


WIKI_FIXED_PAGES = ("index", "log", "Misconceptions", "CLAUDE")


def wiki_page_names(catalog):
    """Every page name build_wiki.py writes (company, chapters, objectives, fixed pages)."""
    names = list(WIKI_FIXED_PAGES)
    if catalog:
        names.append(page_name(catalog.get("company")))
        names += [page_name(s["title"]) for s in catalog.get("scenarios") or []]
        names += [page_name(o["title"]) for o in catalog.get("objectives") or []]
    return [n for n in names if n]


PROBLEMS_REL = os.path.join("Wiki", "problems.json")
PROBLEMS_DIR = os.path.join("Wiki", "Problems")


# The problems as the database holds them after the last push (scripts/push_findings.py),
# exported by export_raw.py: the same shape as Wiki/problems.json, with each hub's synthesis.
RAW_PROBLEMS_REL = os.path.join("raw", "_problems.json")
# What build_wiki.py writes below a new page's generated region, for Claude to replace.
SYNTHESIS_HEADING = "## Synthesis"
SYNTHESIS_PLACEHOLDER = (
    "_Claude keeps this part: connections, patterns and open questions across "
    "the pages above. See CLAUDE.md._"
)


def load_problems(vault, rel=PROBLEMS_REL):
    """The problem hubs Claude curated in Wiki/problems.json (or `rel`, e.g.
    RAW_PROBLEMS_REL), as (problems, errors).

    Each problem is {"title", "summary", "questions": [raw id, ...], "see": [page name, ...],
    "key": stable key or None (given by the first push), "synthesis": str ("" unless the
    file has one: the raw export does)}. No file means no problems and no error; a file
    that does not have this shape gives errors (strings) and no problems."""
    PROBLEMS_REL = rel  # noqa: N806 (the messages name the file read)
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


# The capability map Claude curates (domains, capabilities, the problems placed under them,
# how the domains depend on each other), its copy in raw/ after the last push
# (export_raw.py), and the synthesis page build_wiki.py renders it into.
CAPABILITY_MAP_REL = os.path.join("Wiki", "capability_map.json")
RAW_CAPABILITY_MAP_REL = os.path.join("raw", "_capability_map.json")
CAPABILITY_MAP_PAGE = "Claude capability map"
CAPABILITY_MAP_PAGE_REL = os.path.join("Wiki", "Synthesis", f"{CAPABILITY_MAP_PAGE}.md")
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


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
        if not isinstance(key, str) or not _SLUG.fullmatch(key):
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


def resolve_problem_ref(by_ref, ref):
    """What a capability map ref names in `by_ref` (keys, and titles in lower case): a key,
    else a title in any case; None when nothing. The API resolves refs the same way
    (`findings.rules.resolve_ref`)."""
    return by_ref.get(ref) or by_ref.get(ref.lower())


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


ENTITIES_REL = os.path.join("Wiki", "entities.json")
ENTITY_LINKS_REL = os.path.join("Wiki", "entity_links.json")
ENTITIES_DIR = os.path.join("Wiki", "Entities")
RAW_ENTITIES_REL = os.path.join("raw", "_entities.json")
RAW_ENTITY_LINKS_REL = os.path.join("raw", "_entity_links.json")
ENTITY_KINDS = ("claude", "scene", "action")


def _read_json(vault, rel):
    """(data, errors) of a JSON file in the vault; (None, []) when it is missing."""
    path = os.path.join(vault, rel)
    if not os.path.exists(path):
        return None, []
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return json.load(fh), []
    except (OSError, ValueError) as e:
        return None, [f"{rel}: {e}"]


def load_entities(vault, rel=ENTITIES_REL):
    """The entity catalog in `rel` as (catalog, errors): catalog is None when the file is
    missing or malformed (errors say why):

        {"entities": [{"key": slug, "name": str, "kind": "claude"|"scene"|"action",
          "type": str, "icons": [icon key], "aliases": [str], "summary": str}]}

    Other top-level keys are kept in "extra". The icon keys and the spellings are checked
    by the push (`findings.rules.entity_catalog_faults`), which has the icon catalog."""
    data, errors = _read_json(vault, rel)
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
        if not isinstance(key, str) or not _SLUG.fullmatch(key):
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
    data, errors = _read_json(vault, rel)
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


# The relations Claude curates between problem hubs and between learning objectives (typed
# edges; proposed by ICA, reviewed by the user), and their copy in raw/ after the last push.
RELATIONS_REL = os.path.join("Wiki", "relations.json")
RAW_RELATIONS_REL = os.path.join("raw", "_relations.json")
HUB_RELATION_TYPES = ("REQUIRES", "CONTRASTS_WITH", "SAME_PRINCIPLE", "LEADS_TO", "ADVANCED_OF")
OBJECTIVE_RELATION_TYPES = ("REQUIRES",)
RELATION_STATUSES = ("proposed", "reviewed")


def load_relations(vault, rel=RELATIONS_REL):
    """The curated relations in `rel` as (relations, errors): relations is None when the
    file is missing or malformed (errors say why):

        {"hubs": [{"source": problem key, "target": problem key, "type": HUB_RELATION_TYPES,
                   "why": str, "evidence": [question id], "status": "proposed"|"reviewed"}],
         "objectives": [{... objective keys, type "REQUIRES", no evidence}]}

    Other top-level keys (e.g. updated) and an edge's other keys (e.g. "note") are kept:
    the file's extra keys in "extra", an edge's in its "extra". The keys, cycles and
    evidence are checked by the push (`findings.rules.relation_faults`) and build_wiki.py."""
    data, errors = _read_json(vault, rel)
    if data is None:
        return None, errors
    if not isinstance(data, dict):
        return None, [f"{rel}: expected an object with 'hubs' and 'objectives' lists"]
    out = {}
    for side, types in (("hubs", HUB_RELATION_TYPES), ("objectives", OBJECTIVE_RELATION_TYPES)):
        items = data.get(side, [])
        if not isinstance(items, list):
            errors.append(f"{rel}: '{side}' must be a list")
            continue
        edges = []
        for n, e in enumerate(items, 1):
            where = f"{rel} {side} {n}"
            if not isinstance(e, dict):
                errors.append(f"{where}: not an object")
                continue
            ends = [e.get("source"), e.get("target")]
            if not all(isinstance(k, str) and _SLUG.fullmatch(k) for k in ends):
                errors.append(f"{where}: 'source' and 'target' must be keys (kebab-case)")
                continue
            where = f"{rel} {side} {ends[0]} -{e.get('type')}-> {ends[1]}"
            if e.get("type") not in types:
                errors.append(f"{where}: 'type' must be one of {', '.join(types)}")
            if not isinstance(e.get("why"), str) or not e["why"].strip():
                errors.append(f"{where}: no 'why'")
            evidence = e.get("evidence", [])
            if not isinstance(evidence, list) or not all(isinstance(i, str) for i in evidence):
                errors.append(f"{where}: 'evidence' must be a list of question ids")
                evidence = []
            status = e.get("status", "proposed")
            if status not in RELATION_STATUSES:
                errors.append(f"{where}: 'status' must be one of {', '.join(RELATION_STATUSES)}")
            known = ("source", "target", "type", "why", "evidence", "status")
            edges.append(
                {
                    "source": ends[0],
                    "target": ends[1],
                    "type": e.get("type"),
                    "why": (e.get("why") or "").strip(),
                    "evidence": evidence,
                    "status": status,
                    "extra": {k: v for k, v in e.items() if k not in known},
                }
            )
        out[side] = edges
    if errors:
        return None, errors
    out["extra"] = {k: v for k, v in data.items() if k not in ("hubs", "objectives")}
    return out, []


def relations_payload(relations):
    """The relations as the push sends them (`KnowledgeRelations`): no extra keys."""
    return {
        side: [{k: v for k, v in e.items() if k != "extra"} for e in relations[side]]
        for side in ("hubs", "objectives")
    }


def write_relations_file(path, relations):
    """Write relations (`load_relations`'s shape) back: the file's extra keys first, each
    edge's extra keys after its own."""
    data = {**relations.get("extra", {})}
    for side in ("hubs", "objectives"):
        data[side] = [
            {**{k: v for k, v in e.items() if k != "extra"}, **e.get("extra", {})} for e in relations[side]
        ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def hub_synthesis(text):
    """A hub page's synthesis: the text below the generated region without its
    `## Synthesis` heading, "" when there is none or only the placeholder."""
    end = text.find(GENERATED_END)
    if end == -1:
        return ""
    rest = text[end + len(GENERATED_END) :].replace("\r\n", "\n").strip()
    if rest.startswith(SYNTHESIS_HEADING):
        rest = rest[len(SYNTHESIS_HEADING) :].strip()
    return "" if rest in ("", SYNTHESIS_PLACEHOLDER) else rest


APART_HEADING = "### What sets each one apart"
_APART_LINK = re.compile(r"^\s*-\s*\[\[([^\]|#]+)")


def apart_titles(synthesis):
    """The question note titles the synthesis's "What sets each one apart" list links,
    in its order (the first link of each item); [] without the block."""
    start = synthesis.find(APART_HEADING)
    if start == -1:
        return []
    titles = []
    for line in synthesis[start + len(APART_HEADING) :].splitlines():
        if line.startswith("#"):
            break
        m = _APART_LINK.match(line)
        if m:
            titles.append(m.group(1).strip())
    return titles


def teaching_order(question_ids, synthesis, id_of_title):
    """A hub's questions in teaching order: the ones its "What sets each one apart" list
    names, in that order, then the rest as `question_ids` lists them. `id_of_title` maps a
    note title to its question id; a title of another hub or no note is skipped."""
    members = list(dict.fromkeys(question_ids))
    named = [id_of_title[t] for t in apart_titles(synthesis) if id_of_title.get(t) in members]
    named = list(dict.fromkeys(named))
    return named + [i for i in members if i not in named]


def with_hub_synthesis(text, synthesis):
    """`text` with the part below the generated region set to `synthesis` under its heading."""
    end = text.find(GENERATED_END)
    head = text if end == -1 else text[: end + len(GENERATED_END)]
    return f"{head.rstrip()}\n\n{SYNTHESIS_HEADING}\n{synthesis.strip()}\n"


def replace_generated(old, body):
    """`old` with the text between the generated markers set to `body`; the rest is kept.
    Without markers the region is added at the end."""
    region = f"{GENERATED_START}\n{body.rstrip()}\n{GENERATED_END}"
    start, end = old.find(GENERATED_START), old.find(GENERATED_END)
    if start == -1 or end == -1 or end < start:
        return (old.rstrip("\n") + "\n\n" if old.strip() else "") + region + "\n"
    return old[:start] + region + old[end + len(GENERATED_END) :]


def resolve_vault(arg=None):
    """Return the vault directory (argument, else default_vault()); exit if it is not a vault."""
    vault = arg or default_vault()
    if not os.path.isdir(os.path.join(vault, "Questions")):
        raise SystemExit(f"not a vault (no Questions/ folder): {vault}")
    return vault


def norm(s):
    return re.sub(r"\W+", "", s.replace("==", "")).lower()


def yq(s):
    """Escape a string for use inside a YAML double-quoted scalar."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def _t(s):
    return (s or "").replace("\r\n", "\n").strip()


_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)
_TAG_OPEN = re.compile(r"(?<!\\)<(?=[A-Za-z/])")


def md(s):
    """Prose for a note: a `<` that Obsidian would read as the start of an HTML tag (and
    hide, with what follows) is escaped. Code spans and fences are left as they are."""
    parts = _CODE.split(_t(s))  # odd items are the code
    return "".join(p if i % 2 else _TAG_OPEN.sub(r"\\<", p) for i, p in enumerate(parts))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ---------- reading existing notes ----------


def parse_old(text):
    """Return (tags, rating) from an existing note."""
    tags, rating = [], None
    m = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S)
    if m:
        fm = m.group(1)
        tm = re.search(r"^tags:\s*\n((?:\s+- .+\n?)+)", fm + "\n", re.M)
        if tm:
            tags = re.findall(r"^\s+- (.+?)\s*$", tm.group(1), re.M)
        rm = re.search(r"^rating:\s*(\d+)", fm, re.M)
        if rm:
            rating = int(rm.group(1))
    return tags, rating


def note_paths(vault):
    return glob.glob(os.path.join(vault, "Questions", "**", "*.md"), recursive=True)


def existing_ids(vault):
    """Map raw id -> note path, read from note frontmatter."""
    out = {}
    for f in note_paths(vault):
        with open(f, encoding="utf8") as fh:
            head = fh.read(2000)
        m = re.match(r"---\r?\n(.*?)\r?\n---", head, re.S)
        if not m:
            continue
        im = re.search(r'^id:\s*"?(\w+)"?\s*$', m.group(1), re.M)
        if im:
            out[im.group(1)] = f
    return out


# ---------- titles and filenames ----------


def make_title(stem, limit=70):
    """First clause of the stem, cut at a word boundary."""
    s = re.sub(r"\s+", " ", _t(stem))
    s = re.split(r"(?<=[.?;!])\s|\s—\s", s, maxsplit=1)[0]
    s = s.rstrip(".?;!").replace("/", " ").replace("\\", " ")
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0]
    words = s.strip(" ,:-–—").split(" ")
    while len(words) > 1 and words[-1].lower().strip(",:;") in STOPWORDS:
        words.pop()  # do not end a title on a dangling article/preposition
    return " ".join(words).strip(" ,:-–—") or "Untitled question"


def folder_ok(folder):
    """True if `folder` is a single plain directory name (no separators, drive, '..')."""
    f = str(folder)
    return bool(f) and f == safe_filename(f) and f not in (".", "..")


STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "so",
    "and",
    "in",
    "for",
    "that",
    "with",
    "is",
    "are",
    "on",
    "by",
    "or",
    "it",
    "its",
    "this",
    "as",
    "at",
    "from",
    "which",
    "when",
    "than",
    "has",
    "have",
}


def safe_filename(name):
    """Remove characters illegal on Windows or awkward in wikilinks."""
    name = re.sub(r'[\\/:*?"<>|\[\]#^]', "", name)
    name = re.sub(r"[\x00-\x1f]", "", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(". ")
    return name


def default_tags(d):
    scen = d.get("scenario") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    tags = [slug(d["folder"]), scen.get("key") or "", f"domain-{dm.group(1)}" if dm else ""]
    out = []
    for t in tags:
        t = MAP.get(t, t)
        if t and t not in out:
            out.append(t)
    return out


# ---------- validation ----------

REQUIRED = ("id", "section", "folder", "source", "assessment_type", "stem", "explanation", "answers")


def validate(d):
    """Return an error string, or None if the record can be rendered."""
    if not isinstance(d, dict):
        return "not a JSON object"
    for k in REQUIRED:
        if not d.get(k):
            return f"missing '{k}'"
    if not re.fullmatch(r"\w+", str(d["id"])) or re.fullmatch(r"[0-9]+(e[0-9]+)?", str(d["id"]), re.I):
        return "id has unexpected characters or would be read as a number by YAML"
    if not folder_ok(d["folder"]):
        return "folder is not a single plain directory name"
    for k in ("section", "assessment_type"):
        if not isinstance(d[k], str):
            return f"'{k}' must be a string"
    scen = d.get("scenario") or {}
    story = d.get("story") or {}
    for k in ("key", "title"):  # null when no chapter claims the scenario paragraph
        if not isinstance(scen.get(k) or "", str):
            return f"scenario.{k} must be a string"
    if not isinstance(story.get("stage") or "", str):
        return "story.stage must be a string"
    for k in ("objectives", "game"):
        if d.get(k) is not None and not isinstance(d[k], dict):
            return f"'{k}' must be an object or null"
    ans = d["answers"]
    if not isinstance(ans, list) or not all(
        isinstance(a, dict) and a.get("letter") and a.get("text") for a in ans
    ):
        return "answers need 'letter' and 'text'"
    right = [a["letter"] for a in ans if a.get("correct")]
    if not right:
        return "no correct answer"
    cr = d.get("correct_response")
    if cr is not None and sorted(cr) != sorted(right):
        return f"correct_response {cr} disagrees with answers {right}"
    return None


# ---------- template rendering ----------

_OPEN = re.compile(r"^<!-- (\w+) -->$")
_PH = re.compile(r'("?)\{\{(\w+)\}\}("?)')
_WHOLE = re.compile(r"\{\{(\w+)\}\}")


IMPACT_CALLOUT = {"success": "success", "partial": "warning", "failure": "failure"}


def _outcome_body(o, misconception):
    """The lines of one strategy's callout (without the leading '> ')."""
    lines = [f"- *{b['kind']}*: {md(b['text'])}" for b in o.get("beats") or [] if _t(b.get("text"))]
    for label, value in (
        ("Consequence", o.get("consequence")),
        ("Finding", o.get("finding")),
        ("Next move", o.get("next_move")),
        ("Why", o.get("reason")),
        ("Misconception", misconception),
    ):
        if _t(value):
            lines += ["", f"**{label}:** {md(value)}"]
    gaps = [md(g) for g in o.get("gaps") or [] if _t(g)]
    if gaps:
        lines += ["", "**Gaps:**"] + [f"- {g}" for g in gaps]
    return "\n".join(lines).strip("\n")


def _explainer_block(d):
    """The "In simple words" callout (`pipeline/explainer.py`), with the cause and the
    result of each wrong answer from the question's case; [] without an explainer."""
    e = d.get("explainer")
    if not e:
        return []
    case = d.get("case") or {}
    correct = {a["letter"] for a in d["answers"] if a.get("correct")}

    def cell(text):
        return md(text).replace("|", "\\|").replace("\n", " ")

    def items(lines):
        return "\n".join(f"- {line}" for line in lines)

    table = [
        "| Option | " + " | ".join(cell(t) for t in e["tests"]) + " |",
        "| --- |" + " --- |" * len(e["tests"]),
    ]
    for o in e["options"]:
        name = f"**{o['answer']}** (correct)" if o["answer"] in correct else o["answer"]
        cells = [("✅ " if r["passes"] else "❌ ") + cell(r["result"]) for r in o["results"]]
        table.append(f"| {name} | " + " | ".join(cells) + " |")
    wrong = [f"**{w['answer']}**: {md(w['then'])}" for w in case.get("if_wrong") or []]
    terms = [f"**{md(t['term'])}**: {md(t['meaning'])}" for t in e.get("terms") or []]
    ignore = [md(i) for i in e.get("ignore") or []]
    return [
        {
            "cause": md(case.get("cause")),
            "fact": md(e.get("fact")),
            "explainer_table": "\n".join(table),
            "if_wrong": items(wrong),
            "trap_letter": e["trap"]["answer"],
            "trap_shared": md(e["trap"]["shared"]),
            "trap_difference": md(e["trap"]["difference"]),
            "terms": items(terms),
            "ignore": items(ignore),
            "explainer_rule": md(e["rule"]),
            "_blocks": {
                "explainer_cause": [{}] if _t(case.get("cause")) else [],
                "explainer_fact": [{}] if _t(e.get("fact")) else [],
                "explainer_wrong": [{}] if wrong else [],
                "explainer_terms": [{}] if terms else [],
                "explainer_ignore": [{}] if ignore else [],
            },
        }
    ]


def build_context(d, title, tags, rating):
    story = d.get("story") or {}
    scen = d.get("scenario") or {}
    obj = d.get("objectives") or {}
    game = d.get("game") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    answers = d["answers"]
    correct = [a for a in answers if a.get("correct")]
    misconceptions = {x["answer"]: x for x in obj.get("distractors") or [] if _t(x.get("misconception"))}
    objective_titles = [k["title"] for k in obj.get("keys") or [] if k.get("title")]
    ctx = {
        "id": d["id"],
        "title": title,
        "tags": "\n".join(f"  - {t}" for t in tags),
        "rating": None if rating is None else f"rating: {rating}",
        "domain": d["section"],
        "domain_num": dm.group(1) if dm else "0",
        "category": d["folder"],
        "scenario": scen.get("key") or "",
        "scenario_title": scen.get("title") or "",
        "chapter_link": link(scen.get("title")),
        "stage": story.get("stage") or "",
        "order": "" if story.get("order") is None else str(story["order"]),
        "objective_links": "\n".join(f'  - "{yq(link(t))}"' for t in objective_titles),
        "objectives_inline": ", ".join(link(t) for t in objective_titles),
        "difficulty": "" if obj.get("difficulty") is None else str(obj["difficulty"]),
        "level": obj.get("level") or "",
        "story_win": md(story.get("win")),
        "story_fail": md(story.get("fail")),
        "ask": md(game.get("ask")),
        "rule": md(game.get("rule")),
        "type": d["assessment_type"],
        "correct": "[" + ", ".join(a["letter"] for a in correct) + "]",
        "source": os.path.splitext(d["source"])[0],
        "scenario_paragraph": md(scen.get("paragraph")),
        "stem": md(d["stem"]),
        "answer": "\n".join(f"**{a['letter']}.** {md(a['text'])}" for a in correct),
        "explanation": md(d["explanation"]),
        "story_beat": md(story.get("beat")),
    }
    blocks = {
        "scenario": [{}] if ctx["scenario_paragraph"] else [],
        "story": [{}] if ctx["story_beat"] else [],
        "options": [
            {"letter": a["letter"], "text": md(a["text"]), "mark": "✅" if a.get("correct") else "❌"}
            for a in answers
        ],
        "explainer": _explainer_block(d),
        "feedback": [
            {
                "letter": a["letter"],
                "callout_kind": "success" if a.get("correct") else "failure",
                "callout_label": f"{a['letter']} — " + ("why correct" if a.get("correct") else "why not"),
                "feedback": md(a.get("feedback")),
            }
            for a in answers
            if _t(a.get("feedback"))
        ],
        "misconceptions_section": [{}] if misconceptions else [],
        "misconceptions": [
            {
                "letter": x["answer"],
                "misconception": md(x["misconception"]),
                "confused": f" · confused with {link(x['confused_with_title'])}"
                if x.get("confused_with_title")
                else "",
            }
            for x in misconceptions.values()
        ],
        "outcomes_section": [{}] if game.get("outcomes") else [],
        "outcomes": [
            {
                "letter": o["answer"],
                "label": md(o.get("label")) or "(strategy)",
                "impact": o.get("impact") or "",
                "outcome_kind": IMPACT_CALLOUT.get(o.get("impact"), "note"),
                "outcome_body": _outcome_body(
                    o, (misconceptions.get(o["answer"]) or {}).get("misconception")
                ),
                # The steps the answer would take, as the game shows them before answering.
                "_blocks": {
                    "steps": [{"steps_mermaid": o["steps_mermaid"]}] if o.get("steps_mermaid") else []
                },
            }
            for o in game.get("outcomes") or []
        ],
        "playthrough": [{}] if game else [],
        "rule": [{}] if _t(game.get("rule")) else [],
        "briefing": [
            {"role": p["role"].replace("_", " "), "text": md(p["text"])} for p in game.get("briefing") or []
        ],
        "map": [{"map_mermaid": game["map_mermaid"]}] if game.get("map_mermaid") else [],
        "resolution": [{"resolution_mermaid": game["resolution_mermaid"]}]
        if game.get("resolution_mermaid")
        else [],
        "requirements": [{"requirement": md(r)} for r in game.get("answer_requirements") or []],
        # The payoff of the briefing's analogy, shown after answering.
        "analogy": [{"analogy_payoff": md(game["analogy"])}] if _t(game.get("analogy")) else [],
        "story_lines": [{}] if story.get("win") or story.get("fail") else [],
    }
    return ctx, blocks


def _line(ln, ctx):
    """Render one template line into a list of output lines."""
    m = _WHOLE.fullmatch(ln.strip())
    if m and m.group(1) in ctx:
        v = ctx[m.group(1)]
        return v.split("\n") if v else []
    empty = []

    def sub(mm):
        name = mm.group(2)
        if name not in ctx or ctx[name] is None:
            return mm.group(0)
        v = ctx[name]
        if not v:
            empty.append(name)
        if mm.group(1) and mm.group(3):  # "{{x}}" -> YAML-escaped quoted scalar
            return '"' + yq(v) + '"'
        if ln.startswith(">"):
            v = v.replace("\n", "\n> ")
        return mm.group(1) + v + mm.group(3)

    res = _PH.sub(sub, ln)
    parts = res.split("\n")
    if ln.startswith(">") or empty:
        parts = [p.rstrip() for p in parts]
    return parts


def _render(lines, ctx, blocks):
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        m = _OPEN.match(ln.strip())
        if m:
            name = m.group(1)
            if name not in blocks:
                raise ValueError(f"template block '{name}' is not known")
            close = f"<!-- /{name} -->"
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == close), None)
            if end is None:
                raise ValueError(f"template block '{name}' is not closed")
            for sub_ctx in blocks[name]:
                # An item may carry blocks of its own ("_blocks"), rendered per item.
                inner = {k: v for k, v in sub_ctx.items() if k != "_blocks"}
                out += _render(lines[i + 1 : end], {**ctx, **inner}, {**blocks, **sub_ctx.get("_blocks", {})})
            i = end + 1
            continue
        out += _line(ln, ctx)
        i += 1
    return out


def load_template(vault):
    with open(os.path.join(vault, TEMPLATE_REL), encoding="utf8") as fh:
        return fh.read().replace("\r\n", "\n")


def render_template(tpl, d, title, tags, rating):
    ctx, blocks = build_context(d, title, tags, rating)
    text = "\n".join(_render(tpl.split("\n"), ctx, blocks)).rstrip("\n") + "\n"
    return mark_note(text, highlights_of(d))


# ---------- keyword highlights (`api/pipeline/highlights.py`) ----------
#
# The same matching rule as the API's `highlights.find_spans` (tests/test_highlights.py
# pins that they agree): case-insensitive, a phrase's words match with any whitespace
# between them, a match starts and ends at a word boundary, longer phrases first, a match
# overlapping one already taken skipped.


def phrase_pattern(phrase):
    words = phrase.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def find_spans(text, phrases):
    ordered = sorted({p.strip() for p in phrases if p and p.strip()}, key=lambda p: (-len(p), p.lower()))
    taken = []
    for phrase in ordered:
        pattern = phrase_pattern(phrase)
        if pattern is None:
            continue
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            taken.append((start, end))
    return sorted(taken)


def highlights_of(d):
    """The keywords a raw question carries (`game.highlights`; [] without)."""
    game = d.get("game") if isinstance(d, dict) else None
    phrases = (game or {}).get("highlights") if isinstance(game, dict) else None
    return [p for p in phrases if isinstance(p, str) and p.strip()] if isinstance(phrases, list) else []


# A highlight as `_mark_plain` writes it: `==text==`, no space just inside the marks,
# and no word character, `=`, `\` or `>` right outside them (a match starts and ends at
# a word boundary, and `_mark_plain` skips one next to `\`, `=` or `>`). So text such
# as `a===b`, `x==1 or y==2` or `stop_reason == "end_turn"` is never taken for one, and
# every mark written is one this removes. Marks are read in plain text only (never in
# a `_PROTECTED` span). Mermaid's `==>` lives in fenced blocks, which are never touched.
_MARK = re.compile(r"(?<![\w=\\])==(?=[^\s=>])(.+?)(?<=[^\s=])==(?![\w=>])")
# What a highlight never goes into: inline code, bold labels, wikilinks, comments,
# links, bare URLs and escaped tags (`\<thinking>`, `md`'s escape; a mark inside one
# would split the `\<` from its tag).
_PROTECTED = re.compile(
    r"(`[^`\n]*`|\*\*[^*\n]+\*\*|\[\[[^\]\n]*\]\]|<!--.*?-->|\[[^\]\n]*\]\([^)\n]*\)|https?://\S+"
    r"|\\<(?:[^<>\n]*>)?)"
)
# A match is not marked where the mark would not read back as one (`_MARK`): right
# after `\` (it would escape the `=`) or `=`, or right before `>` or `=`.
_UNMARKABLE_BEFORE = ("\\", "=")
_UNMARKABLE_AFTER = (">", "=")
_QUOTE = re.compile(r"^(?:\s*>)*\s?")
# Sections whose text is left exactly as it is.
_UNTOUCHED_SECTIONS = ("references", "notes")


def _mark_plain(text, phrases):
    out, at = [], 0
    for start, end in find_spans(text, phrases):
        before = text[start - 1] if start else ""
        if before in _UNMARKABLE_BEFORE or text[end : end + 1] in _UNMARKABLE_AFTER:
            continue
        out.append(text[at:start])
        out.append(f"=={text[start:end]}==")
        at = end
    out.append(text[at:])
    return "".join(out)


def _unmark_plain(text):
    return _MARK.sub(r"\1", text)


def _each_plain(line, edit):
    """`line` with `edit` applied to its plain text only, never to a protected span."""
    parts = _PROTECTED.split(line)
    # `split` with one group: plain text at even positions, protected spans at odd ones.
    return "".join(p if i % 2 else edit(p) for i, p in enumerate(parts))


def _mark_line(line, phrases):
    return _each_plain(
        line, lambda p: _mark_plain(_unmark_plain(p), phrases) if phrases else _unmark_plain(p)
    )


def _note_lines(text):
    """Yield (line, editable) for each line of a note: False for the frontmatter, fenced
    blocks, headings, callout titles and the References and Notes sections."""
    lines = text.split("\n")
    fm_end = -1
    if lines and lines[0].strip() == "---":
        fm_end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), -1)
    fence = untouched = False
    for i, line in enumerate(lines):
        if i <= fm_end:
            yield line, False
            continue
        body = line[len(_QUOTE.match(line).group(0)) :]
        if body.lstrip().startswith("```"):
            fence = not fence
            yield line, False
            continue
        if fence:
            yield line, False
            continue
        if body.startswith("#"):
            untouched = body.lstrip("#").strip().lower() in _UNTOUCHED_SECTIONS
            yield line, False
            continue
        if untouched or body.lstrip().startswith("[!"):
            yield line, False
            continue
        yield line, True


def unmark_note(text):
    """The note without the highlights in its editable lines' plain text."""
    return "\n".join(_each_plain(line, _unmark_plain) if ok else line for line, ok in _note_lines(text))


def same_words(a, b):
    """Whether two versions of a note differ by highlight marks alone: the same once
    their marks are removed, and the same but for `=`, so a literal `==` that `_MARK`
    took for a mark can never be lost unnoticed."""
    return unmark_note(a) == unmark_note(b) and a.replace("=", "") == b.replace("=", "")


def mark_note(text, phrases):
    """The note with its old highlights removed and every match of `phrases` (by the
    rule above) highlighted, in its editable lines' plain text only. Markup only:
    `same_words(result, text)`."""
    phrases = [p for p in phrases if p and p.strip()]
    out = []
    for line, ok in _note_lines(text):
        out.append(_mark_line(line, phrases) if ok else line)
    return "\n".join(out)
