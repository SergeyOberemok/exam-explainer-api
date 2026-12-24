"""Create Obsidian notes for NEW raw DB records (ids not yet in the vault).

Usage:
  python -I scripts/new_from_raw.py [vault_dir] [--dry-run] [--only <id>] [--title <id>=<Name>]...

vault_dir defaults to VAULT_PATH, else ../claude-exam-questions (default_vault).

- Reads <vault>/raw/*.json (written by export_raw.py; `_*.json` such as the catalog are not
  questions), skips every record whose id is already in a note's frontmatter.
- Renders Templates/Question_Template.md into Questions/<raw folder>/<title>.md.
- Never overwrites or edits an existing note.
Exit code 1 if any record was invalid.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib.notes import default_tags, load_template, render_template, validate
from qlib.pages import wiki_page_names
from qlib.problems import RAW_PROBLEMS_REL, load_problems
from qlib.text import make_title, safe_filename
from qlib.vault import existing_ids, load_catalog, parse_flags, raw_paths, resolve_vault

# Wiki pages (chapters, objectives) are linked by basename too, so a question may not
# take one of their names; build_wiki.py checks the other direction.


def parse_args(argv):
    pos, flags = parse_flags(argv, {"--dry-run"}, valued={"--only", "--title"})
    if len(pos) > 1:
        sys.exit("only one vault directory expected")
    titles = {}
    for kv in flags.get("--title", []):
        k, _, v = kv.partition("=")
        if not v:
            sys.exit("--title expects <id>=<Name>")
        titles[k] = v
    only = flags.get("--only", [None])[-1]
    return {"vault": pos[0] if pos else None, "dry": "--dry-run" in flags, "only": only, "titles": titles}


def main():
    o = parse_args(sys.argv[1:])
    vault = resolve_vault(o["vault"])
    tpl = load_template(vault)
    known = existing_ids(vault)
    taken = {
        os.path.splitext(os.path.basename(p))[0].lower()
        for p in glob.glob(os.path.join(vault, "**", "*.md"), recursive=True)
    }
    taken |= {n.lower() for n in wiki_page_names(load_catalog(vault))}
    taken |= {p["title"].lower() for p in load_problems(vault)[0]}  # hub pages not built yet
    taken |= {p["title"].lower() for p in load_problems(vault, RAW_PROBLEMS_REL)[0]}

    created = skipped = errors = 0
    paths = raw_paths(vault)
    if o["only"]:  # raw files are named <id>.json
        paths = [p for p in paths if os.path.basename(p) == f"{o['only']}.json"]
        if not paths:
            sys.exit(f"no raw/{o['only']}.json")
    for path in paths:
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"ERROR  {name}: {e}")
            errors += 1
            continue
        err = validate(d)
        if err:
            print(f"ERROR  {name}: {err}")
            errors += 1
            continue
        if d["id"] in known:
            skipped += 1
            continue

        # The title of the last pushed improvement pass (push_findings.py) when there is one.
        title = safe_filename(o["titles"].get(d["id"]) or d.get("title") or make_title(d["stem"]))
        if title.lower().endswith(
            ".md"
        ):  # "…CLAUDE.md.md": Obsidian reads [[…CLAUDE.md]] as a file extension
            title += " file"
        if not title:
            print(f"ERROR  {name}: empty title")
            errors += 1
            continue
        if title.lower() in taken:
            title = f"{title} ({d['id'][-4:]})"
        if title.lower() in taken:
            print(f"ERROR  {name}: file name '{title}' already exists")
            errors += 1
            continue
        taken.add(title.lower())

        folder = safe_filename(d["folder"])
        target = os.path.join(vault, "Questions", folder, title + ".md")
        try:
            content = render_template(tpl, d, title, d.get("tags") or default_tags(d), None)
        except ValueError as e:
            print(f"ERROR  {name}: {e}")
            errors += 1
            continue
        print(f"CREATE {os.path.relpath(target, vault)}")
        created += 1
        if o["dry"]:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "x", encoding="utf8", newline="\n") as fh:  # 'x': never overwrite
            fh.write(content)

    print(f"{'DRY RUN: ' if o['dry'] else ''}created={created} skipped(existing)={skipped} errors={errors}")
    sys.exit(1 if errors else 0)


main()
