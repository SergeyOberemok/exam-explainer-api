"""Create Obsidian notes for NEW raw DB records (ids not yet in the vault).

Usage:
  python -I scripts/new_from_raw.py [vault_dir] [--dry-run] [--only <id>] [--title <id>=<Name>]...

vault_dir defaults to ../claude-exam-questions (qlib.DEFAULT_VAULT).

- Reads <vault>/raw/*.json (written by export_raw.py), skips every record whose id is already in a note's frontmatter.
- Renders Templates/Question_Template.md into Questions/<raw folder>/<title>.md.
- Never overwrites or edits an existing note.
Exit code 1 if any record was invalid.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
import qlib  # noqa: E402


def parse_args(argv):
    opts = {"vault": None, "dry": False, "only": None, "titles": {}}
    it = iter(argv)
    for a in it:
        if a == "--dry-run":
            opts["dry"] = True
        elif a == "--only":
            opts["only"] = next(it, None)
        elif a == "--title":
            kv = next(it, "")
            k, _, v = kv.partition("=")
            if not v:
                sys.exit("--title expects <id>=<Name>")
            opts["titles"][k] = v
        elif a.startswith("--"):
            sys.exit(f"unknown option {a}")
        elif opts["vault"] is None:
            opts["vault"] = a
        else:
            sys.exit("only one vault directory expected")
    return opts


def main():
    o = parse_args(sys.argv[1:])
    vault = qlib.resolve_vault(o["vault"])
    tpl = qlib.load_template(vault)
    known = qlib.existing_ids(vault)
    taken = {os.path.splitext(os.path.basename(p))[0].lower() for p in glob.glob(os.path.join(vault, "**", "*.md"), recursive=True)}

    created = skipped = errors = 0
    for path in sorted(glob.glob(os.path.join(vault, "raw", "*.json"))):
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"ERROR  {name}: {e}")
            errors += 1
            continue
        err = qlib.validate(d)
        if err:
            print(f"ERROR  {name}: {err}")
            errors += 1
            continue
        if o["only"] and d["id"] != o["only"]:
            continue
        if d["id"] in known:
            skipped += 1
            continue

        title = qlib.safe_filename(o["titles"].get(d["id"]) or qlib.make_title(d["stem"]))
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

        folder = qlib.safe_filename(d["folder"])
        target = os.path.join(vault, "Questions", folder, title + ".md")
        try:
            content = qlib.render_template(tpl, d, title, qlib.default_tags(d), None, [])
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
