"""Regenerate EXISTING Obsidian question notes from raw DB JSON (new ones: new_from_raw.py).

Usage: python -I scripts/import_raw.py [vault_dir] [--dry-run] [--force] [--only ID[,ID...]]...
(vault_dir defaults to VAULT_PATH, else ../claude-exam-questions)

- Matches each raw record to an existing note by id (frontmatter) or normalised stem text.
- Carries over tags, rating, References links and title from the old note.
- Writes the note into Questions/<raw folder>/<same filename>.
- Everything is matched and validated BEFORE any file is written; any problem aborts the run.
- Notes that were already reviewed (status other than "new") or that have a "##### Notes"
  section are SKIPPED unless --force is given. With --force, status and the Notes section are kept.
- Notes with no raw source are left untouched.
- --only (repeatable, or comma-separated ids) re-renders just those questions' notes; an id
  without a raw file aborts the run. Re-rendering replaces hand markup in the body (the
  keyword ==highlights== are written again from raw `game.highlights`), so limit it to the
  notes whose question changed.
- Prints PUSH for a note whose file name or tags differ from the title and tags the last
  pushed improvement pass stored (raw `title`, `tags`): the vault is ahead of the database,
  so run push_findings.py. The note keeps its own.
"""

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib import (  # noqa: E402
    load_template,
    norm,
    parse_flags,
    parse_old,
    raw_paths,
    render_template,
    resolve_vault,
    safe_filename,
    validate,
)


def read(path):
    with open(path, encoding="utf8") as fh:
        return fh.read().replace("\r\n", "\n")


def status_of(text):
    m = re.search(r"^status:\s*(\S+)", text.split("\n---", 1)[0], re.M)
    return m.group(1) if m else None


def notes_section(text):
    m = re.search(r"^#{1,6} Notes\s*$", text, re.M)
    return text[m.start() :].rstrip("\n") if m else ""


def main():
    args, flags = parse_flags(sys.argv[1:], {"--dry-run", "--force"}, valued={"--only"})
    dry, force = "--dry-run" in flags, "--force" in flags
    if len(args) > 1:
        sys.exit(__doc__)
    vault = resolve_vault(args[0] if args else None)
    tpl = load_template(vault)
    raws, problems = [], []
    only = {i.strip() for v in flags.get("--only", []) for i in v.split(",") if i.strip()}
    paths = raw_paths(vault)
    if only:
        paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] in only]
        missing = only - {os.path.splitext(os.path.basename(p))[0] for p in paths}
        if missing:
            sys.exit(f"no raw file for: {', '.join(sorted(missing))}")
    for f in paths:
        try:
            raws.append(json.loads(read(f)))
        except (OSError, ValueError) as e:
            problems.append(f"UNREADABLE {os.path.basename(f)}: {e}")
    qdir = os.path.join(vault, "Questions")
    notes = {f: read(f) for f in glob.glob(os.path.join(qdir, "**", "*.md"), recursive=True)}
    idx = {f: norm(t) for f, t in notes.items()}

    # ---- pass 1: match + validate + render in memory, write nothing ----
    plan, used, targets, ahead = [], set(), set(), []
    for d in raws:
        err = validate(d)
        if err:
            problems.append(f"INVALID {d.get('id')}: {err}")
            continue
        hits = [
            f
            for f, t in notes.items()
            if re.search(rf'^id:\s*"?{re.escape(d["id"])}"?\s*$', t.split("\n---", 1)[0], re.M)
        ]
        if len(hits) != 1:
            key = norm(d["stem"])[:120]
            hits = [f for f, t in idx.items() if key in t and f not in used]
        if len(hits) != 1:
            problems.append(f"UNMATCHED {d['id']} hits={len(hits)}")
            continue
        old = hits[0]
        used.add(old)
        old_text = notes[old]
        title = os.path.splitext(os.path.basename(old))[0]
        tags, rating = parse_old(old_text)
        if (d.get("title") and d["title"] != title) or (d.get("tags") and d["tags"] != tags):
            ahead.append(title)
        edited = status_of(old_text) not in (None, "new") or bool(notes_section(old_text))
        if edited and not force:
            plan.append((old, None, "SKIP (reviewed/has Notes; use --force)", None))
            continue
        new = os.path.join(qdir, safe_filename(d["folder"]), os.path.basename(old))
        if os.path.normcase(os.path.normpath(old)) != os.path.normcase(os.path.normpath(new)) and (
            os.path.exists(new) or new in targets
        ):
            problems.append(f"TARGET EXISTS {os.path.relpath(new, vault)}")
            continue
        targets.add(new)
        content = render_template(tpl, d, title, tags, rating)
        if edited:  # --force: keep review state and hand-written notes
            st = status_of(old_text)
            if st:
                content = re.sub(r"^status:.*$", f"status: {st}", content, count=1, flags=re.M)
            ns = notes_section(old_text)
            if ns:
                content = content.rstrip("\n") + "\n\n" + ns + "\n"
        plan.append((old, new, "", content))

    if problems:
        print("\n".join(problems))
        sys.exit(f"aborted: {len(problems)} problem(s), nothing written")

    # ---- pass 2: write ----
    moves = skipped = 0
    folders = {}
    for old, new, note, content in plan:
        if new is None:
            skipped += 1
            print(f"{note}: {os.path.relpath(old, qdir)}")
            continue
        moved = os.path.normcase(os.path.normpath(old)) != os.path.normcase(os.path.normpath(new))
        moves += moved
        folders[os.path.basename(os.path.dirname(new))] = (
            folders.get(os.path.basename(os.path.dirname(new)), 0) + 1
        )
        print(
            ("MOVE " if moved else "KEEP ")
            + os.path.relpath(old, qdir)
            + (" -> " + os.path.relpath(new, qdir) if moved else "")
        )
        if dry:
            continue
        os.makedirs(os.path.dirname(new), exist_ok=True)
        with open(new, "w", encoding="utf8", newline="\n") as fh:
            fh.write(content)
        if moved:
            os.remove(old)
    for title in ahead:
        print(f"PUSH {title} (title or tags differ from the last push: run push_findings.py)")
    print(
        f"{'DRY RUN: ' if dry else ''}matched={len(used)} skipped={skipped} moves={moves} folders={folders}"
    )


main()
