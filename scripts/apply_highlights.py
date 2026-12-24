"""Highlight each question note's keywords (`==...==`) from its raw export.

Retired since 2026-12-20: the keywords step is switched off and its phrases were removed
(`prune_step_data.py`), so `raw/` carries none and a run only clears old marks.

Usage: python -I scripts/apply_highlights.py [vault] [--only ID[,ID...]] [--dry-run] [--check]
(vault defaults to VAULT_PATH, else ../claude-exam-questions)

The keywords are `game.highlights` in `raw/<id>.json` (`export_raw.py`; picked by the
pipeline's `highlights` step, `api/pipeline/highlights.py`). For each note the old
highlights are removed and every match of the keywords is highlighted, by the rule the
game uses (`qlib.find_spans`), in the note's text only: never the frontmatter, headings,
callout titles, fenced blocks (Mermaid's `==>` included), inline code, `**bold**`
labels, links, escaped tags (`\\<tag>`), or the References and Notes sections, and
never right beside `\\`, `=` or `>` (so a literal `a==b` is never taken for a mark). A
note whose question has no keywords loses its old highlights. Markup only: a note
whose words would change is refused (`WORDING`). Line endings are kept.
`new_from_raw.py` and `import_raw.py` render the same highlights, so a re-render keeps
them.

--dry-run  lists what would change, writes nothing.
--check    writes nothing and exits 1 when a note is not up to date.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib import (  # noqa: E402
    existing_ids,
    highlights_of,
    mark_note,
    parse_flags,
    resolve_vault,
    same_words,
)


def main():
    args, flags = parse_flags(sys.argv[1:], {"--dry-run", "--check"}, valued={"--only"})
    if len(args) > 1:
        sys.exit(__doc__)
    vault = resolve_vault(args[0] if args else None)
    only = {i.strip() for v in flags.get("--only", []) for i in v.split(",") if i.strip()}
    write = not ("--dry-run" in flags or "--check" in flags)
    notes = existing_ids(vault)
    unknown = only - set(notes)
    if unknown:
        sys.exit(f"no note for id(s): {', '.join(sorted(unknown))}")
    changed = marked = refused = 0
    for qid, path in sorted(notes.items()):
        if only and qid not in only:
            continue
        raw = os.path.join(vault, "raw", f"{qid}.json")
        phrases = []
        if os.path.exists(raw):
            with open(raw, encoding="utf8") as fh:
                phrases = highlights_of(json.load(fh))
        with open(path, encoding="utf8", newline="") as fh:
            old = fh.read()
        crlf = "\r\n" in old
        text = old.replace("\r\n", "\n")
        new = mark_note(text, phrases)
        marked += bool(phrases)
        if new == text:
            continue
        if not same_words(new, text):
            refused += 1
            print(f"WORDING {os.path.relpath(path, vault)}")
            continue
        changed += 1
        if not write:
            print(f"CHANGE {os.path.relpath(path, vault)}")
            continue
        with open(path, "w", encoding="utf8", newline="") as fh:
            fh.write(new.replace("\n", "\r\n") if crlf else new)
    mode = "CHECK: " if "--check" in flags else "DRY RUN: " if not write else ""
    print(f"{mode}notes with keywords={marked} changed={changed} refused={refused}")
    if refused or ("--check" in flags and changed):
        sys.exit(1)


main()
