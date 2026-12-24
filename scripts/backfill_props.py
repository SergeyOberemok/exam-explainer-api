"""Add missing `category` and `status` to hand-written notes (those without raw `id`).

Usage: python -I scripts/backfill_props.py [vault] [--dry-run]
(vault defaults to VAULT_PATH, else ../claude-exam-questions)

- category = the note's folder name under Questions/.
- status   = "reviewed" if the note has a rating, otherwise "new".
- Never touches notes that already have the property; keeps CRLF/LF as is.
- domain_num / scenario / stage are NOT guessed (they come from raw data only).
"""

import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib import parse_flags, resolve_vault  # noqa: E402


def main():
    args, flags = parse_flags(sys.argv[1:], {"--dry-run"})
    if len(args) > 1:
        sys.exit(__doc__)
    vault, dry = resolve_vault(args[0] if args else None), "--dry-run" in flags
    changed = 0
    for f in glob.glob(os.path.join(vault, "Questions", "**", "*.md"), recursive=True):
        with open(f, encoding="utf8", newline="") as fh:
            t = fh.read()
        m = re.match(r"(---\r?\n)(.*?)(\r?\n---)", t, re.S)
        if not m:
            continue
        fm = m.group(2)
        nl = "\r\n" if "\r\n" in t else "\n"
        add = []
        if not re.search(r"^category:", fm, re.M):
            cat = os.path.basename(os.path.dirname(f)).replace('"', '\\"')
            add.append(f'category: "{cat}"')
        if not re.search(r"^status:", fm, re.M):
            add.append("status: " + ("reviewed" if re.search(r"^rating:\s*\d+", fm, re.M) else "new"))
        if not add:
            continue
        changed += 1
        if not dry:
            out = t[: m.end(2)] + nl + nl.join(add) + t[m.end(2) :]
            with open(f, "w", encoding="utf8", newline="") as fh:
                fh.write(out)
    print(("DRY RUN: " if dry else "") + f"notes changed={changed}")


main()
