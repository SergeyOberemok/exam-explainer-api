"""Merge synonym tags in Questions/ frontmatter.

Usage: python -I scripts/normalize_tags.py [vault] [--dry-run]
(vault defaults to VAULT_PATH, else ../claude-exam-questions)
The synonym map lives in TAG_SYNONYMS (shared with new_from_raw.py).
"""

import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib.notes import TAG_SYNONYMS
from qlib.vault import parse_flags, resolve_vault

_args, _flags = parse_flags(sys.argv[1:], {"--dry-run"})
if len(_args) > 1:
    sys.exit(__doc__)
vault = resolve_vault(_args[0] if _args else None)
dry = "--dry-run" in _flags
changed = 0
used = collections.Counter()
for f in glob.glob(os.path.join(vault, "Questions", "**", "*.md"), recursive=True):
    with open(f, encoding="utf8", newline="") as fh:
        t = fh.read()
    m = re.match(r"(---\r?\n)(.*?)(\r?\n---)", t, re.S)
    if not m:
        continue
    fm = m.group(2)
    tm = re.search(r"^tags:\r?\n((?:[ \t]+- .*(?:\r?\n|$))+)", fm + "\n", re.M)
    if not tm:
        continue
    nl = "\r\n" if "\r\n" in t else "\n"
    old = re.findall(r"^[ \t]+- (.+?)\s*$", tm.group(1), re.M)
    new = []
    for x in old:
        y = TAG_SYNONYMS.get(x, x)
        if y != x:
            used[x] += 1
        if y not in new:
            new.append(y)
    if new == old:
        continue
    changed += 1
    block = "".join(f"  - {x}{nl}" for x in new)
    start = m.start(2) + tm.start(1)
    end = m.start(2) + tm.end(1)
    if end > m.end(2):  # regex also matched the newline appended to the frontmatter
        end = m.end(2)
    keep_nl = t[start:end].endswith("\n")
    out = t[:start] + (block if keep_nl else block.rstrip("\r\n")) + t[end:]
    if not dry:
        with open(f, "w", encoding="utf8", newline="") as fh:
            fh.write(out)
print(("DRY " if dry else "") + f"notes changed={changed}", dict(used))
