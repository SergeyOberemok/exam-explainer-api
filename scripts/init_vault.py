"""Create the study vault, or add the skeleton files it lacks. Never overwrites a file.

Usage: python -I scripts/init_vault.py [vault_dir] [--dry-run]
(vault_dir defaults to VAULT_PATH, else ../claude-exam-questions)

Copies scripts/vault_skeleton/ (the question template, the vault's CLAUDE.md schema and .gitignore, the
Questions base and the graph view setup in .obsidian/graph.json: colour groups for the
problem, objective, chapter, synthesis and entity pages and the question categories, with
index, log, Misconceptions and the entity pages filtered out) into the vault, and creates Questions/, raw/ and
Wiki/Synthesis/.
A changed skeleton file does not reach a vault that has it: copy it by hand.
"""

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib.vault import default_vault, parse_flags

SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vault_skeleton")
FOLDERS = ("Questions", "raw", os.path.join("Wiki", "Synthesis"))


def main():
    args, flags = parse_flags(sys.argv[1:], {"--dry-run"})
    if len(args) > 1:
        sys.exit(__doc__)
    dry = "--dry-run" in flags
    vault = os.path.abspath(args[0] if args else default_vault())
    created = kept = 0
    for folder in FOLDERS:
        path = os.path.join(vault, folder)
        if not os.path.isdir(path):
            print(f"MKDIR  {folder}")
            if not dry:
                os.makedirs(path)
    for root, _, files in os.walk(SKELETON):
        for name in files:
            src = os.path.join(root, name)
            rel = os.path.relpath(src, SKELETON)
            dst = os.path.join(vault, rel)
            if os.path.exists(dst):
                kept += 1
                continue
            print(f"CREATE {rel}")
            created += 1
            if not dry:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
    print(f"{'DRY RUN: ' if dry else ''}{vault}: created={created} kept={kept}")


if __name__ == "__main__":
    main()
