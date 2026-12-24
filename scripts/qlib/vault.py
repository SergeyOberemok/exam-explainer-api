"""Where the vault is and which files it holds; the arguments of the scripts."""

import glob
import json
import os
import re

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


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


def resolve_vault(arg=None):
    """Return the vault directory (argument, else default_vault()); exit if it is not a vault."""
    vault = arg or default_vault()
    if not os.path.isdir(os.path.join(vault, "Questions")):
        raise SystemExit(f"not a vault (no Questions/ folder): {vault}")
    return vault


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


CATALOG_FILE = "_catalog.json"  # raw/ files starting with "_" are not questions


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


def read_json(vault, rel):
    """(data, errors) of a JSON file in the vault; (None, []) when it is missing."""
    path = os.path.join(vault, rel)
    if not os.path.exists(path):
        return None, []
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return json.load(fh), []
    except (OSError, ValueError) as e:
        return None, [f"{rel}: {e}"]
