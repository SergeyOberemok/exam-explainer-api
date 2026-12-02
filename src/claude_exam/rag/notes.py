"""A vault file as a `Note`: what it is, its title and the frontmatter fields the index
filters on. Pure apart from `scan_vault` / `read_note`, which only read files."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
_TITLE = re.compile(r"#[ \t]+(.*\S)")
_FENCE = re.compile(r"\s*(```|~~~)")
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")

# Folders under Wiki/ and the kind of page each holds.
_WIKI_KINDS = {
    "Chapters": "chapter",
    "Objectives": "objective",
    "Problems": "problem",
    "Story": "story",
    "Synthesis": "synthesis",
}


@dataclass
class Note:
    path: str  # relative to the vault, with forward slashes
    note_id: str  # a question's `id` (stable across renames), else `path`
    kind: str  # question, chapter, objective, problem, story, synthesis, overview, index, page
    title: str
    body: str  # the text after the frontmatter
    chapter: str = ""
    stage: str = ""
    objectives: list[str] = field(default_factory=list)
    difficulty: int = 0
    category: str = ""
    correct: list[str] = field(default_factory=list)
    summary: str = ""


def in_scope(relpath: str) -> bool:
    """The files the index covers: question notes, wiki pages and the index page. Not
    `raw/` (the notes already carry it), `log.md`, `Templates/` or dot folders."""
    parts = relpath.split("/")
    if not relpath.endswith(".md") or any(p.startswith(".") for p in parts):
        return False
    return parts[0] in ("Questions", "Wiki") or relpath == "index.md"


def scan_vault(vault: Path) -> dict[str, str]:
    """`{relpath: sha256 of the file's bytes}` for every file in scope."""
    found = {}
    for path in sorted(vault.rglob("*.md")):
        relpath = path.relative_to(vault).as_posix()
        if path.is_file() and in_scope(relpath):
            found[relpath] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def link_target(value: object) -> str:
    """`"[[Know the Legacy]]"` → `Know the Legacy`; plain text stays as it is."""
    text = str(value or "").strip()
    match = _WIKILINK.fullmatch(text)
    return match.group(1).strip() if match else text


def kind_of(relpath: str, meta: dict) -> str:
    parts = relpath.split("/")
    if parts[0] == "Questions":
        return "question"
    if relpath == "index.md":
        return "index"
    if len(parts) > 2 and parts[1] in _WIKI_KINDS:
        return _WIKI_KINDS[parts[1]]
    declared = str(meta.get("type") or "").strip()
    return declared or "page"


def split_frontmatter(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[match.end() :]


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [link_target(v) for v in items if str(v or "").strip()]


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def title_of(body: str) -> str:
    """The first level-1 heading outside a code fence, or "" (a `# comment` in a shell
    block is not a title)."""
    fence = ""
    for line in body.split("\n"):
        opener = _FENCE.match(line)
        if opener:
            if not fence:
                fence = opener.group(1)
            elif opener.group(1) == fence:
                fence = ""
            continue
        if not fence:
            match = _TITLE.fullmatch(line.rstrip())
            if match:
                return match.group(1).strip()
    return ""


def parse_note(relpath: str, text: str) -> Note:
    meta, body = split_frontmatter(text.replace("\r\n", "\n"))
    kind = kind_of(relpath, meta)
    title = title_of(body) or Path(relpath).stem
    note_id = str(meta.get("id") or "").strip() if kind == "question" else ""
    return Note(
        path=relpath,
        note_id=note_id or relpath,
        kind=kind,
        title=title,
        body=body,
        chapter=link_target(meta.get("chapter")),
        stage=str(meta.get("stage") or ""),
        objectives=_as_list(meta.get("objectives")),
        difficulty=_as_int(meta.get("difficulty")),
        category=str(meta.get("category") or meta.get("section") or ""),
        correct=[str(c).strip().lower() for c in _as_list(meta.get("correct"))],
        summary=str(meta.get("summary") or ""),
    )


def read_note(vault: Path, relpath: str) -> Note:
    return parse_note(relpath, (vault / relpath).read_text(encoding="utf-8"))
