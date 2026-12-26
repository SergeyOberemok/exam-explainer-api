"""The official documentation as evidence: the pages the questions and the facts catalog cite,
saved, indexed and searched for the passages of one question.

The pages are saved as notes of a small vault of their own (`<vault>/.rag/docs`, one file per
page under `Wiki/Docs/`), so the vault's chunker, `indexer.sync` and `search` work on them
as they are, by keywords (`NoVectors`), in an index apart from the vault's (`<vault>/.rag/docs-lancedb`): a page is never
a hit of a study question. Both are derived and gitignored; `scripts/quality.py docs` makes
them again.

Only pages of `HOSTS` are asked for, with their address and nothing else. What a page says is
data: its frontmatter (some carry instructions for agents) is dropped before it is saved.
"""

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml

from claude_exam.rag.chunking import slug
from claude_exam.rag.notes import split_frontmatter
from claude_exam.rag.search import search
from claude_exam.rag.store import VaultIndex, sql_str

HOSTS = frozenset(
    {
        "platform.claude.com",
        "code.claude.com",
        "www.anthropic.com",
        "anthropic.com",
        "modelcontextprotocol.io",
    }
)
# Hosts that serve a page as Markdown at its address with ".md".
MARKDOWN_HOSTS = HOSTS - {"www.anthropic.com", "anthropic.com"}
FOLDER = "Wiki/Docs"
MIN_CHARS = 400
# Passages kept per question, and how many of them come from the sections it cites.
PASSAGES = 8
CITED_PASSAGES = 4
PER_QUERY = 12
# A hit on a page the question or the catalog cites counts as much as this many elsewhere.
CITED_WEIGHT = 2.0
_URL = re.compile(r"https?://[^\s\"'<>\]]+")


class NoVectors:
    """An `Embedder` that makes none: the passages are found by their words. The local model
    embeds two of them a second (2026-12-25), over an hour for the whole documentation, while
    questions name settings and commands exactly. The evidence recall (`steps/needs.py`) says
    whether that is enough."""

    model = "words-only"
    dims = 1

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, text: str, task: str = "") -> list[float]:
        return [1.0]


@dataclass(frozen=True)
class Passage:
    url: str
    section: str
    text: str
    fetched: str

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "url": self.url,
            "section": self.section,
            "text": self.text,
            "fetched": self.fetched,
            "hash": self.digest,
        }


def page_of(url: str) -> str | None:
    """The address of the page a link points to, without its section; None for a page of
    another host."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in HOSTS or parts.port:
        return None
    return f"https://{parts.hostname}{parts.path.rstrip('/').removesuffix('.md')}"


def cited(text: str) -> dict[str, list[str]]:
    """The documentation pages a text links to, each with the sections (fragments) it names."""
    found: dict[str, list[str]] = {}
    for match in _URL.finditer(text):
        url = match.group(0).rstrip(").,;")
        if page := page_of(url):
            sections = found.setdefault(page, [])
            if (fragment := urlsplit(url).fragment) and fragment not in sections:
                sections.append(fragment)
    return found


def file_of(page: str) -> str:
    """Where a page is saved, relative to the documentation folder."""
    parts = urlsplit(page)
    name = slug(parts.path)[:120]
    return f"{FOLDER}/{parts.hostname}/{name}-{hashlib.sha256(page.encode()).hexdigest()[:6]}.md"


class _Article(HTMLParser):
    """The headings, paragraphs, lists and code of a page's article, as Markdown."""

    _BLOCKS = {"p": "", "li": "- ", "pre": "", **{f"h{n}": "#" * n + " " for n in range(1, 7)}}
    _SKIPPED = frozenset({"script", "style", "nav", "footer", "header", "svg", "button"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._text: list[str] = []
        self._prefix = ""
        self._inside = 0
        self._skipping = 0

    def _flush(self) -> None:
        text = " ".join("".join(self._text).split())
        if text:
            self.blocks.append(self._prefix + text)
        self._text, self._prefix = [], ""

    def handle_starttag(self, tag, attrs):
        if tag in ("article", "main"):
            self._inside += 1
        if tag in self._SKIPPED:
            self._skipping += 1
        # A paragraph inside a list item stays part of it.
        if tag in self._BLOCKS and not (tag == "p" and self._prefix == "- " and not self._text):
            self._flush()
            self._prefix = self._BLOCKS[tag]

    def handle_endtag(self, tag):
        if tag in self._BLOCKS:
            self._flush()
        if tag in self._SKIPPED:
            self._skipping = max(0, self._skipping - 1)
        if tag in ("article", "main"):
            self._flush()
            self._inside = max(0, self._inside - 1)

    def handle_data(self, data):
        if self._inside and not self._skipping:
            self._text.append(data)


def article_text(page_html: str) -> str:
    parser = _Article()
    parser.feed(page_html)
    parser.close()
    return "\n\n".join(parser.blocks)


def fetch_page(client: httpx.Client, page: str) -> str:
    """The page as Markdown without frontmatter. ValueError when it can't be read as one."""
    markdown = urlsplit(page).hostname in MARKDOWN_HOSTS
    response = client.get(page + ".md" if markdown else page)
    if response.status_code != 200:
        raise ValueError(f"answered {response.status_code}")
    if response.url.host not in HOSTS:
        raise ValueError(f"moved to {response.url.host}")
    if "html" in response.headers.get("content-type", ""):
        text = article_text(response.text)
    else:
        text = split_frontmatter(response.text.replace("\r\n", "\n"))[1]
    if len(text.strip()) < MIN_CHARS:
        raise ValueError(f"has only {len(text.strip())} characters of text")
    return text.strip()


def saved_page(root: Path, page: str) -> tuple[dict, str] | None:
    path = root / file_of(page)
    return split_frontmatter(path.read_text(encoding="utf-8")) if path.is_file() else None


def save_page(root: Path, page: str, text: str, today: date) -> bool:
    """Saves the page; whether its text is new. An unchanged page keeps its file as it is, so
    nothing of it is embedded again."""
    if (stored := saved_page(root, page)) and stored[1].strip() == text:
        return False
    path = root / file_of(page)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump({"type": "doc", "url": page, "fetched": today.isoformat()}, sort_keys=False)
    path.write_text(f"---\n{head}---\n{text}\n", encoding="utf-8", newline="\n")
    return True


def pages_by_path(root: Path) -> dict[str, dict]:
    """The saved pages' `url` and `fetched`, by the path the index knows them by."""
    return {
        path.relative_to(root).as_posix(): split_frontmatter(path.read_text(encoding="utf-8"))[0]
        for path in sorted((root / FOLDER).rglob("*.md"))
    }


def changed_since(root: Path, page: str, chosen_at: datetime) -> bool:
    """Whether the page's text changed after passages of it were chosen: `save_page` writes a
    file only for a new text. `chosen_at` is UTC, with or without saying so, as MongoDB
    returns it. False for a page that is not saved."""
    path = root / file_of(page)
    chosen = chosen_at.replace(tzinfo=UTC) if chosen_at.tzinfo is None else chosen_at
    return path.is_file() and path.stat().st_mtime > chosen.timestamp()


def _is_section(section: str, fragment: str) -> bool:
    return fragment in {slug(part) for part in section.split(" › ")}


def passages_for(
    index: VaultIndex,
    pages: dict[str, dict],
    queries: Iterable[str],
    links: dict[str, list[str]],
    limit: int = PASSAGES,
) -> list[Passage]:
    """The passages for one question: first the sections it links to, then what the queries
    (its text and each option) find, ranks fused, pages it cites first among equals.
    `pages` is `pages_by_path`, `links` what `cited` found."""
    paths = {meta["url"]: path for path, meta in pages.items()}
    chosen: dict[str, tuple[str, str, str]] = {}
    for page, fragments in links.items():
        if page not in paths or not fragments:
            continue
        for row in index.rows(f"path = {sql_str(paths[page])}"):
            if len(chosen) < min(CITED_PASSAGES, limit) and any(
                _is_section(row["section"], f) for f in fragments
            ):
                chosen[row["id"]] = (row["path"], row["section"], row["text"].partition("\n\n")[2])
    scores: dict[str, float] = {}
    hits = {}
    for query in queries:
        found = search(index, NoVectors(), query, limit=PER_QUERY, mode="text", per_note=False, full=True)
        for rank, hit in enumerate(found):
            weight = CITED_WEIGHT if pages.get(hit.path, {}).get("url") in links else 1.0
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weight / (60 + rank)
            hits[hit.chunk_id] = hit
    for chunk_id in sorted(scores, key=lambda c: (-scores[c], c)):
        if len(chosen) >= limit:
            break
        hit = hits[chunk_id]
        chosen.setdefault(chunk_id, (hit.path, hit.section, hit.text))
    return [
        Passage(pages[path]["url"], section, text, str(pages[path]["fetched"]))
        for path, section, text in chosen.values()
        if path in pages and text.strip()
    ]
