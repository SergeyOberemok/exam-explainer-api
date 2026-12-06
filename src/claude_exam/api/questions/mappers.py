"""From an item of an uploaded practice-exam file to the one stored structure.

The exams the bank takes are not shaped alike (`kinds.py`). Every item goes through
`map_item` before `normalization.normalize_result`; it sets the item's `kind` and brings
its fields to what the stored document and every step expect:

- `architect`: already in that structure; only `kind` is added. The section keeps its
  `Domain N: ` prefix (stored sections are in the objectives prompts, and
  `objective_catalog.normalize_section` strips it).
- `developer`: `prompt.feedbacks` are empty and each answer's reasoning sits in the
  explanation instead, under the answer's text in `<strong>`:
  `Correct option(s): <strong>A</strong> why … Incorrect options: <strong>C</strong> why
  … References: <a>…</a>`. `split_explanation` gives each answer its block as its
  feedback (correct ones too, as the architect files do) and keeps the correct answers'
  blocks plus the references as the explanation. Pictures and `via - <link>` citations
  are dropped; the unused `prompt.links` / `prompt.relatedLectureIds` too.

The question and its answers are never changed, so `text_hash` is the same before and
after mapping; a developer section spelled differently from the catalog
(`DEVELOPER_SECTION_ALIASES`, e.g. "Tools and MCP") takes the catalog's spelling. An explanation that does not split (an answer without its
block, a block that is not an answer) is kept as it is, with empty feedbacks: never a
guess. `map_item` reports it, and the import counts it (`ImportResult.unmapped`).

Pure: no database, no model.
"""

import html
import re

from pydantic import ValidationError

from claude_exam.api.kinds import ARCHITECT, DEVELOPER, KINDS
from claude_exam.api.questions.errors import InvalidImport
from claude_exam.api.questions.normalization import normalize_result, strip_html
from claude_exam.api.scenario_catalog import split_scenario
from claude_exam.api.schemas.questions import EXAM_QUESTION

_DOMAIN_PREFIX = re.compile(r"^\s*Domain \d+:")
_STRONG = re.compile(r"<strong>(.*?)</strong>", re.DOTALL | re.IGNORECASE)
_IMG = re.compile(r"<img[^>]*>", re.IGNORECASE)
_VIA = re.compile(r"via\s*-\s*<a[^>]*>.*?</a>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_MARKERS = re.compile(r"\b(?:Correct|Incorrect) options?:", re.IGNORECASE)
_REFERENCES = re.compile(r"\bReferences:", re.IGNORECASE)
_HREF = re.compile(r'<a\s[^>]*href="([^"]+)"', re.IGNORECASE)
# Keys of `prompt` some files carry and the stored structure has no use for.
_DROPPED_PROMPT_KEYS = ("links", "relatedLectureIds")
# Developer section names spelled differently across files, to the catalog's spelling
# (`objective_catalog.DEV_*`), so one section is not split in two.
DEVELOPER_SECTION_ALIASES = {"Tools and MCP": "Tools and MCPs"}


def _plain(fragment: str) -> str:
    """Text of an HTML fragment, whitespace squashed (what the match compares)."""
    text = html.unescape(_TAG.sub(" ", fragment))
    return re.sub(r"\s+", " ", text).strip()


def _block(fragment: str) -> str:
    """One answer's reasoning as plain paragraphs: no pictures, citations or markers."""
    fragment = _VIA.sub(" ", _IMG.sub(" ", fragment))
    fragment = re.sub(r"<br\s*/?>\s*<br\s*/?>|</p>\s*<p>", "\n\n", fragment, flags=re.IGNORECASE)
    paragraphs = [_plain(p) for p in fragment.split("\n\n")]
    text = "\n\n".join(p for p in paragraphs if p)
    return _MARKERS.sub(" ", text).strip()


def detect_kind(item: dict) -> str:
    """The kind of an item, from its shape alone (an explicit, known `kind` wins): a
    `SCENARIO:` paragraph or a `Domain N:` section is an architect question, anything
    else a developer one."""
    given = item.get("kind")
    if given in KINDS:
        return given
    question = (item.get("prompt") or {}).get("question")
    paragraph = split_scenario(strip_html(question if isinstance(question, str) else ""))[0]
    if paragraph or _DOMAIN_PREFIX.match(item.get("section") or ""):
        return ARCHITECT
    return DEVELOPER


def split_explanation(
    explanation: str, answers: list[str], correct: list[int]
) -> tuple[str, list[str]] | None:
    """(explanation, one feedback per answer) from an explanation that gives each
    answer's reasoning under the answer's text in `<strong>`; None when it does not
    split that way: every answer must have exactly one block and every block must be an
    answer's."""
    if not explanation or not answers:
        return None
    refs = _REFERENCES.search(explanation)
    body = explanation[: refs.start()] if refs else explanation
    urls = list(dict.fromkeys(_HREF.findall(explanation[refs.end():]))) if refs else []

    heads = list(_STRONG.finditer(body))
    wanted = [_plain(a) for a in answers]
    blocks: dict[int, str] = {}
    for n, head in enumerate(heads):
        title = _plain(head.group(1))
        if title not in wanted or wanted.index(title) in blocks:
            return None
        end = heads[n + 1].start() if n + 1 < len(heads) else len(body)
        text = _block(body[head.end() : end])
        if not text:
            return None
        blocks[wanted.index(title)] = text
    if sorted(blocks) != list(range(len(answers))):
        return None

    parts = [blocks[i] for i in correct if i in blocks]
    if urls:
        parts.append("References: " + " ".join(urls))
    return "\n\n".join(parts), [blocks[i] for i in range(len(answers))]


def _correct(item: dict, count: int) -> list[int]:
    letters = item.get("correct_response") or []
    indices = {ord(c.strip().lower()) - ord("a") for c in letters if isinstance(c, str) and len(c.strip()) == 1}
    return sorted(i for i in indices if 0 <= i < count)


def map_item(item: dict) -> tuple[dict, bool]:
    """The item with its `kind`, in the stored structure, and whether it maps cleanly
    (False: a developer item whose explanation did not split; stored as it came)."""
    kind = detect_kind(item)
    mapped = {**item, "kind": kind}
    if kind != DEVELOPER:
        return mapped, True

    section = item.get("section")
    if isinstance(section, str) and section.strip() in DEVELOPER_SECTION_ALIASES:
        mapped["section"] = DEVELOPER_SECTION_ALIASES[section.strip()]
    prompt = {k: v for k, v in (item.get("prompt") or {}).items() if k not in _DROPPED_PROMPT_KEYS}
    mapped["prompt"] = prompt
    answers = [a if isinstance(a, str) else "" for a in prompt.get("answers") or []]
    feedbacks = prompt.get("feedbacks") or []
    if any(isinstance(f, str) and f.strip() for f in feedbacks):
        # Already one feedback per answer: nothing to take from the explanation.
        return mapped, True
    split = split_explanation(prompt.get("explanation") or "", answers, _correct(item, len(answers)))
    if split is None:
        prompt["feedbacks"] = ["" for _ in answers]
        return mapped, False
    prompt["explanation"], prompt["feedbacks"] = split
    return mapped, True


def to_documents(items: list[dict], source: str) -> tuple[list[dict], int]:
    """The stored documents of a file's items (mapped, normalized, each validated as an
    `ExamQuestion`) and how many did not map cleanly. `InvalidImport` (400) names the
    first item that is no valid question, and nothing is stored."""
    documents, unmapped = [], 0
    for n, item in enumerate(items):
        mapped, clean = map_item(item)
        unmapped += not clean
        doc = normalize_result(mapped, source)
        try:
            EXAM_QUESTION.validate_python(doc)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            raise InvalidImport(f"item {n}: {where}: {first['msg']}") from exc
        documents.append(doc)
    return documents, unmapped
