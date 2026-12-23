"""A `Note` as chunks to embed. Pure.

A question note gives one chunk per thing a study question is about:

- `case`: the title, the scenario, the beat, the question and its options;
- `answer`: the correct answer and the explanation;
- `option` (one per answer): its text, why it is wrong (or right), the strategy played
  out, and the misconception behind it;
- `misconception` (one per wrong answer that has one): the belief alone, with no
  breadcrumb. This is what `groups` clusters to find misconceptions that recur across
  questions: in an `option` chunk the question's own title, scenario and play-out
  outweigh the belief, so its clusters are near-duplicate questions, not shared beliefs;
- `playthrough`: the briefing and the ask (flow diagrams dropped: the briefing says it);
- `explainer`: the "In simple words" callout, which gives the answer away. It stands in the
  Question section of the note, so it is taken out of `case`;
- `resolution`: the rule, the requirements and the win / fail lines;
- `notes`: the learner's own notes, when there are any.

A question's raw export (`kind` "entity") gives one chunk per cast member of its game
card (`entity`: `Entity: <name> (<type>)`, its aliases and the decomposition's
description) and per action (`action`: `Action: <name>`), id `<question id>#<kind>#<ref>`.
No question title in them: they cluster by what the member is, across questions, which
is what the entity catalog (`scripts/link_entities.py`, `distances --by entity`) needs.

A wiki page gives one chunk per `##` section (its `###` sections, then paragraphs, when it
is too long); the text before the first `##` is the `overview`, a `## Synthesis` section
is `synthesis`. Every chunk starts with a breadcrumb (`Question: <title> › <section>`), so
it can be understood alone; a note's title is part of its chunks' text.

Bump `CHUNKER_VERSION` when what this module produces changes: the indexer then
re-chunks every file (vectors are still reused for text that stayed the same).
"""

import re
from dataclasses import dataclass, field

from claude_exam.rag.notes import _WIKILINK, Note

CHUNKER_VERSION = 7

MAX_CHARS = 2400

# Callout titles that only say how the callout opens.
_PLAIN_TITLES = {"show the answer"}

_KIND_LABEL = {
    "question": "Question",
    "chapter": "Chapter",
    "objective": "Objective",
    "story": "Story",
    "synthesis": "Synthesis",
    "overview": "Overview",
    "index": "Index",
}

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MERMAID = re.compile(r"^```mermaid\n.*?^```\s*$", re.DOTALL | re.MULTILINE)
_CALLOUT_HEAD = re.compile(r"^\[!(\w+)\][-+]?\s*(.*)$")
_OPTION_LINE = re.compile(r"^-\s+\*\*([a-z])\.\*\*\s+(.*)$", re.MULTILINE)
_STRATEGY_HEAD = re.compile(
    r"^([a-z])\.\s+(.*?)(?:\s+\((?:success|partial|failure)\))?$"
)
# The callout `scripts/qlib.py` `_explainer_block` fills, up to its last quoted line.
_EXPLAINER = re.compile(r"^> \[!\w+\][-+]? In simple words.*\n?(?:^>.*\n?)*", re.MULTILINE)
_WHY_HEAD = re.compile(r"^([a-z])\s+[—-]\s+why")
_MISCONCEPTION_ITEM = re.compile(r"^-\s+\*\*([a-z])\*\*:\s+(.*)$", re.MULTILINE)
_STRATEGY_BELIEF = re.compile(r"\*\*Misconception:\*\*\s*(.+)")
_CONFUSED_WITH = re.compile(r"\s*·\s*confused with .*$")
_BLANKS = re.compile(r"\n{3,}")
# A keyword highlight (`==text==`, `scripts/apply_highlights.py`): only its text is kept,
# so highlighting a note changes no chunk's text and embeds nothing. Never Mermaid's `==>`.
_HIGHLIGHT = re.compile(r"==(?=[^\s=>])(.+?)(?<=[^\s=])==(?!>)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SLUG = re.compile(r"[^a-z0-9]+")


@dataclass
class Chunk:
    id: str
    section: str  # the heading path, for people
    section_kind: str  # case, answer, option, misconception, explainer, playthrough, resolution, notes, overview, section, synthesis
    text: str  # what is embedded and searched, breadcrumb included
    option: str = ""  # an answer letter, for `option` chunks
    is_correct: bool = False
    links: list[str] = field(default_factory=list)


@dataclass
class _Section:
    level: int
    heading: str
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


def slug(text: str) -> str:
    return _SLUG.sub("-", text.lower()).strip("-") or "section"


def links_of(markdown: str) -> list[str]:
    seen: dict[str, None] = {}
    for match in _WIKILINK.finditer(markdown):
        seen.setdefault(match.group(1).strip(), None)
    return list(seen)


def clean(markdown: str) -> str:
    """Markdown as plain enough text to embed: no comments (the generated markers), no
    Mermaid diagrams, callouts as their title and body, wikilinks as their text and
    escaped tags (`\\<example>`) as written, keyword highlights as their text."""
    text = _COMMENT.sub("", markdown)
    text = _MERMAID.sub("", text)
    out = []
    for line in text.split("\n"):
        if line.startswith(">"):
            line = line[1:].lstrip(" ")
            head = _CALLOUT_HEAD.match(line)
            if head:
                line = (
                    ""
                    if head.group(2).strip().lower() in _PLAIN_TITLES
                    else head.group(2)
                )
        out.append(line)
    text = "\n".join(out)
    text = _WIKILINK.sub(lambda m: (m.group(2) or m.group(1)).strip(), text)
    text = text.replace("\\<", "<")
    text = _HIGHLIGHT.sub(r"\1", text)
    return _BLANKS.sub("\n\n", text).strip()


def sections(body: str) -> list[_Section]:
    """The body cut at every heading (code blocks respected). The first section, level 0,
    is what comes before the first heading."""
    found = [_Section(0, "", [])]
    fenced = False
    for line in body.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match:
            found.append(_Section(len(match.group(1)), match.group(2).strip(), []))
        else:
            found[-1].lines.append(line)
    return found


def callouts(markdown: str) -> list[tuple[str, str, str]]:
    """`(type, title, body)` of each callout block (consecutive `>` lines)."""
    blocks: list[list[str]] = []
    previous_quoted = False
    for line in markdown.split("\n"):
        quoted = line.startswith(">")
        if quoted:
            if not previous_quoted:
                blocks.append([])
            blocks[-1].append(line[1:].lstrip(" "))
        previous_quoted = quoted
    found = []
    for block in blocks:
        head = _CALLOUT_HEAD.match(block[0]) if block else None
        if head:
            found.append(
                (
                    head.group(1).lower(),
                    head.group(2).strip(),
                    "\n".join(block[1:]).strip(),
                )
            )
    return found


def split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """`text` in pieces of at most about `limit` characters, cut between paragraphs
    (between lines for a paragraph that is too long). A piece starts with the last
    paragraph of the one before when that is short, so a cut keeps some context."""
    if len(text) <= limit:
        return [text]
    blocks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        if len(paragraph) <= limit:
            blocks.append(paragraph)
            continue
        current: list[str] = []
        lines = []
        for line in paragraph.split("\n"):
            lines.extend(_SENTENCE_END.split(line) if len(line) > limit else [line])
        for line in lines:
            if current and len("\n".join(current + [line])) > limit:
                blocks.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            blocks.append("\n".join(current))
    pieces: list[str] = []
    current = []
    for block in blocks:
        if current and len("\n\n".join(current + [block])) > limit:
            pieces.append("\n\n".join(current))
            overlap = current[-1]
            current = [overlap] if len(overlap) <= limit // 4 else []
        current.append(block)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


class _Builder:
    def __init__(self, note: Note) -> None:
        self.note = note
        self.label = _KIND_LABEL.get(note.kind, "Page")
        self.chunks: list[Chunk] = []
        self._ids: set[str] = set()

    def add(
        self,
        section: str,
        kind: str,
        raw: str,
        *,
        option: str = "",
        is_correct: bool = False,
        crumb: bool = True,
    ) -> None:
        body = clean(raw)
        if not body:
            return
        links = links_of(section + "\n" + raw)
        section = _WIKILINK.sub(lambda m: (m.group(2) or m.group(1)).strip(), section)
        head = f"{self.label}: {self.note.title}" + (f" › {section}" if section else "")
        base = f"{self.note.note_id}#{slug(section or kind)}"
        if base in self._ids:
            n = 2
            while f"{base}-{n}" in self._ids:
                n += 1
            base = f"{base}-{n}"
        self._ids.add(base)
        for n, piece in enumerate(split_text(body, MAX_CHARS - len(head) - 2)):
            self.chunks.append(
                Chunk(
                    id=f"{base}#{n}",
                    section=section or kind,
                    section_kind=kind,
                    text=f"{head}\n\n{piece}" if crumb else piece,
                    option=option,
                    is_correct=is_correct,
                    links=links,
                )
            )


def chunk_note(note: Note) -> list[Chunk]:
    if note.kind == "question":
        return _question_chunks(note)
    if note.kind == "entity":
        return _entity_chunks(note)
    return _page_chunks(note)


def _entity_chunks(note: Note) -> list[Chunk]:
    chunks, seen = [], set()
    for m in note.members:
        kind = m["section_kind"]
        cid = f"{note.question_id}#{kind}#{m['ref']}"
        if cid in seen:
            continue
        seen.add(cid)
        if kind == "entity":
            head = f"Entity: {m['name']}" + (f" ({m['type']})" if m.get("type") else "")
            aliases = [a for a in m.get("aliases") or [] if isinstance(a, str) and a.strip()]
            text = _join(head, "Also called: " + ", ".join(aliases) if aliases else "", m.get("description") or "")
        else:
            text = f"Action: {m['name']}"
        chunks.append(Chunk(id=cid, section=m["name"], section_kind=kind, text=text, option=m["ref"]))
    return chunks


def _join(*parts: str) -> str:
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def _question_chunks(note: Note) -> list[Chunk]:
    build = _Builder(note)
    by_heading: dict[str, str] = {}
    preamble = ""
    for section in sections(note.body):
        if section.level == 0:
            continue
        if section.level == 1:
            preamble = section.text
        else:
            by_heading.setdefault(section.heading.lower(), section.text)

    question = by_heading.get("question", "")
    explainer = "".join(_EXPLAINER.findall(question))
    question = _EXPLAINER.sub("", question)
    build.add("Case", "case", _join(preamble, question))
    build.add(
        "Answer",
        "answer",
        _join(
            by_heading.get("answer", ""),
            "Explanation:\n" + by_heading.get("explanation", ""),
        ),
    )

    options = {m.group(1): m.group(2).strip() for m in _OPTION_LINE.finditer(question)}
    why = {}
    for _type, title, body in callouts(by_heading.get("why not the others", "")):
        head = _WHY_HEAD.match(title)
        if head:
            why[head.group(1)] = body
    beliefs = {
        m.group(1): m.group(2).strip()
        for m in _MISCONCEPTION_ITEM.finditer(by_heading.get("why not the others", ""))
    }
    strategies = {}
    for _type, title, body in callouts(by_heading.get("strategies", "")):
        head = _STRATEGY_HEAD.match(title)
        if head:
            # The answer's steps diagram opens the callout: drawn, not embedded.
            strategies[head.group(1)] = _MERMAID.sub("", body).strip()
    for letter in sorted(set(options) | set(why) | set(strategies)):
        correct = letter in note.correct
        strategy = strategies.get(letter, "")
        belief = beliefs.get(letter, "")
        if not belief and (found := _STRATEGY_BELIEF.search(strategy)):
            belief = found.group(1).strip()
        build.add(
            f"Option {letter}",
            "option",
            _join(
                f"Option {letter} ({'correct' if correct else 'wrong'}): {options.get(letter, '')}",
                ("Why correct:\n" if correct else "Why wrong:\n") + why.get(letter, "")
                if why.get(letter)
                else "",
                "Played out:\n" + strategy if strategy else "",
                f"**Misconception:** {belief}"
                if belief and "Misconception:" not in strategy
                else "",
            ),
            option=letter,
            is_correct=correct,
        )
        if belief and not correct:
            # The belief only: "· confused with [[Objective]]" would pull beliefs
            # together by the objective they are tagged with, not by what they claim.
            build.add(
                f"Misconception {letter}",
                "misconception",
                f"Misconception: {_CONFUSED_WITH.sub('', belief)}",
                option=letter,
                crumb=False,
            )

    build.add(
        "Play-through",
        "playthrough",
        _join(by_heading.get("play-through", ""), by_heading.get("briefing", "")),
    )
    build.add("In simple words", "explainer", explainer)
    build.add("Resolution", "resolution", by_heading.get("resolution", ""))
    build.add("Notes", "notes", by_heading.get("notes", ""))
    return build.chunks


def _page_chunks(note: Note) -> list[Chunk]:
    build = _Builder(note)
    whole_synthesis = note.kind == "synthesis"
    groups: list[tuple[_Section, list[_Section]]] = []
    overview: list[str] = []
    for section in sections(note.body):
        if section.level <= 1:
            overview.append(section.text)
        elif section.level == 2 or not groups:
            groups.append((section, []))
        else:
            groups[-1][1].append(section)

    intro = _join(*overview)
    summary = note.summary if note.summary and note.summary not in intro else ""
    build.add("", "synthesis" if whole_synthesis else "overview", _join(summary, intro))
    for head, subs in groups:
        synthesis = whole_synthesis or head.heading.lower().startswith("synthesis")
        kind = "synthesis" if synthesis else "section"
        whole = _join(
            head.text, *(f"{'#' * s.level} {s.heading}\n{s.text}" for s in subs)
        )
        if len(clean(whole)) <= MAX_CHARS or not subs:
            build.add(head.heading, kind, whole)
            continue
        build.add(head.heading, kind, head.text)
        for sub in subs:
            build.add(f"{head.heading} › {sub.heading}", kind, sub.text)
    return build.chunks
