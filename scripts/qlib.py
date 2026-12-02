"""Shared helpers for the raw -> Obsidian question scripts.

Imported by import_raw.py, new_from_raw.py and normalize_tags.py.
Standard library only.
"""
import glob
import json
import os
import re

# Synonym tags merged into one canonical tag (used by normalize_tags.py and
# applied to default tags of new notes).
MAP = {
    "applications-and-integration": "applications-integration-orchestration",
    "agent-sdk": "claude-agent-sdk",
    "typescript-sdk": "sdk-typescript",
    "compaction": "context-compaction",
    "context-degradation": "context-window-degradation",
    "context-engineering-strategies": "context-engineering",
    "few-shot-prompting": "few-shot",
    "human-in-the-loop-approvals": "human-in-the-loop",
    "stop-reasons": "stop-reason",
    "structured-outputs": "structured-output",
    "sub-agents": "subagents",
    "tool-result": "tool-results",
    "retry-logic": "retries",
    "batch-api": "message-batches",
    "prompt-caching-mechanics": "prompt-caching",
    "customer-support-agent": "customer-support",
    "privacy": "data-privacy",
    "rollout": "staged-rollout",
}

TEMPLATE_REL = os.path.join("Templates", "Question_Template.md")

# The vault is the sibling folder that export_raw.py writes raw/ into.
DEFAULT_VAULT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "claude-exam-questions")
)


def resolve_vault(arg=None):
    """Return the vault directory (argument, else DEFAULT_VAULT); exit if it is not a vault."""
    vault = arg or DEFAULT_VAULT
    if not os.path.isdir(os.path.join(vault, "Questions")):
        raise SystemExit(f"not a vault (no Questions/ folder): {vault}")
    return vault


def norm(s):
    return re.sub(r"\W+", "", s.replace("==", "")).lower()


def yq(s):
    """Escape a string for use inside a YAML double-quoted scalar."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def _t(s):
    return (s or "").replace("\r\n", "\n").strip()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ---------- reading existing notes ----------

def parse_old(text):
    """Return (tags, rating, roadmap_links) from an existing note."""
    tags, rating, refs = [], None, []
    m = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S)
    if m:
        fm = m.group(1)
        tm = re.search(r"^tags:\s*\n((?:\s+- .+\n?)+)", fm + "\n", re.M)
        if tm:
            tags = re.findall(r"^\s+- (.+?)\s*$", tm.group(1), re.M)
        rm = re.search(r"^rating:\s*(\d+)", fm, re.M)
        if rm:
            rating = int(rm.group(1))
    ref_part = text.split("##### References", 1)[-1] if "##### References" in text else ""
    for r in re.findall(r"\[\[([^\]]+)\]\]", ref_part):
        if r not in refs:
            refs.append(r)
    return tags, rating, refs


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


# ---------- titles and filenames ----------

def make_title(stem, limit=70):
    """First clause of the stem, cut at a word boundary."""
    s = re.sub(r"\s+", " ", _t(stem))
    s = re.split(r"(?<=[.?;!])\s|\s—\s", s, maxsplit=1)[0]
    s = s.rstrip(".?;!").replace("/", " ").replace("\\", " ")
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0]
    words = s.strip(" ,:-–—").split(" ")
    while len(words) > 1 and words[-1].lower().strip(",:;") in STOPWORDS:
        words.pop()  # do not end a title on a dangling article/preposition
    return " ".join(words).strip(" ,:-–—") or "Untitled question"


def folder_ok(folder):
    """True if `folder` is a single plain directory name (no separators, drive, '..')."""
    f = str(folder)
    return bool(f) and f == safe_filename(f) and f not in (".", "..")


STOPWORDS = {"a", "an", "the", "of", "to", "so", "and", "in", "for", "that", "with", "is", "are",
             "on", "by", "or", "it", "its", "this", "as", "at", "from", "which", "when", "than", "has", "have"}


def safe_filename(name):
    """Remove characters illegal on Windows or awkward in wikilinks."""
    name = re.sub(r'[\\/:*?"<>|\[\]#^]', "", name)
    name = re.sub(r"[\x00-\x1f]", "", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(". ")
    return name


def default_tags(d):
    scen = d.get("scenario") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    tags = [slug(d["folder"]), scen.get("key", ""), f"domain-{dm.group(1)}" if dm else ""]
    out = []
    for t in tags:
        t = MAP.get(t, t)
        if t and t not in out:
            out.append(t)
    return out


# ---------- validation ----------

REQUIRED = ("id", "section", "folder", "source", "assessment_type", "stem", "explanation", "answers")


def validate(d):
    """Return an error string, or None if the record can be rendered."""
    if not isinstance(d, dict):
        return "not a JSON object"
    for k in REQUIRED:
        if not d.get(k):
            return f"missing '{k}'"
    if not re.fullmatch(r"\w+", str(d["id"])) or re.fullmatch(r"[0-9]+(e[0-9]+)?", str(d["id"]), re.I):
        return "id has unexpected characters or would be read as a number by YAML"
    if not folder_ok(d["folder"]):
        return "folder is not a single plain directory name"
    for k in ("section", "assessment_type"):
        if not isinstance(d[k], str):
            return f"'{k}' must be a string"
    scen = d.get("scenario") or {}
    story = d.get("story") or {}
    for k in ("key", "title"):
        if not isinstance(scen.get(k, ""), str):
            return f"scenario.{k} must be a string"
    if not isinstance(story.get("stage", ""), str):
        return "story.stage must be a string"
    ans = d["answers"]
    if not isinstance(ans, list) or not all(isinstance(a, dict) and a.get("letter") and a.get("text") for a in ans):
        return "answers need 'letter' and 'text'"
    right = [a["letter"] for a in ans if a.get("correct")]
    if not right:
        return "no correct answer"
    cr = d.get("correct_response")
    if cr is not None and sorted(cr) != sorted(right):
        return f"correct_response {cr} disagrees with answers {right}"
    return None


# ---------- template rendering ----------

_OPEN = re.compile(r"^<!-- (\w+) -->$")
_PH = re.compile(r'("?)\{\{(\w+)\}\}("?)')
_WHOLE = re.compile(r"\{\{(\w+)\}\}")


def build_context(d, title, tags, rating, refs):
    story = d.get("story") or {}
    scen = d.get("scenario") or {}
    dm = re.match(r"Domain (\d+)", d["section"])
    answers = d["answers"]
    correct = [a for a in answers if a.get("correct")]
    ctx = {
        "id": d["id"],
        "title": title,
        "tags": "\n".join(f"  - {t}" for t in tags),
        "rating": None if rating is None else f"rating: {rating}",
        "domain": d["section"],
        "domain_num": dm.group(1) if dm else "0",
        "category": d["folder"],
        "scenario": scen.get("key", ""),
        "scenario_title": scen.get("title", ""),
        "stage": story.get("stage", ""),
        "type": d["assessment_type"],
        "correct": "[" + ", ".join(a["letter"] for a in correct) + "]",
        "source": os.path.splitext(d["source"])[0],
        "scenario_paragraph": _t(scen.get("paragraph")),
        "stem": _t(d["stem"]),
        "answer": "\n".join(f"**{a['letter']}.** {_t(a['text'])}" for a in correct),
        "explanation": _t(d["explanation"]),
        "story_beat": _t(story.get("beat")),
        "roadmap_line": ("Roadmap: " + ", ".join(f"[[{r}]]" for r in refs)) if refs else "",
        "references": ", ".join(f"[[{r}]]" for r in refs),
    }
    blocks = {
        "scenario": [{}] if ctx["scenario_paragraph"] else [],
        "story": [{}] if ctx["story_beat"] else [],
        "options": [
            {"letter": a["letter"], "text": _t(a["text"]), "mark": "✅" if a.get("correct") else "❌"}
            for a in answers
        ],
        "feedback": [
            {
                "letter": a["letter"],
                "callout_kind": "success" if a.get("correct") else "failure",
                "callout_label": f"{a['letter']} — " + ("why correct" if a.get("correct") else "why not"),
                "feedback": _t(a.get("feedback")),
            }
            for a in answers
        ],
    }
    return ctx, blocks


def _line(ln, ctx):
    """Render one template line into a list of output lines."""
    m = _WHOLE.fullmatch(ln.strip())
    if m and m.group(1) in ctx:
        v = ctx[m.group(1)]
        return v.split("\n") if v else []
    empty = []

    def sub(mm):
        name = mm.group(2)
        if name not in ctx or ctx[name] is None:
            return mm.group(0)
        v = ctx[name]
        if not v:
            empty.append(name)
        if mm.group(1) and mm.group(3):  # "{{x}}" -> YAML-escaped quoted scalar
            return '"' + yq(v) + '"'
        if ln.startswith(">"):
            v = v.replace("\n", "\n> ")
        return mm.group(1) + v + mm.group(3)

    res = _PH.sub(sub, ln)
    parts = res.split("\n")
    if ln.startswith(">") or empty:
        parts = [p.rstrip() for p in parts]
    return parts


def _render(lines, ctx, blocks):
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        m = _OPEN.match(ln.strip())
        if m:
            name = m.group(1)
            if name not in blocks:
                raise ValueError(f"template block '{name}' is not known")
            close = f"<!-- /{name} -->"
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == close), None)
            if end is None:
                raise ValueError(f"template block '{name}' is not closed")
            for sub_ctx in blocks[name]:
                out += _render(lines[i + 1:end], {**ctx, **sub_ctx}, blocks)
            i = end + 1
            continue
        out += _line(ln, ctx)
        i += 1
    return out


def load_template(vault):
    with open(os.path.join(vault, TEMPLATE_REL), encoding="utf8") as fh:
        return fh.read().replace("\r\n", "\n")


def render_template(tpl, d, title, tags, rating, refs):
    ctx, blocks = build_context(d, title, tags, rating, refs)
    return "\n".join(_render(tpl.split("\n"), ctx, blocks)).rstrip("\n") + "\n"
