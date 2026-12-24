"""Draft a theme's company and chapter texts (`api/themes`): the pure part of
`scripts/write_theme.py`. One ICA call retells the built-in theme for another company.
The campaigns' texts are written after it, by `campaign.messages`.

What the questions rely on must survive the retelling: the tools, files and figures a
chapter's intro names (`fixed_terms`). The gate checks it, with the lengths, the titles
and the names.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ValidationError

from claude_exam.api.catalogs.themes import Theme, names_of

LIMITS = {
    "company": (1, 1),
    "intro": (30, 60),
    "chapter title": (2, 6),
    "district": (1, 4),
    "chapter intro": (20, 60),
    "chapter outro": (8, 35),
}


class ChapterReply(BaseModel):
    key: str
    title: str
    district: str
    intro: str
    outro: str


class ThemeReply(BaseModel):
    company: str
    intro: str
    chapters: list[ChapterReply]


_SYSTEM = """\
You give a certification exam game about building on Claude a new setting. The player is \
the first Claude architect of one company. Each chapter is one team there with a system to \
build. The exam questions, their order and what they teach never change: you write only the \
company and the chapters' texts, for the company described as THE NEW COMPANY.

You get the present setting as a model. For every chapter keep what is being built, with \
which parts of Claude, and what the team worries about. Change who they are and what the \
system works on, so that it is natural for the new company and concrete, not the old text \
with words swapped.

RULES
- "company": an invented name of one word. Not a real company's.
- "intro": the company, what is particular about it, and that the player is its first \
Claude architect whose teams bring decisions and incidents.
- Per chapter: its "key" unchanged; "title", an imperative phrase; "district", the place in \
the company where the team works; "intro", who wants what and what is hard about it; \
"outro", what is true once the chapter is done.
- Keep every term listed as KEEP in the chapter's intro, spelled the same.
- Every title and district differs from the others and from the present ones.
- Never name the present company. Name no person. Hint at no solution in an intro.
- Plain, concrete, present tense, no jokes, no hype.

LENGTHS, in words: {{LIMITS}}.
Reply with ONLY one JSON object, no markdown fences:
{{SKELETON}}\
"""

_FIXED = re.compile(r"\b\w+_\w+\b|\b[A-Z]+\.md\b|\bCI/CD\b|\bCI\b|\bMCP\b|\bJSON\b|\bClaude Code\b|\b\d+%")


def fixed_terms(text: str) -> list[str]:
    """What a chapter's questions rely on: tool and file names, protocols, figures."""
    return list(dict.fromkeys(_FIXED.findall(text)))


def messages(model: Theme, brief: str, skeleton: str) -> tuple[str, str]:
    """`model`: the theme retold (the built-in one)."""
    limits = ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in LIMITS.items())
    system = _SYSTEM.replace("{{LIMITS}}", limits).replace("{{SKELETON}}", skeleton)
    blocks = [
        f"CHAPTER {key}\ntitle: {c.title}\ndistrict: {c.district}\nintro: {c.intro}\noutro: {c.outro}\n"
        f"KEEP: {', '.join(fixed_terms(c.intro)) or '-'}"
        for key, c in model.chapters.items()
    ]
    return system, (
        f"THE NEW COMPANY: {brief}\n\nTHE PRESENT SETTING\ncompany: {model.company}\nintro: {model.intro}\n\n"
        + "\n\n".join(blocks)
    )


def reply_errors(parsed: dict, model: Theme, other_companies: Sequence[str]) -> list[str]:
    """The gate of a draft, as sentences the model can act on (empty when it passes)."""
    try:
        reply = ThemeReply.model_validate(parsed)
    except ValidationError as exc:
        return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]
    keys = [c.key for c in reply.chapters]
    if sorted(keys) != sorted(model.chapters):
        return [f"write each of these chapters once: {', '.join(model.chapters)}"]
    errors = []
    texts = [("company", reply.company, "company"), ("intro", reply.intro, "intro")]
    for c in reply.chapters:
        texts += [
            (f"{c.key} {f}", getattr(c, f), k)
            for f, k in (
                ("title", "chapter title"),
                ("district", "district"),
                ("intro", "chapter intro"),
                ("outro", "chapter outro"),
            )
        ]
        if lost := [t for t in fixed_terms(model.chapters[c.key].intro) if t not in c.intro]:
            errors.append(f"{c.key} intro lost {', '.join(lost)}")
    for where, text, limit in texts:
        lo, hi = LIMITS[limit]
        if not lo <= (words := len(text.split())) <= hi:
            errors.append(f"{where} has {words} words, {lo}-{hi} are allowed")
        if named := names_of(text, other_companies):
            errors.append(f"{where} names another setting's company ({', '.join(named)})")
    if not names_of(reply.intro, [reply.company]):
        errors.append("the intro does not name the company")
    for field in ("title", "district"):
        seen = {getattr(c, field).lower() for c in model.chapters.values()}
        for c in reply.chapters:
            value = getattr(c, field).lower()
            if value in seen:
                errors.append(f"{c.key} {field} {getattr(c, field)!r} is used already: write another")
            seen.add(value)
    return errors


def theme_of(parsed: dict, key: str, order: Sequence[str]) -> Theme:
    """The accepted reply as a proposed theme, its chapters in `order`."""
    reply = ThemeReply.model_validate(parsed)
    chapters = {c.key: c.model_dump(exclude={"key"}) for c in reply.chapters}
    return Theme.model_validate(
        {
            "key": key,
            "company": reply.company.strip(),
            "intro": reply.intro,
            "chapters": {k: chapters[k] for k in order},
        }
    )
