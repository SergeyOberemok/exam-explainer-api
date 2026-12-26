"""The exact names in a question's texts: settings, commands, files and models. Compared in
code, since a name is either written or not."""

import re

from claude_exam.api.content.numbers import invented_numbers
from claude_exam.api.pipeline.quality.scores import Names
from claude_exam.api.pipeline.quality.sources import DOCUMENTATION, Source, is_from, words

# What is written like a name of its own: fork_session, setPermissionMode, --bare, CLAUDE.md,
# /status, "Opus 5.5".
_NAME = re.compile(
    r"(?<![\w-])--?[a-z][\w-]+"
    r"|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"
    r"|\b[a-z]+[A-Z]\w*\b"
    r"|\b[A-Z][a-z]+[A-Z][a-z]\w*\b"
    r"|[~.\w/-]*\w\.(?:md|json|jsonl|ya?ml|toml|env|sh|py|ts|js)\b"
    r"|(?<![\w/.~<])/[a-z][a-z-]+\b(?!/)"
    r"|\b(?:Opus|Sonnet|Haiku|Fable) \d+(?:\.\d+)?\b"
)
_FILE = re.compile(r"/[^/\s]+\.\w+$")
# Names of the trade every reader knows, whatever the question says.
_EVERYDAY = frozenset({"github", "gitlab", "typescript", "javascript", "iphone", "macos", "ios"})

# The tools every option about a hook or a rule mentions: what matters is what the hook or rule
# does with them.
_TOOLS = frozenset({"Bash", "Edit", "Write", "Read", "Grep", "Glob"})
# An example, not a name: "/foldername", ".claude/skills/.../SKILL.md", "docs/x.md".
_PLACEHOLDER = re.compile(r"^/[a-z-]*name$|\.\.\.|(?:^|/)[a-z]\.\w+$")


def _known(name: str, text: str) -> bool:
    """Whether the name stands in the text with its marks: "resume" is not --resume, and
    "Opus 5.5" does not name Opus 5."""
    name = " ".join(name.split())
    return bool(words(name).strip()) and bool(
        re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-]|\.\d)", " ".join(text.split()), re.IGNORECASE)
    )


def names_in(text: str) -> list[str]:
    return [
        n
        for n in dict.fromkeys(_NAME.findall(text))
        if n.lower() not in _EVERYDAY and not _PLACEHOLDER.search(n)
    ]


def _counted(needed: list[str], sources: list[Source]) -> list[str]:
    """The needed names a reader could look up. One that no documentation source of the question
    has is the team's own (its tool, its file) and says nothing outside this question; a flag is
    always the product's."""
    documented = "\n".join(s.text for s in sources if is_from(s.id, DOCUMENTATION))
    return [
        n for n in needed if not set(n.split("|")) <= _TOOLS and (n.startswith("--") or _known(n, documented))
    ]


def compare(needed: list[str], texts: list[str], sources: list[Source], answers: list[str]) -> Names:
    """The needed names the texts use, and the names and numbers of the texts that neither a
    source nor an answer has."""
    needed = _counted(needed, sources)
    told_text = "\n".join(texts)
    # "settings.json" tells ".claude/settings.json" to a reader who sees the options.
    short = {n: n.rstrip("/").rsplit("/", 1)[-1] if _FILE.search(n) else n for n in needed}
    everything = "\n".join([*(s.text for s in sources), *answers])
    invented = [n for t in texts for n in names_in(t) if not _known(n, everything)]
    invented += invented_numbers(everything, texts)
    return Names(
        frozenset(needed),
        frozenset(n for n in needed if _known(n, told_text) or _known(short[n], told_text)),
        tuple(dict.fromkeys(invented)),
    )
