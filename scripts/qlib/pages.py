"""The parts of a wiki page: what `build_wiki.py` generates, and a hub's hand-written synthesis."""

import re

from qlib.text import page_name

GENERATED_START = "<!-- generated:start (build_wiki.py rewrites this part; write outside it) -->"


GENERATED_END = "<!-- generated:end -->"


WIKI_FIXED_PAGES = ("index", "log", "Misconceptions", "CLAUDE")


def wiki_page_names(catalog):
    """Every page name build_wiki.py writes (company, chapters, objectives, fixed pages)."""
    names = list(WIKI_FIXED_PAGES)
    if catalog:
        names.append(page_name(catalog.get("company")))
        names += [page_name(s["title"]) for s in catalog.get("scenarios") or []]
        names += [page_name(o["title"]) for o in catalog.get("objectives") or []]
    return [n for n in names if n]


def replace_generated(old, body):
    """`old` with the text between the generated markers set to `body`; the rest is kept.
    Without markers the region is added at the end."""
    region = f"{GENERATED_START}\n{body.rstrip()}\n{GENERATED_END}"
    start, end = old.find(GENERATED_START), old.find(GENERATED_END)
    if start == -1 or end == -1 or end < start:
        return (old.rstrip("\n") + "\n\n" if old.strip() else "") + region + "\n"
    return old[:start] + region + old[end + len(GENERATED_END) :]


# What build_wiki.py writes below a new page's generated region, for Claude to replace.
SYNTHESIS_HEADING = "## Synthesis"


SYNTHESIS_PLACEHOLDER = (
    "_Claude keeps this part: connections, patterns and open questions across "
    "the pages above. See CLAUDE.md._"
)


def hub_synthesis(text):
    """A hub page's synthesis: the text below the generated region without its
    `## Synthesis` heading, "" when there is none or only the placeholder."""
    end = text.find(GENERATED_END)
    if end == -1:
        return ""
    rest = text[end + len(GENERATED_END) :].replace("\r\n", "\n").strip()
    if rest.startswith(SYNTHESIS_HEADING):
        rest = rest[len(SYNTHESIS_HEADING) :].strip()
    return "" if rest in ("", SYNTHESIS_PLACEHOLDER) else rest


def with_hub_synthesis(text, synthesis):
    """`text` with the part below the generated region set to `synthesis` under its heading."""
    end = text.find(GENERATED_END)
    head = text if end == -1 else text[: end + len(GENERATED_END)]
    return f"{head.rstrip()}\n\n{SYNTHESIS_HEADING}\n{synthesis.strip()}\n"


APART_HEADING = "### What sets each one apart"


_APART_LINK = re.compile(r"^\s*-\s*\[\[([^\]|#]+)")


def apart_titles(synthesis):
    """The question note titles the synthesis's "What sets each one apart" list links,
    in its order (the first link of each item); [] without the block."""
    start = synthesis.find(APART_HEADING)
    if start == -1:
        return []
    titles = []
    for line in synthesis[start + len(APART_HEADING) :].splitlines():
        if line.startswith("#"):
            break
        m = _APART_LINK.match(line)
        if m:
            titles.append(m.group(1).strip())
    return titles


def teaching_order(question_ids, synthesis, id_of_title):
    """A hub's questions in teaching order: the ones its "What sets each one apart" list
    names, in that order, then the rest as `question_ids` lists them. `id_of_title` maps a
    note title to its question id; a title of another hub or no note is skipped."""
    members = list(dict.fromkeys(question_ids))
    named = [id_of_title[t] for t in apart_titles(synthesis) if id_of_title.get(t) in members]
    named = list(dict.fromkeys(named))
    return named + [i for i in members if i not in named]
