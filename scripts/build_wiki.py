"""Build the wiki pages of the vault from raw/*.json and raw/_catalog.json.

Usage: python -I scripts/build_wiki.py [vault_dir] [--dry-run]
(vault_dir defaults to VAULT_PATH, else ../claude-exam-questions)

Writes, under the vault:
- Wiki/Story/<Company>.md        the company, the stages and the chapters in play order
- Wiki/Chapters/<Title>.md       one per chapter: intro, outro, its questions per stage in story order
- Wiki/Objectives/<Title>.md     one per learning objective: its questions by difficulty, the
                                 misconceptions of their wrong answers, what is confused with it,
                                 the objectives it requires and that require it (Wiki/relations.json)
- Wiki/Misconceptions.md         every misconception by objective, the most frequent confusions
- Wiki/Problems/<Title>.md       one hub per problem in Wiki/problems.json (curated by Claude with
                                 the problem-linker skill): its questions, objectives and chapters,
                                 and its relations to other hubs (Wiki/relations.json, named in
                                 plain text so the graph view still clusters by hub)
- Wiki/Synthesis/Claude capability map.md
                                 the diagrams of Wiki/capability_map.json (curated by Claude): a
                                 mindmap of domains, capabilities and problems, how the domains
                                 relate to the principles, one diagram per domain. Problems wear
                                 their crate colour in the game (raw/_problems.json `hex`). Only its
                                 generated region; nothing without the JSON
- Wiki/Entities/<key>.md         one per entry of Wiki/entities.json (the entity catalog, curated
                                 by Claude with the entity-linker skill): the questions whose card
                                 draws a cast member or an action as it (raw `game.cast` /
                                 `game.actions` `entity`). Named by key (names such as "Claude" or
                                 ".mcp.json" make bad file names), with the name as an alias
- index.md                       the catalog of every page, one line each
- log.md                         one line appended per run that changed something

Only the part between the generated markers (GENERATED_START / END) is rewritten:
anything written around it (Claude's synthesis, your notes) is kept. A page is written only
when it changes, so a second run writes nothing. Question notes are linked by file name, found
by the `id` in their frontmatter (renaming a note is fine; run this again afterwards).
When Wiki/problems.json is missing and raw/_problems.json (the problems of the last pushed
improvement pass, export_raw.py) exists, it is written from there first (RESTORE), and so is
Wiki/capability_map.json from raw/_capability_map.json, and Wiki/entities.json and
Wiki/entity_links.json from raw/_entities.json and raw/_entity_links.json, and
Wiki/relations.json from raw/_relations.json; a hub
page without a synthesis gets the pushed one: a vault rebuilt from raw/ starts from the last
pass. Only a hub page being created gets it (a renamed hub too, matched by key), so a
synthesis the vault cleared stays cleared. What the vault has is never overwritten.

Exits 1 without writing when a wiki page would share its name with a question note, or when
Wiki/problems.json is malformed or names a question raw/ does not have, or when
Wiki/capability_map.json is malformed, names a problem problems.json lacks or places one twice,
or when Wiki/relations.json is malformed or names a problem key or objective that does not exist.
Prints STALE for a problem page the mapping no longer names (never deleted), UNGROUPED for each
question in no problem and UNMAPPED for each problem the capability map places nowhere, and
STALE for an entity page the catalog no longer has.
"""

import collections
import datetime
import json
import os
import re
import sys
from urllib.parse import quote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
from qlib.capability_map import (
    CAPABILITY_MAP_PAGE,
    CAPABILITY_MAP_PAGE_REL,
    CAPABILITY_MAP_REL,
    RAW_CAPABILITY_MAP_REL,
    capability_map_placement,
    load_capability_map,
    write_capability_map_file,
)
from qlib.entities import (
    ENTITIES_DIR,
    ENTITIES_REL,
    ENTITY_LINKS_REL,
    RAW_ENTITIES_REL,
    RAW_ENTITY_LINKS_REL,
    load_entities,
    load_entity_links,
    write_entities_file,
    write_entity_links_file,
)
from qlib.notes import validate
from qlib.pages import replace_generated, with_hub_synthesis
from qlib.problems import (
    PROBLEMS_DIR,
    PROBLEMS_REL,
    RAW_PROBLEMS_REL,
    load_problems,
    resolve_problem_ref,
    write_problems_file,
)
from qlib.relations import RAW_RELATIONS_REL, RELATIONS_REL, load_relations, write_relations_file
from qlib.text import link, md, page_name
from qlib.vault import CATALOG_FILE, existing_ids, load_catalog, parse_flags, raw_paths, resolve_vault

DIFFICULTY = {1: "Easy", 2: "Medium", 3: "Hard"}
# How a relation reads from each end: (from the source, from the target).
RELATION_WORDS = {
    "REQUIRES": ("Needs first", "Needed first by"),
    "CONTRASTS_WITH": ("Contrasts with", "Contrasts with"),
    "SAME_PRINCIPLE": ("Same principle as", "Same principle as"),
    "LEADS_TO": ("Its fix leads to", "Follows from the fix of"),
    "ADVANCED_OF": ("Harder case of", "Has a harder case in"),
}


# How a question's link reads from its source.
LINK_WORDS = {
    "NEXT": "Goes on to (unrelated)",
    "LEADS_TO": "Its fix exposes",
    "REPAIRS": "The mistake shows up in",
    "CONTRASTS_WITH": "Looks alike, but isn't",
    "DEEPENS": "Harder version",
    "SAME_CASE": "Same company, next problem",
}


def _summary(d, limit=110):
    text = re.sub(r"\s+", " ", ((d.get("game") or {}).get("ask") or d["stem"]).strip())
    return md(text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…")


class Wiki:
    def __init__(
        self,
        vault,
        catalog,
        records,
        notes,
        problems=(),
        capability_map=None,
        hexes=None,
        entities=None,
        relations=None,
        campaigns=(),
        links=(),
    ):
        self.campaigns, self.links = (
            list(campaigns),
            list(links),
        )  # raw/_campaigns.json, raw/_question_links.json
        self.vault, self.catalog, self.records = vault, catalog, records
        self.relations = relations or {"hubs": [], "objectives": []}  # load_relations
        self.entities = entities  # load_entities, or None
        self.capability_map = capability_map  # load_capability_map, or None
        self.hexes = hexes or {}  # problem key -> crate colour (raw/_problems.json)
        self.unmapped = []  # problems the capability map places nowhere
        self.notes = notes  # id -> note name (file name without .md)
        self.problem_defs = list(problems)  # load_problems
        self.by_id = {d["id"]: d for d in records}
        self.errors = []  # problems.json ids raw/ does not have
        self.stages = catalog["stages"]
        self.objectives = {o["key"]: o for o in catalog["objectives"]}
        self.pages = {}  # vault-relative path -> (frontmatter dict, title, generated body)

    # ---------- helpers ----------

    def q(self, d):
        """A question as a link (or its id when it has no note yet)."""
        name = self.notes.get(d["id"])
        return f"[[{name}]]" if name else f"`{d['id']}` (no note yet: run new_from_raw.py)"

    def obj_link(self, key):
        o = self.objectives.get(key)
        return link(o["title"]) if o else f"`{key}`"

    def obj_title(self, key):
        """An objective's title as plain text (no link)."""
        o = self.objectives.get(key)
        return o["title"] if o else f"`{key}`"

    @staticmethod
    def main_objective(d):
        keys = (d.get("objectives") or {}).get("keys") or []
        return keys[0]["key"] if keys else None

    @staticmethod
    def difficulty(d):
        return (d.get("objectives") or {}).get("difficulty")

    def add(self, rel, props, title, lines):
        self.pages[rel] = (props, title, "\n".join(lines).strip("\n"))

    def question_line(self, d, with_chapter=False):
        bits = [self.q(d)]
        diff = self.difficulty(d)
        if diff:
            bits.append(DIFFICULTY.get(diff, str(diff)).lower())
        if with_chapter and (d.get("scenario") or {}).get("title"):
            bits.append(link(d["scenario"]["title"]))
        return "- " + " · ".join(bits) + f": {_summary(d)}"

    # ---------- pages ----------

    def company(self):
        c = self.catalog
        by_chapter = collections.Counter((d.get("scenario") or {}).get("key") for d in self.records)
        lines = [
            c["company_intro"],
            "",
            "## Stages",
            "Every chapter goes through the same stages, in this order:",
        ]
        lines += [f"1. **{s['title']}**: {s['description']}" for s in self.stages]
        lines += ["", "## Chapters"]
        for s in c["scenarios"]:
            lines.append(f"1. {link(s['title'])} ({s['district']}): {by_chapter.get(s['key'], 0)} questions")
        unclaimed = sum(
            1
            for d in self.records
            if not (d.get("scenario") or {}).get("key") and d.get("kind") != "developer"
        )
        developer = sum(1 for d in self.records if d.get("kind") == "developer")
        if developer:
            lines += [
                "",
                f"{developer} developer-exam questions have no chapter by design: they play in a stage only.",
            ]
        if unclaimed:
            lines += [
                "",
                f"{unclaimed} questions belong to no chapter (a scenario paragraph no chapter claims).",
            ]
        self.add(f"Wiki/Story/{page_name(c['company'])}.md", {"type": "story"}, c["company"], lines)

    def chapters(self):
        stage_title = {s["key"]: s["title"] for s in self.stages}
        for s in self.catalog["scenarios"]:
            qs = [d for d in self.records if (d.get("scenario") or {}).get("key") == s["key"]]
            lines = [
                f"Part of {link(self.catalog['company'])} · district: {s['district']}",
                "",
                f"> [!abstract] Intro\n> {s['intro']}",
                "",
                f"> [!quote] Outro\n> {s['outro']}",
                "",
                f"## Questions ({len(qs)})",
            ]
            if not qs:
                lines.append("No questions yet.")
            by_stage = collections.defaultdict(list)
            for d in qs:
                by_stage[(d.get("story") or {}).get("stage") or ""].append(d)
            for key in [st["key"] for st in self.stages] + [""]:
                group = by_stage.get(key)
                if not group:
                    continue
                group.sort(key=lambda d: ((d.get("story") or {}).get("order") or 0, d["id"]))
                lines += ["", f"### {stage_title.get(key, 'No stage yet')}"]
                lines += [self.question_line(d) for d in group]
            objs = collections.Counter(self.main_objective(d) for d in qs if self.main_objective(d))
            if objs:
                lines += ["", "## Objectives practised here"]
                lines += [
                    f"- {self.obj_link(k)}: {n}" for k, n in sorted(objs.items(), key=lambda x: (-x[1], x[0]))
                ]
            props = {"type": "chapter", "key": s["key"], "district": s["district"], "questions": len(qs)}
            self.add(f"Wiki/Chapters/{page_name(s['title'])}.md", props, s["title"], lines)

    def objective_pages(self):
        for key, o in self.objectives.items():
            main = [d for d in self.records if self.main_objective(d) == key]
            also = [
                d
                for d in self.records
                if self.main_objective(d) != key
                and key in [k["key"] for k in (d.get("objectives") or {}).get("keys") or []]
            ]
            lines = [
                f"**Section:** {o['section']}",
                "",
                f"> {o['statement']}",
                "",
                f"## Questions ({len(main)})",
            ]
            if not main:
                lines.append("No question has this as its main objective yet.")
            for diff in (1, 2, 3, None):
                group = sorted((d for d in main if self.difficulty(d) == diff), key=lambda d: d["id"])
                if group:
                    lines += ["", f"### {DIFFICULTY.get(diff, 'Not rated')}"]
                    lines += [self.question_line(d, with_chapter=True) for d in group]
            if also:
                lines += ["", "### Also practised in"] + [
                    self.question_line(d, True) for d in sorted(also, key=lambda d: d["id"])
                ]
            wrong = [
                (d, x)
                for d in main
                for x in (d.get("objectives") or {}).get("distractors") or []
                if x.get("misconception")
            ]
            if wrong:
                lines += [
                    "",
                    "## Misconceptions",
                    "What learners who pick a wrong answer to these questions believe:",
                ]
                for d, x in wrong:
                    tail = (
                        f" · confused with {self.obj_link(x['confused_with'])}"
                        if x.get("confused_with")
                        else ""
                    )
                    lines.append(f"- {md(x['misconception'])} ({self.q(d)}, answer {x['answer']}){tail}")
            confused = [
                (d, x)
                for d in self.records
                for x in (d.get("objectives") or {}).get("distractors") or []
                if x.get("confused_with") == key
            ]
            if confused:
                lines += [
                    "",
                    "## Mistaken for this objective",
                    "Wrong answers that would be right if the question were about this objective:",
                ]
                for d, x in confused:
                    lines.append(f"- {self.q(d)}, answer {x['answer']}: {md(x['misconception'])}")
            lines += self.relation_lines(key, "objectives", self.obj_link, "Learning order")
            props = {"type": "objective", "key": key, "section": o["section"], "questions": len(main)}
            self.add(f"Wiki/Objectives/{page_name(o['title'])}.md", props, o["title"], lines)

    def misconceptions(self):
        by_obj = collections.defaultdict(list)
        pairs = collections.Counter()
        for d in self.records:
            main = self.main_objective(d)
            for x in (d.get("objectives") or {}).get("distractors") or []:
                if x.get("misconception"):
                    by_obj[main].append((d, x))
                    if main and x.get("confused_with"):
                        pairs[(main, x["confused_with"])] += 1
        lines = ["Every misconception behind a wrong answer, from the objectives step of the pipeline.", ""]
        if pairs:
            lines += [
                "## Most frequent confusions",
                "| Question is about | Mistaken for | Times |",
                "| --- | --- | --- |",
            ]
            for (a, b), n in pairs.most_common(15):
                lines.append(f"| {self.obj_link(a)} | {self.obj_link(b)} | {n} |")
            lines.append("")
        lines.append("## By objective")
        for key in sorted(by_obj, key=lambda k: (k is None, (self.objectives.get(k) or {}).get("title", ""))):
            lines += ["", f"### {self.obj_link(key) if key else 'Untagged questions'}"]
            for d, x in by_obj[key]:
                lines.append(f"- {md(x['misconception'])} ({self.q(d)}, answer {x['answer']})")
        total = sum(len(v) for v in by_obj.values())
        self.add(
            "Wiki/Misconceptions.md", {"type": "overview", "misconceptions": total}, "Misconceptions", lines
        )

    @property
    def hub_titles(self):
        return {p["key"]: p["title"] for p in self.problem_defs if p.get("key")}

    def relation_lines(self, key, side, name, heading):
        """The relations of `side` touching `key`, one line each (its type read from this
        end, the other end by `name`, the why; a proposed one marked so)."""
        if not key:
            return []
        lines = []
        for e in self.relations[side]:
            if key not in (e["source"], e["target"]) or e["source"] == e["target"]:
                continue
            out = e["source"] == key
            words = RELATION_WORDS.get(e["type"], (e["type"], e["type"]))[0 if out else 1]
            other = e["target"] if out else e["source"]
            mark = " _(proposed)_" if e["status"] != "reviewed" else ""
            lines.append(f"- {words} **{name(other)}**{mark}: {md(e['why'])}")
        return ["", f"## {heading}", *lines] if lines else []

    def relation_errors(self):
        """Relations naming a problem key or an objective that does not exist."""
        known = {"hubs": set(self.hub_titles), "objectives": set(self.objectives)}
        what = {"hubs": "problem key", "objectives": "objective"}
        return [
            f"{RELATIONS_REL} {side}: no {what[side]} '{k}' ({e['source']} -{e['type']}-> {e['target']})"
            for side in ("hubs", "objectives")
            for e in self.relations[side]
            for k in (e["source"], e["target"])
            if k not in known[side]
        ]

    def problems(self):
        """One hub page per curated problem. It links only its questions (chapters, objectives and
        related pages are named in plain text), so in the graph the questions cluster around their
        hub instead of being pulled together through the chapter and objective pages."""
        for p in self.problem_defs:
            members = []
            for i in p["questions"]:
                if i in self.by_id:
                    members.append(self.by_id[i])
                else:
                    self.errors.append(
                        f"{PROBLEMS_REL} '{p['title']}': no raw question {i} (held or gone "
                        "from the bank? remove it from the problem, or export_raw.py --include-held)"
                    )
            lines = [p["summary"], ""] if p["summary"] else []
            lines.append(f"## Questions ({len(members)})")
            for d in members:
                line, chapter = self.question_line(d), (d.get("scenario") or {}).get("title")
                if chapter:
                    head, sep, tail = line.partition(": ")
                    line = f"{head} · {chapter}{sep}{tail}"
                lines.append(line)
            objs = collections.Counter(self.main_objective(d) for d in members if self.main_objective(d))
            if objs:
                lines += ["", "## Objectives involved"]
                lines += [
                    f"- {self.obj_title(k)}: {n}"
                    for k, n in sorted(objs.items(), key=lambda x: (-x[1], x[0]))
                ]
            chapters = collections.Counter((d.get("scenario") or {}).get("title") for d in members)
            chapters.pop(None, None)
            if chapters:
                lines += ["", "## Chapters"]
                lines += [f"- {t}: {n}" for t, n in sorted(chapters.items(), key=lambda x: (-x[1], x[0]))]
            if p["see"]:
                lines += ["", "See also: " + ", ".join(p["see"])]
            lines += self.relation_lines(
                p.get("key"), "hubs", lambda k: self.hub_titles.get(k, f"`{k}`"), "Related problems"
            )
            props = {"type": "problem", "questions": len(members)}
            self.add(
                os.path.join(PROBLEMS_DIR, f"{p['title']}.md").replace(os.sep, "/"),
                props,
                p["title"],
                lines,
            )

    def campaign_pages(self):
        """One page per campaign: its path act by act, and for each question its inputs and
        outputs, the links out of it with reason and line, and where it is reached from. The
        questions' own notes hold no links to each other, so the hubs stay the clusters."""
        for c in self.campaigns:
            order = [(a, i) for a in c["acts"] for i in a["question_ids"] if i in self.by_id]
            at = {i: n for n, (_, i) in enumerate(order, 1)}

            def name(i, at=at):
                shown = self.q(self.by_id[i]) if i in self.by_id else f"`{i}`"
                return f"{at[i]}. {shown}" if i in at else shown

            lines = [
                f"**Goal:** {md(c['goal'])}",
                "",
                f"> {md(c['opening'])}",
                "",
                f"**{c['meter']['name']}:** {' · '.join(c['meter']['levels'])} (a right answer moves it left, a wrong one right)",
                "",
                "Read this to see why the game offers a door: the link's reason and line, and the case at each end.",
            ]
            for n, a in enumerate(c["acts"], 1):
                lines += [
                    "",
                    f"## Act {n}: {a['title']}",
                    f"Problem: {self.hub_titles.get(a['hub'], a['hub'])}",
                    "",
                    f"> [!abstract] Intro\n> {md(a['intro'])}",
                    "",
                    f"> [!quote] Outro\n> {md(a['outro'])}",
                ]
                for i in a["question_ids"]:
                    if i in at:
                        lines += self.campaign_question(i, at, name)
                if n <= len(c["bridges"]):
                    lines += ["", f"**Bridge to act {n + 1}:** {md(c['bridges'][n - 1])}"]
            lines += ["", "## Endings", *(f"- **{k}**: {md(t)}" for k, t in c["endings"].items())]
            props = {"type": "campaign", "domain": c["domain"], "exam": c["kind"], "questions": len(order)}
            self.add(f"Wiki/Campaigns/{page_name(c['title'])}.md", props, c["title"], lines)

    def campaign_question(self, i, at, name):
        d = self.by_id[i]
        lines = ["", f"### {at[i]}. {self.notes.get(i, i)}", f"{self.q(d)} · `{i}`"]
        case = d.get("case") or {}
        for field, label in (
            ("starts_from", "Starts from"),
            ("symptom", "Seen"),
            ("cause", "Cause"),
            ("fixed", "Fixed"),
            ("leaves_open", "Leaves open"),
        ):
            if case.get(field):
                lines.append(f"- **{label}:** {md(case[field])}")
        lines += [f"- **If {w['answer']}:** {md(w['then'])}" for w in case.get("if_wrong") or []]
        out = sorted(
            (e for e in self.links if e["source"] == i), key=lambda e: at.get(e["target"], 0) != at[i] + 1
        )
        for e in out:
            answer = f" (after answer {e['answer']})" if e.get("answer") else ""
            lines += [
                f"- → **{LINK_WORDS.get(e['type'], e['type'])}**{answer} {name(e['target'])}",
                f"    - line: {md(e['line'])}",
            ]
            if e.get("why"):
                lines.append(f"    - why: {md(e['why'])}")
        into = [name(e["source"]) for e in self.links if e["target"] == i]
        if into:
            lines.append("- ← Reached from " + ", ".join(into))
        return lines

    # --- the entity catalog ------------------------------------------------------------

    def drawn_as(self):
        """key -> [(question, [names its card draws as that entity])], in raw order."""
        out = collections.defaultdict(list)
        for d in self.records:
            game = d.get("game") or {}
            names = collections.defaultdict(list)
            for m in [*(game.get("cast") or []), *(game.get("actions") or [])]:
                if isinstance(m, dict) and m.get("entity"):
                    names[m["entity"]].append(m.get("name") or "")
            for key, found in names.items():
                out[key].append((d, sorted(set(found))))
        return out

    def entity_pages(self):
        """One page per catalog entity, named by its key: the questions whose card draws it."""
        if not self.entities:
            return
        drawn = self.drawn_as()
        for e in self.entities["entities"]:
            members = drawn.get(e["key"], [])
            lines = [e["summary"], ""] if e.get("summary") else []
            lines.append(
                f"{e['kind']} entity · icon `{'`, `'.join(e['icons'])}`"
                + (f" · also called {', '.join(e['aliases'])}" if e.get("aliases") else "")
            )
            lines += ["", f"## Questions ({len(members)})"]
            for d, names in members:
                as_ = ", ".join(md(n) for n in names if n and n.lower() != e["name"].lower())
                lines.append(self.question_line(d) + (f" (as {as_})" if as_ else ""))
            props = {
                "type": "entity",
                "kind": e["kind"],
                "icon": e["icons"][0] if e["icons"] else "",
                "aliases": [e["name"]],
                "questions": len(members),
            }
            self.add(f"{ENTITIES_DIR}/{e['key']}.md".replace(os.sep, "/"), props, e["name"], lines)

    def entity_index_lines(self):
        if not self.entities:
            return []
        drawn = self.drawn_as()
        lines = ["", "## Entities", "What the game's cards draw, by the catalog (Wiki/entities.json):"]
        for kind in ("claude", "scene", "action"):
            items = [e for e in self.entities["entities"] if e["kind"] == kind]
            if items:
                lines.append(
                    f"- {kind}: "
                    + ", ".join(f"[[{e['key']}|{e['name']}]] ({len(drawn.get(e['key'], []))})" for e in items)
                )
        return lines

    # --- the capability map ------------------------------------------------------------

    MAP_DOMAIN_STYLE = "fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41,font-weight:bold"
    MAP_PRINCIPLE_STYLE = "fill:#fff7e0,stroke:#b8860b,color:#3d2c00"

    def _href(self, page):
        return (
            "obsidian://open?vault="
            + quote(os.path.basename(os.path.normpath(self.vault)))
            + "&file="
            + quote(page, safe="")
        )

    @staticmethod
    def _quoted(text):
        return '"' + text.replace('"', "#quot;") + '"'

    @staticmethod
    def _plain(text):
        """A mindmap label: no brackets, which mindmap reads as node shapes."""
        return re.sub(r"[()\[\]{}]", "", text)

    def capability_page(self):
        """Wiki/Synthesis/Claude capability map.md from Wiki/capability_map.json: the mindmap,
        the domains with the principles their problems rest on, and one diagram per domain
        with the questions its problems share with others. A problem node is `p<n>`, n its
        place in Wiki/problems.json; its fill is its crate colour in the game."""
        cmap = self.capability_map
        if cmap is None:
            return
        placed, errors, self.unmapped = capability_map_placement(cmap, self.problem_defs)
        if errors:
            self.errors += errors
            return
        by_ref, num = {}, {}
        for n, p in enumerate(self.problem_defs):
            ident = p["key"] or p["title"]
            by_ref[ident], num[ident] = p, n
        resolve = {}
        for p in self.problem_defs:
            if p["key"]:
                resolve[p["key"]] = p["key"]
            resolve.setdefault(p["title"].lower(), p["key"] or p["title"])

        def ident_of(ref):
            return resolve_problem_ref(resolve, ref)

        def count(ident):
            return sum(1 for i in by_ref[ident]["questions"] if i in self.by_id)

        domains = [
            {**d, "caps": [(c["title"], [ident_of(r) for r in c["problems"]]) for c in d["capabilities"]]}
            for d in cmap["domains"]
        ]
        dom_of = {i: d["key"] for d in domains for _, ids in d["caps"] for i in ids}
        principles = sorted({s for i in dom_of for s in by_ref[i]["see"]})
        sid = {s: f"s{n}" for n, s in enumerate(principles)}
        members = collections.defaultdict(list)
        for i in sorted(dom_of, key=lambda i: num[i]):
            for q in by_ref[i]["questions"]:
                members[q].append(i)
        shared = collections.Counter()
        for idents in members.values():
            for x, a in enumerate(idents):
                for b in idents[x + 1 :]:
                    shared[(a, b)] += 1

        def node(i):
            return f"p{num[i]}"

        def dnode(key):
            # Domain node ids are prefixed, so no key is a Mermaid keyword (`end`) or
            # another node's id (`p3`, `s0`).
            return "d_" + key.replace("-", "_")

        lines = ["## The whole map", "", "```mermaid", "mindmap", f"  root(({self._plain(cmap['root'])}))"]
        for d in domains:
            lines.append(f"    {self._plain(d['title'])}")
            for cap, ids in d["caps"]:
                lines.append(f"      {self._plain(cap)}")
                lines += [f"        {self._plain(by_ref[i]['title'])} · {count(i)}" for i in ids]
        lines += [
            "```",
            "",
            "## How the domains relate",
            "",
            "Solid arrows are dependencies between the domains, drawn by judgement: a domain builds on "
            "the one it points from. Dotted arrows run from a domain to a principle; the number on each "
            "is how many of the domain's problems rest on that principle (`see` on the hubs). The "
            "principles cut across the domains, which is why the same wrong belief turns up in several "
            "of them.",
            "",
            "```mermaid",
            "flowchart LR",
        ]
        lines += [f"  {dnode(d['key'])}[{self._quoted(d['title'])}]" for d in domains]
        lines += [f"  {sid[s]}([{self._quoted(s)}])" for s in principles]
        lines += [
            f"  {dnode(r['source'])} -->|{self._quoted(r['label'])}| {dnode(r['target'])}"
            if r["label"]
            else f"  {dnode(r['source'])} --> {dnode(r['target'])}"
            for r in cmap["relations"]
        ]
        per = collections.Counter((dom_of[i], s) for i in dom_of for s in by_ref[i]["see"])
        lines += [f"  {dnode(d)} -.->|{n}| {sid[s]}" for (d, s), n in sorted(per.items())]
        lines.append(f"  classDef domain {self.MAP_DOMAIN_STYLE}")
        lines.append(f"  classDef principle {self.MAP_PRINCIPLE_STYLE}")
        lines.append(f"  class {','.join(dnode(d['key']) for d in domains)} domain")
        if principles:
            lines.append(f"  class {','.join(sid[s] for s in principles)} principle")
        lines += [f'  click {sid[s]} href "{self._href("Wiki/Synthesis/" + s)}"' for s in principles]
        lines += ["```", "", "## Domain by domain", ""]
        for d in domains:
            ids = [i for _, cids in d["caps"] for i in cids]
            total = sum(count(i) for i in ids)
            head = f"{d['summary']} " if d["summary"] else ""
            lines += [
                f"### {d['title']}",
                "",
                f"{head}{len(ids)} problem{'s' if len(ids) != 1 else ''}, {total} question placements.",
                "",
                "```mermaid",
                "flowchart LR",
            ]
            for c, (cap, cids) in enumerate(d["caps"]):
                lines.append(f"  subgraph {dnode(d['key'])}_c{c}[{self._quoted(cap)}]")
                lines += [f"    {node(i)}[{self._quoted(by_ref[i]['title'])}]" for i in cids]
                lines.append("  end")
            used = set()
            for i in ids:
                for s in by_ref[i]["see"]:
                    lines.append(f"  {node(i)} -.-> {sid[s]}")
                    used.add(s)
            mine = [(a, b, n) for (a, b), n in shared.items() if a in ids or b in ids]
            ext = sorted({x for a, b, _ in mine for x in (a, b) if x not in ids}, key=lambda i: num[i])
            for a, b, n in mine:
                lines.append(
                    f"  {node(a)} <-->|{self._quoted(f'{n} shared question' + ('s' if n > 1 else ''))}| {node(b)}"
                )
            lines += [f"  {node(x)}[{self._quoted(by_ref[x]['title'])}]" for x in ext]
            lines += [f"  {sid[s]}([{self._quoted(s)}])" for s in sorted(used)]
            drawn = sorted(set(ids) | set(ext), key=lambda i: num[i])
            for i in drawn:
                hex_ = self.hexes.get(by_ref[i]["key"] or "")
                if hex_:
                    lines.append(f"  style {node(i)} fill:#{hex_},stroke:#555,color:#222")
            if used:
                lines.append(f"  classDef principle {self.MAP_PRINCIPLE_STYLE}")
                lines.append(f"  class {','.join(sid[s] for s in sorted(used))} principle")
            lines += [
                f'  click {node(i)} href "{self._href(PROBLEMS_DIR.replace(os.sep, "/") + "/" + by_ref[i]["title"])}"'
                for i in drawn
            ]
            lines += [f'  click {sid[s]} href "{self._href("Wiki/Synthesis/" + s)}"' for s in sorted(used)]
            lines += ["```", ""]
            for cap, cids in d["caps"]:
                lines.append(
                    f"- **{cap}:** " + ", ".join(f"[[{by_ref[i]['title']}]] ({count(i)})" for i in cids)
                )
            if used:
                lines.append("- **Principles:** " + ", ".join(f"[[{s}]]" for s in sorted(used)))
            if mine:
                lines.append(
                    "- **Shared with other hubs:** "
                    + "; ".join(f"[[{by_ref[a]['title']}]] and [[{by_ref[b]['title']}]]" for a, b, _ in mine)
                )
            lines.append("")
        props = {"type": "synthesis"}
        self.add(CAPABILITY_MAP_PAGE_REL.replace(os.sep, "/"), props, CAPABILITY_MAP_PAGE, lines)

    def ungrouped(self):
        """The questions no problem lists (only meaningful once there are problems)."""
        if not self.problem_defs:
            return []
        grouped = {i for p in self.problem_defs for i in p["questions"]}
        return [d for d in self.records if d["id"] not in grouped]

    def index(self):
        c = self.catalog
        lines = [
            "The catalog of the wiki. Read this first, then open the pages it points to.",
            "",
            "## Story",
            f"- {link(c['company'])}: the company, its stages and chapters",
        ]
        lines += ["", "## Chapters"]
        for s in c["scenarios"]:
            n = sum(1 for d in self.records if (d.get("scenario") or {}).get("key") == s["key"])
            lines.append(f"- {link(s['title'])}: {n} questions. {s['intro'].split('. ')[0].rstrip('.')}.")
        lines += ["", "## Objectives"]
        for key, o in sorted(self.objectives.items(), key=lambda x: (x[1]["section"], x[1]["title"])):
            n = sum(1 for d in self.records if self.main_objective(d) == key)
            lines.append(f"- {link(o['title'])} ({o['section']}, {n} questions): {o['statement']}")
        if self.problem_defs:
            lines += ["", "## Problems", "Questions grouped by the problem they pose, across chapters:"]
            for p in self.problem_defs:
                n = sum(1 for i in p["questions"] if i in self.by_id)
                lines.append(
                    f"- [[{p['title']}]] ({n} questions)" + (f": {p['summary']}" if p["summary"] else "")
                )
        if self.campaigns:
            lines += [
                "",
                "## Campaigns",
                "A section of the bank played as one story, with the links between its questions:",
            ]
            lines += [
                f"- {link(c['title'])} ({c['domain']}, {c['kind']}): {c['goal']}" for c in self.campaigns
            ]
        lines += self.entity_index_lines()
        lines += [
            "",
            "## Overviews",
            "- [[Misconceptions]]: every misconception, the most frequent confusions",
            "- [[Questions.base]]: all question notes as a table (by chapter, stage, difficulty, status)",
        ]
        lines += ["", "## Synthesis (written by Claude)"]
        lines += self.synthesis_lines() or ["None yet."]
        lines += ["", f"## Questions ({len(self.records)})"]
        for d in sorted(
            self.records,
            key=lambda d: ((d.get("scenario") or {}).get("title") or "~", self.notes.get(d["id"], d["id"])),
        ):
            lines.append(self.question_line(d, with_chapter=True))
        self.add("index.md", {"type": "index"}, "Index", lines)

    def synthesis_lines(self):
        """One line per Wiki/Synthesis page, with the `summary:` of its frontmatter."""
        folder = os.path.join(self.vault, "Wiki", "Synthesis")
        out = []
        for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if not f.endswith(".md"):
                continue
            with open(os.path.join(folder, f), encoding="utf8") as fh:
                head = fh.read(3000)
            m = re.search(r'^summary:\s*"?(.*?)"?\s*$', head.split("\n---", 1)[0], re.M)
            out.append(f"- [[{os.path.splitext(f)[0]}]]" + (f": {m.group(1)}" if m and m.group(1) else ""))
        return out

    def build(self):
        self.company()
        self.chapters()
        self.objective_pages()
        self.misconceptions()
        self.problems()
        self.campaign_pages()
        self.capability_page()
        self.entity_pages()
        self.index()
        self.errors += self.relation_errors()
        return self.pages


def restore_problems(vault, dry):
    """Write Wiki/problems.json from raw/_problems.json when the vault has none; returns
    the raw problems ([] without the file). Exits on a malformed raw file."""
    raw, errors = load_problems(vault, RAW_PROBLEMS_REL)
    if errors:
        print("\n".join(f"ERROR  {e}" for e in errors))
        sys.exit("aborted: fix raw/_problems.json (run export_raw.py), nothing written")
    path = os.path.join(vault, PROBLEMS_REL)
    if raw and not os.path.exists(path):
        print(f"RESTORE {PROBLEMS_REL} from {RAW_PROBLEMS_REL} ({len(raw)} problems)")
        if not dry:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            extra = {
                "method": f"restored from {RAW_PROBLEMS_REL} (the last push)",
                "updated": datetime.date.today().isoformat(),
            }
            write_problems_file(path, raw, extra)
    return raw


def restore_capability_map(vault, dry):
    """Write Wiki/capability_map.json from raw/_capability_map.json when the vault has none.
    Exits on a malformed raw file."""
    path = os.path.join(vault, CAPABILITY_MAP_REL)
    if os.path.exists(path):
        return None
    raw, errors = load_capability_map(vault, RAW_CAPABILITY_MAP_REL)
    if errors:
        print("\n".join(f"ERROR  {e}" for e in errors))
        sys.exit("aborted: fix raw/_capability_map.json (run export_raw.py), nothing written")
    if raw is not None:
        print(f"RESTORE {CAPABILITY_MAP_REL} from {RAW_CAPABILITY_MAP_REL}")
        if not dry:
            raw["extra"] = {"updated": datetime.date.today().isoformat()}
            write_capability_map_file(path, raw)
    return raw


def restore_entities(vault, dry):
    """Write Wiki/entities.json and Wiki/entity_links.json from raw/ when the vault lacks
    them. Exits on a malformed raw file."""
    pairs = (
        (ENTITIES_REL, RAW_ENTITIES_REL, load_entities, write_entities_file),
        (
            ENTITY_LINKS_REL,
            RAW_ENTITY_LINKS_REL,
            load_entity_links,
            lambda path, links: write_entity_links_file(
                path, links, {"updated": datetime.date.today().isoformat()}
            ),
        ),
    )
    for rel, raw_rel, load, write in pairs:
        path = os.path.join(vault, rel)
        if os.path.exists(path) or not os.path.exists(os.path.join(vault, raw_rel)):
            continue
        raw, errors = load(vault, rel=raw_rel)
        if errors or raw is None:
            print("\n".join(f"ERROR  {e}" for e in errors))
            sys.exit(f"aborted: fix {raw_rel} (run export_raw.py), nothing written")
        print(f"RESTORE {rel} from {raw_rel}")
        if not dry:
            write(path, raw)


def restore_relations(vault, dry):
    """Write Wiki/relations.json from raw/_relations.json when the vault has none; returns
    what it restored (None when nothing). Exits on a malformed raw file."""
    path = os.path.join(vault, RELATIONS_REL)
    if os.path.exists(path) or not os.path.exists(os.path.join(vault, RAW_RELATIONS_REL)):
        return None
    raw, errors = load_relations(vault, RAW_RELATIONS_REL)
    if errors or raw is None:
        print("\n".join(f"ERROR  {e}" for e in errors))
        sys.exit(f"aborted: fix {RAW_RELATIONS_REL} (run export_raw.py), nothing written")
    print(f"RESTORE {RELATIONS_REL} from {RAW_RELATIONS_REL}")
    if not dry:
        raw["extra"] = {"updated": datetime.date.today().isoformat()}
        write_relations_file(path, raw)
    return raw


def raw_hexes(vault):
    """Each pushed problem's crate colour (raw/_problems.json `hex`, by key)."""
    path = os.path.join(vault, RAW_PROBLEMS_REL)
    try:
        with open(path, encoding="utf-8-sig") as fh:
            items = json.load(fh).get("problems") or []
    except (OSError, ValueError, AttributeError):
        return {}
    return {
        p["key"]: p["hex"]
        for p in items
        if isinstance(p, dict)
        and isinstance(p.get("key"), str)
        and isinstance(p.get("hex"), str)
        and p["hex"]
    }


def raw_list(vault, name, key):
    """The list `key` of an exported file ([] without the file)."""
    path = os.path.join(vault, "raw", name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)[key]


def pushed_synthesis(raw, problem):
    """The synthesis the last push stored for `problem` (by key, else by title), or ""."""
    for r in raw:
        if (problem["key"] and r["key"] == problem["key"]) or (
            not problem["key"] and r["title"] == problem["title"]
        ):
            return r["synthesis"]
    return ""


def new_page(props, title, body):
    fm = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in props.items())
    synthesis = (
        ""
        if title in ("Index",)
        else (
            "\n## Synthesis\n_Claude keeps this part: connections, patterns and open questions across "
            "the pages above. See CLAUDE.md._\n"
        )
    )
    return f"---\n{fm}\n---\n\n# {title}\n\n{replace_generated('', body)}{synthesis}"


def with_props(text, props):
    """`text` with the frontmatter keys this script owns (`props`) set to their current
    values; other keys and their order are kept, a missing key is added at the end."""
    if not text.startswith("---\n"):
        return text
    end = text.find("\n---\n", 4)
    if end == -1:
        return text
    lines, seen = text[4:end].split("\n"), set()
    for i, line in enumerate(lines):
        key = line.split(":", 1)[0]
        if ":" in line and key in props and not line.startswith((" ", "-")):
            lines[i] = f"{key}: {json.dumps(props[key], ensure_ascii=False)}"
            seen.add(key)
    lines += [f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in props.items() if k not in seen]
    return "---\n" + "\n".join(lines) + text[end:]


def main():
    args, flags = parse_flags(sys.argv[1:], {"--dry-run"})
    if len(args) > 1:
        sys.exit(__doc__)
    dry = "--dry-run" in flags
    vault = resolve_vault(args[0] if args else None)
    catalog = load_catalog(vault)
    if not catalog:
        sys.exit(f"no raw/{CATALOG_FILE}: run scripts/export_raw.py first")

    records, errors = [], 0
    for path in raw_paths(vault):
        try:
            with open(path, encoding="utf8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"ERROR  {os.path.basename(path)}: {e}")
            errors += 1
            continue
        err = validate(d)
        if err:
            print(f"ERROR  {os.path.basename(path)}: {err}")
            errors += 1
            continue
        records.append(d)
    notes = {i: os.path.splitext(os.path.basename(p))[0] for i, p in existing_ids(vault).items()}
    raw_problems = restore_problems(vault, dry)
    problems, problem_errors = load_problems(vault)
    if dry and raw_problems and not os.path.exists(os.path.join(vault, PROBLEMS_REL)):
        problems = raw_problems  # what the restore would write
    hubs = {os.path.join(PROBLEMS_DIR, f"{p['title']}.md").replace(os.sep, "/"): p for p in problems}
    raw_map = restore_capability_map(vault, dry)
    capability_map, map_errors = load_capability_map(vault)
    if dry and raw_map is not None and capability_map is None and not map_errors:
        capability_map = raw_map  # what the restore would write
    problem_errors += map_errors
    restore_entities(vault, dry)
    entities, entity_errors = load_entities(vault)
    if (
        dry
        and entities is None
        and not entity_errors
        and os.path.exists(os.path.join(vault, RAW_ENTITIES_REL))
    ):
        entities, entity_errors = load_entities(vault, rel=RAW_ENTITIES_REL)  # what the restore writes
    problem_errors += entity_errors
    raw_relations = restore_relations(vault, dry)
    relations, relation_errors = load_relations(vault)
    if dry and relations is None and raw_relations is not None:
        relations = raw_relations  # what the restore would write
    problem_errors += relation_errors

    wiki = Wiki(
        vault,
        catalog,
        records,
        notes,
        problems,
        capability_map,
        raw_hexes(vault),
        entities,
        relations,
        raw_list(vault, "_campaigns.json", "campaigns"),
        raw_list(vault, "_question_links.json", "links"),
    )
    pages = wiki.build()
    problem_errors += wiki.errors
    if problem_errors:
        print("\n".join(f"ERROR  {e}" for e in problem_errors))
        sys.exit(
            "aborted: fix Wiki/problems.json, Wiki/capability_map.json, Wiki/entities.json or "
            "Wiki/relations.json, nothing written"
        )
    names = collections.Counter(os.path.splitext(os.path.basename(rel))[0].lower() for rel in pages)
    synth_dir = os.path.join(vault, "Wiki", "Synthesis")
    synthesis = [
        os.path.splitext(f)[0]
        for f in (os.listdir(synth_dir) if os.path.isdir(synth_dir) else [])
        if f.endswith(".md")
    ]
    # The capability map page lives with the synthesis pages but its diagrams are built here.
    synthesis = [n for n in synthesis if n != CAPABILITY_MAP_PAGE or capability_map is None]
    clash = sorted(
        {n for n in [*notes.values(), *synthesis] if n.lower() in names}
        | {n for n, c in names.items() if c > 1}
    )
    if clash:
        print("Page names shared by a question note or by two pages (Obsidian links by name):")
        print("\n".join(f"  {n}" for n in clash))
        sys.exit("aborted: rename the note(s), nothing written")
    folder = os.path.join(vault, PROBLEMS_DIR)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        rel = f"{PROBLEMS_DIR}/{f}".replace(os.sep, "/")
        if f.endswith(".md") and rel not in pages:
            print(f"STALE  {rel} (no longer in {PROBLEMS_REL}; delete it or add it back)")
    folder = os.path.join(vault, ENTITIES_DIR)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        rel = f"{ENTITIES_DIR}/{f}".replace(os.sep, "/")
        if f.endswith(".md") and rel not in pages:
            print(f"STALE  {rel} (no longer in {ENTITIES_REL}; delete it or add it back)")
    folder = os.path.join(vault, "Wiki", "Campaigns")
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if f.endswith(".md") and f"Wiki/Campaigns/{f}" not in pages:
            print(f"STALE  Wiki/Campaigns/{f} (no such campaign in raw/_campaigns.json; delete it)")
    for d in wiki.ungrouped():
        print(f"UNGROUPED  {notes.get(d['id'], d['id'])}")
    for title in wiki.unmapped:
        print(f"UNMAPPED  {title} (place it in {CAPABILITY_MAP_REL})")

    changed = []
    for rel, (props, title, body) in sorted(pages.items()):
        path = os.path.join(vault, rel)
        if os.path.exists(path):
            with open(path, encoding="utf8") as fh:
                old = fh.read().replace("\r\n", "\n")
            content = with_props(replace_generated(old, body), props)
        else:
            old, content = None, new_page(props, title, body)
        # Only a hub page being created (a vault rebuilt from raw/, or a renamed hub, by key)
        # gets the pushed synthesis: one the vault cleared stays cleared.
        restored = pushed_synthesis(raw_problems, hubs[rel]) if rel in hubs and old is None else ""
        if restored:
            content = with_hub_synthesis(content, restored)
        if content == old:
            continue
        changed.append(rel)
        print(("UPDATE " if old is not None else "CREATE ") + rel)
        if not dry:
            os.makedirs(os.path.dirname(path) or vault, exist_ok=True)
            with open(path, "w", encoding="utf8", newline="\n") as fh:
                fh.write(content)

    if changed and not dry:
        log = os.path.join(vault, "log.md")
        head = (
            ""
            if os.path.exists(log)
            else '# Log\n\nAppend-only. `grep "^## \\[" log.md | tail -5` shows the last entries.\n'
        )
        with open(log, "a", encoding="utf8", newline="\n") as fh:
            fh.write(
                f"{head}\n## [{datetime.date.today().isoformat()}] build | "
                f"{len(records)} questions, {len(changed)} pages changed\n"
            )
    print(
        f"{'DRY RUN: ' if dry else ''}pages={len(pages)} changed={len(changed)} questions={len(records)} errors={errors}"
    )
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
