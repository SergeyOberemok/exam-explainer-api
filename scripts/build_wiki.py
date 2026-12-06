"""Build the wiki pages of the vault from raw/*.json and raw/_catalog.json.

Usage: python -I scripts/build_wiki.py [vault_dir] [--dry-run]
(vault_dir defaults to VAULT_PATH, else ../claude-exam-questions)

Writes, under the vault:
- Wiki/Story/<Company>.md        the company, the stages and the chapters in play order
- Wiki/Chapters/<Title>.md       one per chapter: intro, outro, its questions per stage in story order
- Wiki/Objectives/<Title>.md     one per learning objective: its questions by difficulty, the
                                 misconceptions of their wrong answers, what is confused with it
- Wiki/Misconceptions.md         every misconception by objective, the most frequent confusions
- Wiki/Problems/<Title>.md       one hub per problem in Wiki/problems.json (curated by Claude with
                                 the problem-linker skill): its questions, objectives and chapters
- index.md                       the catalog of every page, one line each
- log.md                         one line appended per run that changed something

Only the part between the generated markers (qlib.GENERATED_START / END) is rewritten:
anything written around it (Claude's synthesis, your notes) is kept. A page is written only
when it changes, so a second run writes nothing. Question notes are linked by file name, found
by the `id` in their frontmatter (renaming a note is fine; run this again afterwards).
When Wiki/problems.json is missing and raw/_problems.json (the problems of the last pushed
improvement pass, export_raw.py) exists, it is written from there first (RESTORE), and a hub
page without a synthesis gets the pushed one: a vault rebuilt from raw/ starts from the last
pass. Only a hub page being created gets it (a renamed hub too, matched by key), so a
synthesis the vault cleared stays cleared. What the vault has is never overwritten.

Exits 1 without writing when a wiki page would share its name with a question note, or when
Wiki/problems.json is malformed or names a question raw/ does not have. Prints STALE for a
problem page the mapping no longer names (never deleted) and UNGROUPED for each question
in no problem.
"""
import collections
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I removes it
import qlib  # noqa: E402

DIFFICULTY = {1: "Easy", 2: "Medium", 3: "Hard"}


def _summary(d, limit=110):
    text = re.sub(r"\s+", " ", ((d.get("game") or {}).get("ask") or d["stem"]).strip())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


class Wiki:
    def __init__(self, vault, catalog, records, notes, problems=()):
        self.vault, self.catalog, self.records = vault, catalog, records
        self.notes = notes  # id -> note name (file name without .md)
        self.problem_defs = list(problems)  # qlib.load_problems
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
        return qlib.link(o["title"]) if o else f"`{key}`"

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
            bits.append(qlib.link(d["scenario"]["title"]))
        return "- " + " · ".join(bits) + f": {_summary(d)}"

    # ---------- pages ----------

    def company(self):
        c = self.catalog
        by_chapter = collections.Counter((d.get("scenario") or {}).get("key") for d in self.records)
        lines = [c["company_intro"], "", "## Stages", "Every chapter goes through the same stages, in this order:"]
        lines += [f"1. **{s['title']}**: {s['description']}" for s in self.stages]
        lines += ["", "## Chapters"]
        for s in c["scenarios"]:
            lines.append(f"1. {qlib.link(s['title'])} ({s['district']}): {by_chapter.get(s['key'], 0)} questions")
        unclaimed = sum(1 for d in self.records if not (d.get("scenario") or {}).get("key") and d.get("kind") != "developer")
        developer = sum(1 for d in self.records if d.get("kind") == "developer")
        if developer:
            lines += ["", f"{developer} developer-exam questions have no chapter by design: they play in a stage only."]
        if unclaimed:
            lines += ["", f"{unclaimed} questions belong to no chapter (a scenario paragraph no chapter claims)."]
        self.add(f"Wiki/Story/{qlib.page_name(c['company'])}.md", {"type": "story"}, c["company"], lines)

    def chapters(self):
        stage_title = {s["key"]: s["title"] for s in self.stages}
        for s in self.catalog["scenarios"]:
            qs = [d for d in self.records if (d.get("scenario") or {}).get("key") == s["key"]]
            lines = [f"Part of {qlib.link(self.catalog['company'])} · district: {s['district']}", "",
                     f"> [!abstract] Intro\n> {s['intro']}", "", f"> [!quote] Outro\n> {s['outro']}", "",
                     f"## Questions ({len(qs)})"]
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
                lines += [f"- {self.obj_link(k)}: {n}" for k, n in sorted(objs.items(), key=lambda x: (-x[1], x[0]))]
            props = {"type": "chapter", "key": s["key"], "district": s["district"], "questions": len(qs)}
            self.add(f"Wiki/Chapters/{qlib.page_name(s['title'])}.md", props, s["title"], lines)

    def objective_pages(self):
        for key, o in self.objectives.items():
            main = [d for d in self.records if self.main_objective(d) == key]
            also = [d for d in self.records if self.main_objective(d) != key
                    and key in [k["key"] for k in (d.get("objectives") or {}).get("keys") or []]]
            lines = [f"**Section:** {o['section']}", "", f"> {o['statement']}", "", f"## Questions ({len(main)})"]
            if not main:
                lines.append("No question has this as its main objective yet.")
            for diff in (1, 2, 3, None):
                group = sorted((d for d in main if self.difficulty(d) == diff), key=lambda d: d["id"])
                if group:
                    lines += ["", f"### {DIFFICULTY.get(diff, 'Not rated')}"]
                    lines += [self.question_line(d, with_chapter=True) for d in group]
            if also:
                lines += ["", "### Also practised in"] + [self.question_line(d, True) for d in sorted(also, key=lambda d: d["id"])]
            wrong = [(d, x) for d in main for x in (d.get("objectives") or {}).get("distractors") or [] if x.get("misconception")]
            if wrong:
                lines += ["", "## Misconceptions", "What learners who pick a wrong answer to these questions believe:"]
                for d, x in wrong:
                    tail = f" · confused with {self.obj_link(x['confused_with'])}" if x.get("confused_with") else ""
                    lines.append(f"- {x['misconception']} ({self.q(d)}, answer {x['answer']}){tail}")
            confused = [(d, x) for d in self.records for x in (d.get("objectives") or {}).get("distractors") or []
                        if x.get("confused_with") == key]
            if confused:
                lines += ["", "## Mistaken for this objective",
                          "Wrong answers that would be right if the question were about this objective:"]
                for d, x in confused:
                    lines.append(f"- {self.q(d)}, answer {x['answer']}: {x['misconception']}")
            props = {"type": "objective", "key": key, "section": o["section"], "questions": len(main)}
            self.add(f"Wiki/Objectives/{qlib.page_name(o['title'])}.md", props, o["title"], lines)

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
            lines += ["## Most frequent confusions", "| Question is about | Mistaken for | Times |", "| --- | --- | --- |"]
            for (a, b), n in pairs.most_common(15):
                lines.append(f"| {self.obj_link(a)} | {self.obj_link(b)} | {n} |")
            lines.append("")
        lines.append("## By objective")
        for key in sorted(by_obj, key=lambda k: (k is None, (self.objectives.get(k) or {}).get("title", ""))):
            lines += ["", f"### {self.obj_link(key) if key else 'Untagged questions'}"]
            for d, x in by_obj[key]:
                lines.append(f"- {x['misconception']} ({self.q(d)}, answer {x['answer']})")
        total = sum(len(v) for v in by_obj.values())
        self.add("Wiki/Misconceptions.md", {"type": "overview", "misconceptions": total}, "Misconceptions", lines)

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
                        f"{qlib.PROBLEMS_REL} '{p['title']}': no raw question {i} (held or gone "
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
                lines += [f"- {self.obj_title(k)}: {n}" for k, n in sorted(objs.items(), key=lambda x: (-x[1], x[0]))]
            chapters = collections.Counter((d.get("scenario") or {}).get("title") for d in members)
            chapters.pop(None, None)
            if chapters:
                lines += ["", "## Chapters"]
                lines += [f"- {t}: {n}" for t, n in sorted(chapters.items(), key=lambda x: (-x[1], x[0]))]
            if p["see"]:
                lines += ["", "See also: " + ", ".join(p["see"])]
            props = {"type": "problem", "questions": len(members)}
            self.add(os.path.join(qlib.PROBLEMS_DIR, f"{p['title']}.md").replace(os.sep, "/"), props, p["title"], lines)

    def ungrouped(self):
        """The questions no problem lists (only meaningful once there are problems)."""
        if not self.problem_defs:
            return []
        grouped = {i for p in self.problem_defs for i in p["questions"]}
        return [d for d in self.records if d["id"] not in grouped]

    def index(self):
        c = self.catalog
        lines = ["The catalog of the wiki. Read this first, then open the pages it points to.", "",
                 "## Story", f"- {qlib.link(c['company'])}: the company, its stages and chapters"]
        lines += ["", "## Chapters"]
        for s in c["scenarios"]:
            n = sum(1 for d in self.records if (d.get("scenario") or {}).get("key") == s["key"])
            lines.append(f"- {qlib.link(s['title'])}: {n} questions. {s['intro'].split('. ')[0].rstrip('.')}.")
        lines += ["", "## Objectives"]
        for key, o in sorted(self.objectives.items(), key=lambda x: (x[1]["section"], x[1]["title"])):
            n = sum(1 for d in self.records if self.main_objective(d) == key)
            lines.append(f"- {qlib.link(o['title'])} ({o['section']}, {n} questions): {o['statement']}")
        if self.problem_defs:
            lines += ["", "## Problems", "Questions grouped by the problem they pose, across chapters:"]
            for p in self.problem_defs:
                n = sum(1 for i in p["questions"] if i in self.by_id)
                lines.append(f"- [[{p['title']}]] ({n} questions)" + (f": {p['summary']}" if p["summary"] else ""))
        lines += ["", "## Overviews", "- [[Misconceptions]]: every misconception, the most frequent confusions",
                  "- [[Questions.base]]: all question notes as a table (by chapter, stage, difficulty, status)"]
        lines += ["", "## Synthesis (written by Claude)"]
        lines += self.synthesis_lines() or ["None yet."]
        lines += ["", f"## Questions ({len(self.records)})"]
        for d in sorted(self.records, key=lambda d: ((d.get("scenario") or {}).get("title") or "~", self.notes.get(d["id"], d["id"]))):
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
        self.index()
        return self.pages


def restore_problems(vault, dry):
    """Write Wiki/problems.json from raw/_problems.json when the vault has none; returns
    the raw problems ([] without the file). Exits on a malformed raw file."""
    raw, errors = qlib.load_problems(vault, qlib.RAW_PROBLEMS_REL)
    if errors:
        print("\n".join(f"ERROR  {e}" for e in errors))
        sys.exit("aborted: fix raw/_problems.json (run export_raw.py), nothing written")
    path = os.path.join(vault, qlib.PROBLEMS_REL)
    if raw and not os.path.exists(path):
        print(f"RESTORE {qlib.PROBLEMS_REL} from {qlib.RAW_PROBLEMS_REL} ({len(raw)} problems)")
        if not dry:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            extra = {"method": f"restored from {qlib.RAW_PROBLEMS_REL} (the last push)",
                     "updated": datetime.date.today().isoformat()}
            qlib.write_problems_file(path, raw, extra)
    return raw


def pushed_synthesis(raw, problem):
    """The synthesis the last push stored for `problem` (by key, else by title), or ""."""
    for r in raw:
        if (problem["key"] and r["key"] == problem["key"]) or (not problem["key"] and r["title"] == problem["title"]):
            return r["synthesis"]
    return ""


def new_page(props, title, body):
    fm = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in props.items())
    synthesis = "" if title in ("Index",) else (
        "\n## Synthesis\n_Claude keeps this part: connections, patterns and open questions across "
        "the pages above. See CLAUDE.md._\n"
    )
    return f"---\n{fm}\n---\n\n# {title}\n\n{qlib.replace_generated('', body)}{synthesis}"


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
    args, flags = qlib.parse_flags(sys.argv[1:], {"--dry-run"})
    if len(args) > 1:
        sys.exit(__doc__)
    dry = "--dry-run" in flags
    vault = qlib.resolve_vault(args[0] if args else None)
    catalog = qlib.load_catalog(vault)
    if not catalog:
        sys.exit(f"no raw/{qlib.CATALOG_FILE}: run scripts/export_raw.py first")

    records, errors = [], 0
    for path in qlib.raw_paths(vault):
        try:
            with open(path, encoding="utf8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"ERROR  {os.path.basename(path)}: {e}")
            errors += 1
            continue
        err = qlib.validate(d)
        if err:
            print(f"ERROR  {os.path.basename(path)}: {err}")
            errors += 1
            continue
        records.append(d)
    notes = {i: os.path.splitext(os.path.basename(p))[0] for i, p in qlib.existing_ids(vault).items()}
    raw_problems = restore_problems(vault, dry)
    problems, problem_errors = qlib.load_problems(vault)
    if dry and raw_problems and not os.path.exists(os.path.join(vault, qlib.PROBLEMS_REL)):
        problems = raw_problems  # what the restore would write
    hubs = {os.path.join(qlib.PROBLEMS_DIR, f"{p['title']}.md").replace(os.sep, "/"): p for p in problems}

    wiki = Wiki(vault, catalog, records, notes, problems)
    pages = wiki.build()
    problem_errors += wiki.errors
    if problem_errors:
        print("\n".join(f"ERROR  {e}" for e in problem_errors))
        sys.exit("aborted: fix Wiki/problems.json, nothing written")
    names = collections.Counter(os.path.splitext(os.path.basename(rel))[0].lower() for rel in pages)
    synth_dir = os.path.join(vault, "Wiki", "Synthesis")
    synthesis = [os.path.splitext(f)[0] for f in (os.listdir(synth_dir) if os.path.isdir(synth_dir) else []) if f.endswith(".md")]
    clash = sorted({n for n in [*notes.values(), *synthesis] if n.lower() in names} | {n for n, c in names.items() if c > 1})
    if clash:
        print("Page names shared by a question note or by two pages (Obsidian links by name):")
        print("\n".join(f"  {n}" for n in clash))
        sys.exit("aborted: rename the note(s), nothing written")
    folder = os.path.join(vault, qlib.PROBLEMS_DIR)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        rel = f"{qlib.PROBLEMS_DIR}/{f}".replace(os.sep, "/")
        if f.endswith(".md") and rel not in pages:
            print(f"STALE  {rel} (no longer in {qlib.PROBLEMS_REL}; delete it or add it back)")
    for d in wiki.ungrouped():
        print(f"UNGROUPED  {notes.get(d['id'], d['id'])}")

    changed = []
    for rel, (props, title, body) in sorted(pages.items()):
        path = os.path.join(vault, rel)
        if os.path.exists(path):
            with open(path, encoding="utf8") as fh:
                old = fh.read().replace("\r\n", "\n")
            content = with_props(qlib.replace_generated(old, body), props)
        else:
            old, content = None, new_page(props, title, body)
        # Only a hub page being created (a vault rebuilt from raw/, or a renamed hub, by key)
        # gets the pushed synthesis: one the vault cleared stays cleared.
        restored = pushed_synthesis(raw_problems, hubs[rel]) if rel in hubs and old is None else ""
        if restored:
            content = qlib.with_hub_synthesis(content, restored)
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
        head = "" if os.path.exists(log) else "# Log\n\nAppend-only. `grep \"^## \\[\" log.md | tail -5` shows the last entries.\n"
        with open(log, "a", encoding="utf8", newline="\n") as fh:
            fh.write(f"{head}\n## [{datetime.date.today().isoformat()}] build | "
                     f"{len(records)} questions, {len(changed)} pages changed\n")
    print(f"{'DRY RUN: ' if dry else ''}pages={len(pages)} changed={len(changed)} questions={len(records)} errors={errors}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
