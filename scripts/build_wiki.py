"""Build the wiki pages of the vault from raw/*.json and raw/_catalog.json.

Usage: python -I scripts/build_wiki.py [vault_dir] [--dry-run]
(vault_dir defaults to VAULT_PATH, else ../claude-exam-questions)

Writes, under the vault:
- Wiki/Story/<Company>.md        the company, the stages and the chapters in play order
- Wiki/Chapters/<Title>.md       one per chapter: intro, outro, its questions per stage in story order
- Wiki/Objectives/<Title>.md     one per learning objective: its questions by difficulty, the
                                 misconceptions of their wrong answers, what is confused with it
- Wiki/Misconceptions.md         every misconception by objective, the most frequent confusions
- index.md                       the catalog of every page, one line each
- log.md                         one line appended per run that changed something

Only the part between the generated markers (qlib.GENERATED_START / END) is rewritten:
anything written around it (Claude's synthesis, your notes) is kept. A page is written only
when it changes, so a second run writes nothing. Question notes are linked by file name, found
by the `id` in their frontmatter (renaming a note is fine; run this again afterwards).
Exits 1 without writing when a wiki page would share its name with a question note.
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
    def __init__(self, vault, catalog, records, notes):
        self.vault, self.catalog, self.records = vault, catalog, records
        self.notes = notes  # id -> note name (file name without .md)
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
        missing = by_chapter.get(None, 0)
        if missing:
            lines += ["", f"{missing} questions belong to no chapter (a scenario paragraph no chapter claims)."]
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
        self.index()
        return self.pages


def new_page(props, title, body):
    fm = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in props.items())
    synthesis = "" if title in ("Index",) else (
        "\n## Synthesis\n_Claude keeps this part: connections, patterns and open questions across "
        "the pages above. See CLAUDE.md._\n"
    )
    return f"---\n{fm}\n---\n\n# {title}\n\n{qlib.replace_generated('', body)}{synthesis}"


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

    pages = Wiki(vault, catalog, records, notes).build()
    names = collections.Counter(os.path.splitext(os.path.basename(rel))[0].lower() for rel in pages)
    clash = sorted({n for n in notes.values() if n.lower() in names} | {n for n, c in names.items() if c > 1})
    if clash:
        print("Page names shared by a question note or by two pages (Obsidian links by name):")
        print("\n".join(f"  {n}" for n in clash))
        sys.exit("aborted: rename the note(s), nothing written")

    changed = []
    for rel, (props, title, body) in sorted(pages.items()):
        path = os.path.join(vault, rel)
        if os.path.exists(path):
            with open(path, encoding="utf8") as fh:
                old = fh.read().replace("\r\n", "\n")
            content = qlib.replace_generated(old, body)
        else:
            old, content = None, new_page(props, title, body)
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
