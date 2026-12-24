"""Push one improvement pass of the study vault into the database.

The vault (`../claude-exam-questions`) is where questions are improved: normalization and
adjustment passes that make the question flow more informative (decision-shaped titles,
normalized tags, the problem groups in Wiki/problems.json with each hub's synthesis). Run
this after a pass, once the vault is built and consistent: it reads

- every question note's `id`, file name (its title) and `tags`;
- Wiki/problems.json, and the `## Synthesis` of each hub page Wiki/Problems/<Title>.md,
- Wiki/capability_map.json, when there is one (the domains and capabilities the problems
  are placed under; refs by key, or by title for a problem not pushed yet),
- Wiki/entities.json and Wiki/entity_links.json, when there are (the entity catalog and
  each question's cast and events linked to it, curated with the entity-linker skill;
  a changed catalog or link outdates the composed game documents, so run a compose
  backfill after the push),
- Wiki/relations.json, when there is one (typed relations between problem hubs, by key,
  and between learning objectives; proposed by ICA, `status` reviewed once the user
  accepts them; curated with the relation-linker skill),

and stores them through `FindingsService.push` (`problems`, `question_findings`,
`capability_map`, `entity_catalog`, `knowledge_relations`), which
checks the whole pass first and writes nothing when something breaks a rule. A problem
pushed for the first time also gets its permanent crate colour in the game
(`problem_colours`). Then run
`export_raw.py`, so `raw/` carries the pass (a vault rebuilt from it starts from there).

It refuses before asking the database when the vault is not consistent: Wiki/problems.json
does not read or names a question raw/ does not have, a hub page is missing (run
build_wiki.py) or a hub page is no longer in Wiki/problems.json (STALE). A question in no
problem is fine (a one-off) and only listed (UNGROUPED), and so is a problem the capability
map places nowhere (UNMAPPED), and, for a pass without a map, a problem the stored map still
places that the pass no longer pushes (STALE MAP). A malformed map, or one naming a problem the pass lacks or
placing one twice, is refused. A problem listing a question raw/
lacks (held, or gone from the bank) is refused with what to do. A new problem gets its
stable key from the push, written back into Wiki/problems.json and the map's refs (the only
files it changes besides the `push` entry of log.md). After a push that changed something it reminds you to
run export_raw.py, which closes the loop.

Usage: uv run python scripts/push_findings.py [DATABASE_URL] [--vault DIR] [--dry-run]
Without DATABASE_URL the one from the environment or `.env` is used; without --vault, the
vault of default_vault(). Exits 1 when the vault or the pass is refused.
"""

import argparse
import asyncio
import datetime
import json
import os
import sys
from pathlib import Path

from claude_exam.api.core import collections
from claude_exam.api.findings.errors import FindingInvalid, TitleTaken
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.findings.schemas import PushReport, VaultIteration
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.cli.session import open_database

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlib.capability_map import CAPABILITY_MAP_REL, load_capability_map, replace_capability_map_refs
from qlib.entities import ENTITY_LINKS_REL, load_entities, load_entity_links
from qlib.notes import parse_old
from qlib.pages import apart_titles, hub_synthesis, teaching_order
from qlib.problems import PROBLEMS_DIR, PROBLEMS_REL, load_problems, resolve_problem_ref, write_problems_file
from qlib.relations import RELATIONS_REL, load_relations, relations_payload
from qlib.vault import existing_ids, raw_paths, resolve_vault


def hub_rel(name: str) -> str:
    """A hub page's path in messages, as build_wiki.py prints it."""
    return f"{PROBLEMS_DIR}/{name}".replace(os.sep, "/")


def read_vault(vault: str) -> tuple[dict, list[dict], list[str], list[str]]:
    """The pass as `VaultIteration` data (with `capability_map` when the vault has one), the
    problems as `qlib.problems.load_problems` read them, why the vault cannot be pushed (empty when
    it can) and the notes in no problem."""
    faults: list[str] = []
    notes = existing_ids(vault)
    questions = []
    for question_id, path in sorted(notes.items(), key=lambda x: x[1]):
        with open(path, encoding="utf8") as fh:
            tags, _ = parse_old(fh.read())
        title = os.path.splitext(os.path.basename(path))[0]
        questions.append({"question_id": question_id, "title": title, "tags": tags})

    problems, errors = load_problems(vault)
    faults += errors
    raw_ids = {Path(p).stem for p in raw_paths(vault)}
    hub_dir = os.path.join(vault, PROBLEMS_DIR)
    pushed = []
    id_of_title = {q["title"]: q["question_id"] for q in questions}
    for p in problems:
        faults += [
            f"{PROBLEMS_REL} '{p['title']}': no raw question {i} (held or gone from the bank? "
            "remove it from the problem, or export_raw.py --include-held)"
            for i in p["questions"]
            if i not in raw_ids
        ]
        hub = os.path.join(hub_dir, f"{p['title']}.md")
        synthesis = ""
        if os.path.exists(hub):
            with open(hub, encoding="utf8") as fh:
                synthesis = hub_synthesis(fh.read())
        else:
            faults.append(f"MISSING  {hub_rel(p['title'] + '.md')} (run build_wiki.py)")
        pushed.append(
            {
                "key": p["key"],
                "title": p["title"],
                "summary": p["summary"],
                # In teaching order: the hub's "What sets each one apart" list, then the rest.
                "question_ids": teaching_order(p["questions"], synthesis, id_of_title),
                "see": p["see"],
                "synthesis": synthesis,
            }
        )
    titles = {f"{p['title']}.md" for p in problems}
    for f in sorted(os.listdir(hub_dir)) if os.path.isdir(hub_dir) else []:
        if f.endswith(".md") and f not in titles:
            faults.append(f"STALE  {hub_rel(f)} (not in {PROBLEMS_REL})")
    ungrouped = []
    if problems:
        grouped = {i for p in problems for i in p["questions"]}
        ungrouped = [
            f"UNGROUPED  {os.path.splitext(os.path.basename(path))[0]}"
            for i, path in sorted(notes.items(), key=lambda x: x[1])
            if i in raw_ids and i not in grouped
        ]
    # Hubs whose order is only problems.json's: no "What sets each one apart" list links
    # their questions (listed, never a fault; the duplicate-patterns skill writes one).
    ungrouped += [
        f'UNORDERED  {p["title"]} (no "What sets each one apart" list; problems.json order)'
        for p in pushed
        if len(p["question_ids"]) > 1 and not apart_titles(p["synthesis"])
    ]
    data = {"questions": questions, "problems": pushed}
    cmap, errors = load_capability_map(vault)
    faults += errors
    if cmap is not None:
        data["capability_map"] = {k: cmap[k] for k in ("root", "domains", "relations")}
    catalog, errors = load_entities(vault)
    faults += errors
    if catalog is not None:
        data["entity_catalog"] = {"entities": catalog["entities"]}
    keys = {e["key"] for e in catalog["entities"]} if catalog is not None else None
    links, errors = load_entity_links(vault, keys)
    faults += errors
    if links is not None:
        faults += [
            f"{ENTITY_LINKS_REL} {i}: no raw question (held or gone from the bank? drop its links)"
            for i in links
            if i not in raw_ids
        ]
        data["entity_links"] = [{"question_id": i, "entities": v} for i, v in links.items()]
    relations, errors = load_relations(vault)
    faults += errors
    if relations is not None:
        data["relations"] = relations_payload(relations)
    return data, problems, faults, ungrouped


def write_keys(vault: str, problems: list[dict], keys: dict[str, str]) -> bool:
    """Give the problems of Wiki/problems.json the keys the push assigned; True when the
    file changed. Its other fields (method, updated) are kept."""
    if all(p["key"] == keys.get(p["title"]) for p in problems):
        return False
    path = os.path.join(vault, PROBLEMS_REL)
    with open(path, encoding="utf-8-sig") as fh:
        extra = {k: v for k, v in json.load(fh).items() if k != "problems"}
    write_problems_file(path, [{**p, "key": keys.get(p["title"], p["key"])} for p in problems], extra)
    return True


def write_map_keys(vault: str, keys: dict[str, str]) -> bool:
    """Replace the title refs of Wiki/capability_map.json with the keys the push gave
    (`keys` by title), leaving the rest of the file as it is; True when the file changed."""
    cmap, errors = load_capability_map(vault)
    if cmap is None or errors:
        return False
    by_ref = {t.lower(): k for t, k in keys.items()}
    by_ref.update({k: k for k in keys.values()})
    return replace_capability_map_refs(
        os.path.join(vault, CAPABILITY_MAP_REL),
        lambda r: resolve_problem_ref(by_ref, r) or r,
    )


def describe(report: PushReport) -> list[str]:
    lines = []
    for kind, changes in (("question", report.questions), ("problem", report.problems)):
        for c in changes:
            what = f" ({', '.join(c.fields)})" if c.fields else ""
            lines.append(f"{c.change.upper():8} {kind} {c.title}{what}")
    if report.capability_map in ("added", "changed"):
        lines.append(f"{report.capability_map.upper():8} capability map")
    if report.entity_catalog in ("added", "changed"):
        lines.append(f"{report.entity_catalog.upper():8} entity catalog")
    if report.entity_links_changed:
        lines.append(f"CHANGED  entity links of {report.entity_links_changed} question(s)")
    if report.relations in ("added", "changed"):
        lines.append(f"{report.relations.upper():8} relations")
    lines += [
        f"STALE RELATIONS {k} (stored relations still name it; push with {RELATIONS_REL})"
        for k in report.relations_stale
    ]
    lines += [f"UNMAPPED  {t} (place it in {CAPABILITY_MAP_REL})" for t in report.unmapped]
    lines += [
        f"STALE MAP {k} (the stored map still places it; push with {CAPABILITY_MAP_REL})"
        for k in report.map_stale
    ]
    return lines


def summary(report: PushReport) -> str:
    def counts(changes, unchanged):
        by = {k: sum(1 for c in changes if c.change == k) for k in ("added", "changed", "removed")}
        return (
            ", ".join(f"{n} {k}" for k, n in by.items() if n)
            + (", " if any(by.values()) else "")
            + f"{unchanged} unchanged"
        )

    moved = f", {report.moved} moved" if report.moved else ""
    colours = f", {report.colours_assigned} new colour(s)" if report.colours_assigned else ""
    cmap = "" if report.capability_map == "none" else f"; capability map: {report.capability_map}"
    entities = "" if report.entity_catalog == "none" else f"; entity catalog: {report.entity_catalog}"
    links = f"; entity links: {report.entity_links_changed} changed" if report.entity_links_changed else ""
    relations = "" if report.relations == "none" else f"; relations: {report.relations}"
    return (
        f"questions: {counts(report.questions, report.unchanged_questions)}; "
        f"problems: {counts(report.problems, report.unchanged_problems)}{moved}{colours}{cmap}"
        f"{entities}{links}{relations}"
    )


def log_push(vault: str, report: PushReport) -> None:
    with open(os.path.join(vault, "log.md"), "a", encoding="utf8", newline="\n") as fh:
        fh.write(f"\n## [{datetime.date.today().isoformat()}] push | {summary(report)}\n")


def service_for(db) -> FindingsService:
    return FindingsService(
        QuestionRepository(db[collections.EXAMINATION]),
        ProblemRepository(db[collections.PROBLEMS]),
        QuestionFindingsRepository(db[collections.QUESTION_FINDINGS]),
        ProblemColourRepository(db[collections.PROBLEM_COLOURS]),
        CapabilityMapRepository(db[collections.CAPABILITY_MAP]),
        EntityCatalogRepository(db[collections.ENTITY_CATALOG]),
        KnowledgeRelationRepository(db[collections.KNOWLEDGE_RELATIONS]),
    )


async def push(service: FindingsService, vault: str, dry_run: bool) -> int:
    """Read the vault and push it (see the module docstring); the exit status."""
    data, problems, faults, ungrouped = read_vault(vault)
    for line in ungrouped:
        print(line)
    if faults:
        print("\n".join(faults))
        print(f"refused: {len(faults)} problem(s) in the vault, nothing pushed")
        return 1
    try:
        report = await service.push(VaultIteration.model_validate(data), dry_run)
    except FindingInvalid as exc:
        print("\n".join(f"  ! {f}" for f in exc.faults))
        print(f"refused: {len(exc.faults)} fault(s), nothing written")
        return 1
    except TitleTaken as exc:
        print(f"refused: {exc.detail} (a title clashes with a stored one)")
        return 1
    print("\n".join(describe(report)))
    redraw = report.entity_catalog in ("added", "changed") or bool(report.entity_links_changed)
    changed = bool(
        report.questions
        or report.problems
        or report.moved
        or report.capability_map in ("added", "changed")
        or redraw
        or report.relations in ("added", "changed")
    )
    if not dry_run:
        if write_keys(vault, problems, report.keys):
            print(f"KEYS     written into {PROBLEMS_REL}")
        if write_map_keys(vault, report.keys):
            print(f"KEYS     written into {CAPABILITY_MAP_REL}")
        if changed:
            log_push(vault, report)
    print(("DRY RUN: " if dry_run else "") + summary(report))
    if changed and not dry_run:
        # Until raw/ carries the pass, import_raw.py reports the vault as ahead (PUSH) and a
        # vault rebuilt from raw/ starts from the pass before.
        if redraw:
            # The game documents draw their icons from the catalog and links (compose).
            print("next: POST /examination/compose/backfill (the game documents draw icons from the catalog)")
        print("next: uv run python scripts/export_raw.py")
    return 0


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--vault")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    vault = resolve_vault(args.vault)
    async with open_database(args.database_url) as db:
        return await push(service_for(db), vault, args.dry_run)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
