"""Export the question bank from MongoDB to one JSON file per question.

The files land in the study vault's `raw/` folder (`VAULT_PATH`, else
`../claude-exam-questions`),
from where they are turned into Obsidian cards. Each file carries the question with its
answer key and what the pipeline derived: learning objectives (with the misconception
behind each wrong answer), the place in the game's story (with its win / fail lines) and
the play-through of the composed game document (briefing, maps as Mermaid, the outcome
and play-out of every answer), and what the vault's last pushed improvement pass found
(`title`, `tags`, `problems`; `scripts/push_findings.py`). A record written for an older text of the question, or a
held game document, is left out (null). `_catalog.json` holds the story and objective
catalogs, `_problems.json` the problem groups (with each hub's synthesis and its crate
colour in the game: the slot and its hex, so the vault's diagrams paint a problem like its
crate), `_capability_map.json` the capability map as Wiki/capability_map.json holds it (when
one was pushed), `_entities.json` and `_entity_links.json` the entity catalog and each
question's links as Wiki/entities.json and Wiki/entity_links.json hold them (when pushed),
`_relations.json` the curated relations as Wiki/relations.json holds them (when pushed),
`_question_links.json` the links between questions with their reason, line and audit (and
those the audit dropped) and `_campaigns.json` the campaigns the game plays (when there are
any). A question with a case (`pipeline/case.py`, its inputs and outputs) carries it as `case`,
one explained in simple words (`pipeline/explainer.py`) carries that as `explainer`.
`game.cast` and `game.actions` are the card's cast and actions with the catalog entity each
was drawn as (`content/entity_catalog.py`): what `link_entities.py` and the search index's
`entity` rows read. Read-only on the database; a file is rewritten only when its content changed,
so a second run writes nothing.

Usage: uv run python scripts/export_raw.py [DATABASE_URL] [--out DIR] [--section TEXT]
                                           [--source NAME] [--include-held] [--limit N] [--clean]
  --out DIR        target folder (default: <vault>/raw; see qlib.default_vault)
  --section TEXT   only questions whose section contains TEXT
  --source NAME    only questions imported from NAME
  --include-held   also export questions held for manual processing
  --limit N        stop after N questions
  --clean          delete files in DIR of questions no longer exported (not with a filter)
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError
from pymongo import MongoClient

from claude_exam.api.catalogs import themes
from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.objectives import BY_KEY as OBJECTIVE_BY_KEY
from claude_exam.api.catalogs.objectives import OBJECTIVES
from claude_exam.api.catalogs.palette import hex_of
from claude_exam.api.catalogs.scenarios import BY_KEY as SCENARIO_BY_KEY
from claude_exam.api.catalogs.scenarios import (
    COMPANY,
    COMPANY_INTRO,
    SCENARIOS,
    STAGES,
    split_scenario,
    text_hash,
)
from claude_exam.api.content.records import chapter_of, usable_story
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
)
from claude_exam.api.findings.schemas import MAP_ROOT
from claude_exam.api.game.schemas import GameFlow
from claude_exam.api.pipeline.steps.flow import mermaid
from claude_exam.api.questions.domain import correct_indices
from claude_exam.knowledge import link_records
from claude_exam.knowledge.campaign import with_texts
from claude_exam.section_map import folder_for_section

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlib

# The catalogs, next to the questions; names starting with "_" are not questions.
CATALOG_FILE = "_catalog.json"
PROBLEMS_FILE = "_problems.json"
CAPABILITY_MAP_FILE = "_capability_map.json"
ENTITIES_FILE = "_entities.json"
ENTITY_LINKS_FILE = "_entity_links.json"
RELATIONS_FILE = "_relations.json"
QUESTION_LINKS_FILE = "_question_links.json"
CAMPAIGNS_FILE = "_campaigns.json"


def _text(value: object) -> str:
    # Stored text is already plain (the import strips HTML), so nothing is stripped here:
    # `<example>` or `Promise<Response>` is part of the question.
    return value.strip() if isinstance(value, str) else ""


def _folder(section: str) -> str | None:
    try:
        return folder_for_section(section)
    except KeyError:
        return None


def _objectives(doc: dict, record: dict | None, correct: set[int]) -> dict | None:
    # Objective records carry no text_hash (questions are never edited); one that does
    # and was written for another text is left out.
    if not isinstance(record, dict):
        return None
    if "text_hash" in record and record["text_hash"] != text_hash(doc):
        return None
    keys = [
        {"key": k, "title": OBJECTIVE_BY_KEY[k].title}
        for k in record.get("objectives") or []
        if k in OBJECTIVE_BY_KEY
    ]
    distractors = []
    for i, item in enumerate(record.get("distractors") or []):
        if i in correct or not isinstance(item, dict):
            continue
        confused = item.get("confused_with")
        confused = confused if isinstance(confused, str) and confused in OBJECTIVE_BY_KEY else None
        distractors.append(
            {
                "answer": chr(ord("a") + i),
                "misconception": _text(item.get("misconception")),
                "confused_with": confused,
                "confused_with_title": OBJECTIVE_BY_KEY[confused].title if confused else None,
            }
        )
    return {
        "keys": keys,
        "level": record.get("level"),
        "difficulty": record.get("difficulty"),
        "tempting": [chr(ord("a") + i) for i in record.get("tempting") or [] if isinstance(i, int)],
        "distractors": distractors,
    }


def _mermaid(flow: object) -> str:
    """A stored flow as a Mermaid `flowchart TD`, "" when it has no nodes or does not read."""
    if not isinstance(flow, dict) or not flow.get("nodes"):
        return ""
    try:
        return mermaid(GameFlow.model_validate(flow))
    except (ValidationError, KeyError):
        return ""


def _strings(value: object) -> list[str]:
    return [_text(v) for v in value or [] if isinstance(v, str)] if isinstance(value, list) else []


def _cast(public: dict, described: dict[str, str]) -> list[dict]:
    """The card's cast with the decomposition's description of each member (`described`,
    by ref) and the catalog entity it was drawn as ("" when none)."""
    return [
        {
            "ref": m.get("ref") or "",
            "name": _text(m.get("name")),
            "type": m.get("type") or "",
            "aliases": _strings(m.get("aliases")),
            "description": _text(described.get(m.get("ref") or "", "")),
            "scene": bool(m.get("scene", True)),
            "icon": m.get("icon") or "",
            "entity": m.get("entity") or "",
        }
        for m in public.get("cast") or []
        if isinstance(m, dict)
    ]


def _actions(public: dict) -> list[dict]:
    return [
        {
            "ref": a.get("ref") or "",
            "name": _text(a.get("name")),
            "actor": a.get("actor") or "",
            "target": a.get("target") or "",
            "icon": a.get("icon") or "",
            "entity": a.get("entity") or "",
        }
        for a in public.get("actions") or []
        if isinstance(a, dict)
    ]


def _described(doc: dict, decomposition: dict | None) -> dict[str, str]:
    """Each decomposition entity's description by id, from a record written for the
    question's text as it is ({} otherwise: its ids may name other things)."""
    if not isinstance(decomposition, dict) or decomposition.get("text_hash") != doc.get("text_hash"):
        return {}
    entities = (decomposition.get("semantic") or {}).get("entities") or []
    return {e["id"]: e.get("description") or "" for e in entities if isinstance(e, dict) and e.get("id")}


def _game(game: dict | None, described: dict[str, str] | None = None) -> dict | None:
    """What the composed game document adds: the play-through. None without one or when held."""
    if not isinstance(game, dict) or game.get("held"):
        return None
    public, key = game.get("public") or {}, game.get("key") or {}
    outcomes = []
    for item in key.get("outcomes") or []:
        if not isinstance(item, dict) or not isinstance(item.get("index"), int):
            continue
        outcomes.append(
            {
                "answer": chr(ord("a") + item["index"]),
                "label": "",
                "verdict": item.get("verdict") or "",
                "impact": item.get("impact") or "",
                "consequence": _text(item.get("consequence")),
                "reason": _text(item.get("reason")),
                "gaps": _strings(item.get("gaps")),
                "beats": [
                    {"kind": b.get("kind") or "", "text": _text(b.get("text"))}
                    for b in item.get("beats") or []
                    if isinstance(b, dict)
                ],
                "finding": _text(item.get("finding")),
                "next_move": _text(item.get("next_move")),
            }
        )
    tools = {t.get("index"): t for t in public.get("tools") or [] if isinstance(t, dict)}
    for o in outcomes:
        tool = tools.get(ord(o["answer"]) - ord("a")) or {}
        o["label"] = _text(tool.get("label"))
        # The steps of the answer, as shown before answering (`option_flows.py`).
        o["steps_mermaid"] = _mermaid(tool.get("steps"))
    return {
        "briefing": [
            {"role": p.get("role") or "", "text": _text(p.get("text"))}
            for p in public.get("briefing") or []
            if isinstance(p, dict)
        ],
        "ask": _text((public.get("ask") or {}).get("text")),
        "map_mermaid": _mermaid(public.get("map")),
        "rule": _text(key.get("rule")),
        # The line that finishes the briefing's analogy part (`analogy_payoff.py`).
        "analogy": _text(key.get("analogy")),
        # The keywords to highlight after answering (no step picks them any more).
        "highlights": _strings(key.get("highlights")),
        "answer_requirements": _strings(key.get("answer_requirements")),
        "resolution_mermaid": _mermaid(key.get("resolution_flow")),
        "outcomes": outcomes,
        "cast": _cast(public, described or {}),
        "actions": _actions(public),
    }


def build_catalog() -> dict:
    """The story and objective catalogs, for the vault's wiki pages (raw/_catalog.json)."""
    return {
        "company": COMPANY,
        "company_intro": COMPANY_INTRO,
        "stages": [{"key": s.key, "title": s.title, "description": s.description} for s in STAGES],
        "scenarios": [
            {"key": s.key, "title": s.title, "district": s.district, "intro": s.intro, "outro": s.outro}
            for s in SCENARIOS
        ],
        "objectives": [
            {"key": o.key, "section": o.section, "title": o.title, "statement": o.statement}
            for o in OBJECTIVES
        ],
    }


def _scenario(doc: dict, story: dict | None) -> dict | None:
    key = chapter_of(doc, story)
    paragraph = split_scenario((doc.get("prompt") or {}).get("question"))[0]
    if not key and not paragraph:
        return None
    defn = SCENARIO_BY_KEY.get(key)
    return {
        "key": key or None,
        "title": defn.title if defn else None,
        "paragraph": _text(paragraph),
    }


def _story(usable: dict | None) -> dict | None:
    if not usable:
        return None
    return {
        "scenario": usable.get("scenario"),
        "stage": usable.get("stage"),
        "order": usable.get("order") if isinstance(usable.get("order"), int) else None,
        "beat": usable.get("beat") or "",
        "win": usable.get("win") or "",
        "fail": usable.get("fail") or "",
    }


def build_problems(problems: list[dict], colours: dict[str, int] | None = None) -> dict:
    """The problem groups as raw/_problems.json holds them: Wiki/problems.json's shape
    (`qlib.load_problems`), with each hub's synthesis and crate colour (`colour`, the slot
    in `problem_colours`, -1 without one; `hex`, its colour in the game, "" without)."""
    colours = colours or {}
    return {
        "problems": [
            {
                "key": p["key"],
                "title": p.get("title", ""),
                "summary": p.get("summary", ""),
                "questions": list(p.get("question_ids") or []),
                "see": list(p.get("see") or []),
                "synthesis": p.get("synthesis", ""),
                "colour": colours.get(p["key"], -1),
                "hex": hex_of(colours.get(p["key"], -1)),
            }
            for p in sorted(problems, key=lambda p: (p.get("order", 0), p["key"]))
        ]
    }


def build_capability_map(doc: dict | None) -> dict | None:
    """The stored capability map in Wiki/capability_map.json's shape
    (`qlib.load_capability_map`), refs by key; None when none was pushed."""
    if not doc:
        return None
    return {
        "root": doc.get("root") or MAP_ROOT,
        "domains": [
            {
                "key": d.get("key", ""),
                "title": d.get("title", ""),
                "summary": d.get("summary", ""),
                "capabilities": [
                    {"title": c.get("title", ""), "problems": list(c.get("problem_keys") or [])}
                    for c in d.get("capabilities") or []
                ],
            }
            for d in sorted(doc.get("domains") or [], key=lambda d: d.get("order", 0))
        ],
        "relations": [
            {"source": r.get("source", ""), "target": r.get("target", ""), "label": r.get("label", "")}
            for r in doc.get("relations") or []
        ],
    }


def build_relations(doc: dict | None) -> dict | None:
    """The stored relations in Wiki/relations.json's shape (`qlib.load_relations`); None
    when none were pushed."""
    if not doc:
        return None
    fields = ("source", "target", "type", "why", "evidence", "status")
    return {
        side: [
            {f: e.get(f, [] if f == "evidence" else "") for f in fields}
            for e in doc.get(side) or []
            if isinstance(e, dict)
        ]
        for side in ("hubs", "objectives")
    }


def build_entity_catalog(doc: dict | None) -> dict | None:
    """The stored entity catalog in Wiki/entities.json's shape (`qlib.load_entities`);
    None when none was pushed."""
    if not doc:
        return None
    fields = ("key", "name", "kind", "type", "icons", "aliases", "summary")
    return {
        "entities": [
            {f: e.get(f, [] if f in ("icons", "aliases") else "") for f in fields}
            for e in doc.get("entities") or []
            if isinstance(e, dict)
        ]
    }


def build_entity_links(findings) -> dict:
    """Every question's pushed entity links in Wiki/entity_links.json's shape
    (`qlib.load_entity_links`)."""
    return {
        "questions": {
            r["question_id"]: [
                {"ref": x.get("ref", ""), "name": x.get("name", ""), "key": x.get("key", "")}
                for x in r["entities"]
            ]
            for r in sorted(findings, key=lambda r: r["question_id"])
            if r.get("entities")
        }
    }


def build_export(
    doc: dict,
    objectives: dict | None = None,
    story: dict | None = None,
    game: dict | None = None,
    findings: dict | None = None,
    problems: list[dict] = (),
    decomposition: dict | None = None,
    case: dict | None = None,
    explainer: dict | None = None,
) -> dict:
    """One question as the plain dict written to its file: strings and lists only.
    `findings` is its `question_findings` record, `problems` the problems listing it,
    `decomposition` its decomposition record (the cast's descriptions), `case` its case
    record and `explainer` its explainer record (each left out, key and all, without one
    written for this text)."""
    prompt = doc.get("prompt") or {}
    answers = prompt.get("answers") or []
    feedbacks = prompt.get("feedbacks") or []
    correct = set(correct_indices(doc))
    section = _text(doc.get("section"))
    usable = usable_story(doc, story)
    return {
        "id": str(doc["_id"]),
        "kind": kind_of(doc),
        "source": doc.get("source"),
        "section": section,
        "assessment_type": doc.get("assessment_type"),
        "folder": _folder(section),
        "scenario": _scenario(doc, story),
        "stem": _text(split_scenario(prompt.get("question"))[1]),
        "question": _text(prompt.get("question")),
        "answers": [
            {
                "letter": chr(ord("a") + i),
                "text": _text(text),
                "feedback": _text(feedbacks[i]) if i < len(feedbacks) else "",
                "correct": i in correct,
            }
            for i, text in enumerate(answers)
        ],
        "correct_response": list(doc.get("correct_response") or []),
        "explanation": _text(prompt.get("explanation")),
        "related_lectures": list(doc.get("related_lectures") or []),
        "objectives": _objectives(doc, objectives, correct),
        "story": _story(usable),
        "game": _game(game, _described(doc, decomposition)),
        "title": (findings or {}).get("title"),
        "tags": list((findings or {}).get("tags") or []),
        "problems": [{"key": p["key"], "title": p.get("title", "")} for p in problems],
        **({"case": link_records.case_of(case)} if case and case.get("text_hash") == text_hash(doc) else {}),
        **(
            {"explainer": link_records.explainer_of(explainer)}
            if explainer and explainer.get("text_hash") == text_hash(doc)
            else {}
        ),
    }


def render(item: dict) -> str:
    return json.dumps(item, ensure_ascii=False, indent=1) + "\n"


def write_if_changed(path: Path, content: str) -> bool:
    """Write `content` unless the file already holds exactly it; True when written."""
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8", newline="\n")
    return True


def export(
    db,
    out: Path,
    *,
    section: str = "",
    source: str = "",
    include_held: bool = False,
    limit: int = 0,
    clean: bool = False,
) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    query: dict = {}
    if source:
        query["source"] = source
    if not include_held:
        query["pipeline_mode"] = {"$ne": "manual"}
    if clean and (section or source or limit):
        raise ValueError("--clean deletes every file not exported, so it cannot be combined with a filter")
    objectives = {r["question_id"]: r for r in db["question_objectives"].find()}
    stories = {r["question_id"]: r for r in db["question_story"].find()}
    games = {r["question_id"]: r for r in db["game_question"].find()}  # held ones: _game drops them
    findings = {r["question_id"]: r for r in db[collections.QUESTION_FINDINGS].find()}
    decompositions = {
        r["question_id"]: r
        for r in db[collections.DECOMPOSITION].find(
            {}, {"question_id": 1, "text_hash": 1, "semantic.entities": 1}
        )
    }
    cases = {r["question_id"]: r for r in db[collections.CASE].find()}
    explainers = {r["question_id"]: r for r in db[collections.EXPLAINER].find()}
    current: set[str] = set()  # the questions exported with their case
    colours = {
        d["key"]: d["colour"]
        for d in db[collections.PROBLEM_COLOURS].find()
        if isinstance(d.get("key"), str) and isinstance(d.get("colour"), int)
    }
    problems = build_problems(list(db[collections.PROBLEMS].find()), colours)["problems"]
    by_question: dict[str, list[dict]] = {}
    for p in problems:
        for qid in p["questions"]:
            by_question.setdefault(qid, []).append(p)

    counts = {"exported": 0, "written": 0, "removed": 0}
    seen: set[str] = set()
    for doc in db["examination"].find(query).sort("_id", 1):
        if section and section.lower() not in str(doc.get("section") or "").lower():
            continue
        if limit and counts["exported"] >= limit:
            break
        qid = str(doc["_id"])
        item = build_export(
            doc,
            objectives.get(qid),
            stories.get(qid),
            games.get(qid),
            findings.get(qid),
            by_question.get(qid, []),
            decompositions.get(qid),
            cases.get(qid),
            explainers.get(qid),
        )
        if "case" in item:
            current.add(qid)
        seen.add(qid)
        counts["exported"] += 1
        counts["written"] += write_if_changed(out / f"{qid}.json", render(item))
    write_if_changed(out / CATALOG_FILE, render(build_catalog()))
    write_if_changed(out / PROBLEMS_FILE, render({"problems": problems}))
    capability_map = build_capability_map(
        db[collections.CAPABILITY_MAP].find_one({"key": CapabilityMapRepository.KEY})
    )
    if capability_map is not None:
        write_if_changed(out / CAPABILITY_MAP_FILE, render(capability_map))
    entity_catalog = build_entity_catalog(
        db[collections.ENTITY_CATALOG].find_one({"key": EntityCatalogRepository.KEY})
    )
    if entity_catalog is not None:
        write_if_changed(out / ENTITIES_FILE, render(entity_catalog))
        write_if_changed(out / ENTITY_LINKS_FILE, render(build_entity_links(findings.values())))
    relations = build_relations(
        db[collections.KNOWLEDGE_RELATIONS].find_one({"key": KnowledgeRelationRepository.KEY})
    )
    if relations is not None:
        write_if_changed(out / RELATIONS_FILE, render(relations))
    if not (section or source or limit):  # a part of the bank would leave links out
        # The vault tells the built-in theme's story, whichever one the game shows, so that
        # a swap renames no page.
        told = themes.load_theme().campaigns
        campaigns = [
            with_texts(c, told[key].model_dump())
            if (key := themes.campaign_key(c["domain"], c["kind"])) in told
            and {a["hub"] for a in c["acts"]} == set(told[key].acts)
            else c
            for c in db[collections.CAMPAIGNS].find()
        ]
        links = link_records.links_of(db[collections.QUESTION_LINKS].find(), campaigns, current)
        if any(links.values()) or (out / QUESTION_LINKS_FILE).exists():
            write_if_changed(out / QUESTION_LINKS_FILE, render(links))
        if campaigns or (out / CAMPAIGNS_FILE).exists():
            campaigns.sort(key=lambda c: (c["domain"], c["kind"]))
            write_if_changed(
                out / CAMPAIGNS_FILE, render({"campaigns": [link_records.campaign_of(c) for c in campaigns]})
            )

    if clean:
        for path in out.glob("*.json"):
            if path.stem not in seen and not path.name.startswith("_"):
                path.unlink()
                counts["removed"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--section", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--include-held", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    if args.clean and (args.section or args.source or args.limit):
        parser.error("--clean cannot be combined with --section, --source or --limit")

    out = args.out or Path(qlib.default_vault()) / "raw"
    db = MongoClient(database_url(args.database_url)).get_default_database()
    counts = export(
        db,
        out,
        section=args.section,
        source=args.source,
        include_held=args.include_held,
        limit=args.limit,
        clean=args.clean,
    )
    print(
        f"{counts['exported']} questions exported to {out}: "
        f"{counts['written']} written, {counts['exported'] - counts['written']} unchanged, "
        f"{counts['removed']} removed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
