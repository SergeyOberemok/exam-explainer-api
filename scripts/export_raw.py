"""Export the question bank from MongoDB to one JSON file per question.

The files land in the study vault's `raw/` folder (`../claude-exam-questions/raw/`),
from where they are turned into Obsidian cards. Each file carries the question with its
answer key and what the pipeline derived: learning objectives (with the misconception
behind each wrong answer) and the place in the game's story. A record written for an
older text of the question is left out (null). Read-only on the database; a file is
rewritten only when its content changed, so a second run writes nothing.

Usage: uv run python scripts/export_raw.py [DATABASE_URL] [--out DIR] [--section TEXT]
                                           [--source NAME] [--include-held] [--limit N] [--clean]
  --out DIR        target folder (default: ../claude-exam-questions/raw)
  --section TEXT   only questions whose section contains TEXT
  --source NAME    only questions imported from NAME
  --include-held   also export questions held for manual processing
  --limit N        stop after N questions
  --clean          delete files in DIR of questions no longer exported
Without DATABASE_URL the one from the environment or `.env` is used.
"""

import argparse
import json
import sys
from pathlib import Path

from pymongo import MongoClient

from claude_exam.api.config import database_url
from claude_exam.api.game.domain import chapter_of, correct_indices, usable_story
from claude_exam.api.objective_catalog import BY_KEY as OBJECTIVE_BY_KEY
from claude_exam.api.scenario_catalog import (
    BY_KEY as SCENARIO_BY_KEY,
    split_scenario,
    text_hash,
)
from claude_exam.html_clean import clean_plain
from claude_exam.paths import REPO_ROOT
from claude_exam.section_map import folder_for_section

DEFAULT_OUT = REPO_ROOT.parent / "claude-exam-questions" / "raw"


def _text(value: object) -> str:
    return clean_plain(value) if isinstance(value, str) else ""


def _folder(section: str) -> str | None:
    try:
        return folder_for_section(section)
    except KeyError:
        return None


def _objectives(doc: dict, record: dict | None, correct: set[int]) -> dict | None:
    if not isinstance(record, dict) or record.get("text_hash") != text_hash(doc):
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
        distractors.append(
            {
                "answer": chr(ord("a") + i),
                "misconception": _text(item.get("misconception")),
                "confused_with": confused if isinstance(confused, str) else None,
            }
        )
    return {
        "keys": keys,
        "level": record.get("level"),
        "difficulty": record.get("difficulty"),
        "distractors": distractors,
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


def build_export(doc: dict, objectives: dict | None = None, story: dict | None = None) -> dict:
    """One question as the plain dict written to its file: strings and lists only."""
    prompt = doc.get("prompt") or {}
    answers = prompt.get("answers") or []
    feedbacks = prompt.get("feedbacks") or []
    correct = set(correct_indices(doc))
    section = _text(doc.get("section"))
    usable = usable_story(doc, story)
    return {
        "id": str(doc["_id"]),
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
        "story": (
            {"scenario": usable.get("scenario"), "stage": usable.get("stage"), "beat": usable.get("beat") or ""}
            if usable
            else None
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


def export(db, out: Path, *, section: str = "", source: str = "", include_held: bool = False,
           limit: int = 0, clean: bool = False) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    query: dict = {}
    if source:
        query["source"] = source
    if not include_held:
        query["pipeline_mode"] = {"$ne": "manual"}
    objectives = {r["question_id"]: r for r in db["question_objectives"].find()}
    stories = {r["question_id"]: r for r in db["question_story"].find()}

    counts = {"exported": 0, "written": 0, "removed": 0}
    seen: set[str] = set()
    for doc in db["examination"].find(query).sort("_id", 1):
        if section and section.lower() not in str(doc.get("section") or "").lower():
            continue
        if limit and counts["exported"] >= limit:
            break
        qid = str(doc["_id"])
        item = build_export(doc, objectives.get(qid), stories.get(qid))
        seen.add(qid)
        counts["exported"] += 1
        counts["written"] += write_if_changed(out / f"{qid}.json", render(item))

    if clean:
        for path in out.glob("*.json"):
            if path.stem not in seen:
                path.unlink()
                counts["removed"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database_url", nargs="?")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--section", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--include-held", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)

    db = MongoClient(database_url(args.database_url)).get_default_database()
    counts = export(
        db, args.out, section=args.section, source=args.source,
        include_held=args.include_held, limit=args.limit, clean=args.clean,
    )
    print(
        f"{counts['exported']} questions exported to {args.out}: "
        f"{counts['written']} written, {counts['exported'] - counts['written']} unchanged, "
        f"{counts['removed']} removed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
