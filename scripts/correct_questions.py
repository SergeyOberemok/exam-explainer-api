"""Apply reviewed corrections to stored questions in place: same ids, new text.

The bank is otherwise never updated; this is the one path that changes a stored
question's text, for corrections a review decided on (`docs/question_review_*.md`). The
corrections file (`data/question_corrections_*.json`) names each question by id with the
`text_hash` it was reviewed against, and lists edits: `{"field", "old", "new"}` replaces
`old`, which must occur exactly once, or `{"field", "set"}` replaces the whole field.
Fields: `question`, `explanation`, `answers.N`, `feedbacks.N`. The answer key
(`correct_response`) is never changed here.

Everything is checked before anything is written; any fault writes nothing:
- the question exists and still has `old_text_hash`, so a file applies once;
- every edit applies;
- the corrected document still validates as an `ExamQuestion`;
- its new hash is no other question's.

The write is `QuestionRepository.correct_prompt`, conditional on the old hash. When a
hash changes, the file also updates:
- `data/story_seed.json`: the seed item that named the old hash, so the file still
  matches the bank. Loading the seed is not needed for this (`load_story_seed.py` only
  fills questions without a story record unless `--force`). The pipeline
  writes the corrected question's story again (its old record no longer matches);
- the source practice file: the matching item of `public/*.json` gets the corrected
  prompt, checked by mapping it as an import would, so uploading the file again sees
  the corrected question as a duplicate.

The pipeline is not run. Every step written for the old text is outdated (by
`text_hash` or by input key), and `run_pipeline.py` or a backfill writes them again.
Players' learned marks of a question with new text stop counting once it is recomposed
(they were learned on the old text); the script reports how many.

Usage: uv run python scripts/correct_questions.py [DATABASE_URL] [--file F] [--dry-run]
Without DATABASE_URL the one from the environment or `.env` is used. A log of what
changed is written next to the corrections file (`<name>.applied.json`).
"""

import asyncio
import copy
import json
import sys
from pathlib import Path

from pydantic import ValidationError
from pymongo import AsyncMongoClient

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core import collections
from claude_exam.api.core.config import database_url
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.questions.mappers import import_kind, to_documents
from claude_exam.api.questions.normalization import strip_html
from claude_exam.api.questions.schemas import EXAM_QUESTION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "data" / "question_corrections_2026-12.json"
SEED = ROOT / "data" / "story_seed.json"
SOURCES = ROOT / "public"
FIELDS = ("question", "explanation", "answers", "feedbacks")


def _slot(prompt: dict, field: str) -> tuple[str, int | None]:
    name, _, index = field.partition(".")
    if name not in FIELDS or (name in ("answers", "feedbacks")) != bool(index):
        raise ValueError(f"unknown field {field!r}")
    if not index:
        return name, None
    n = int(index)
    if not 0 <= n < len(prompt.get(name) or []):
        raise ValueError(f"{field}: no such entry")
    return name, n


def apply_edits(prompt: dict, edits: list[dict]) -> dict:
    """`prompt` with `edits` applied, as a new dict; `ValueError` names the first edit
    that does not apply."""
    new = copy.deepcopy(prompt)
    for edit in edits:
        name, n = _slot(new, edit.get("field", ""))
        current = new[name] if n is None else new[name][n]
        if "set" in edit:
            value = edit["set"]
        else:
            old = edit.get("old") or ""
            count = current.count(old)
            if count != 1:
                raise ValueError(f"{edit['field']}: the old text occurs {count} times: {old[:60]!r}")
            value = current.replace(old, edit["new"])
        value = strip_html(value)
        if n is None:
            new[name] = value
        else:
            new[name][n] = value
    return new


def plan(items: list[dict], docs: dict[str, dict], hashes: dict[str, str]) -> tuple[list[dict], list[str]]:
    """The changes to write (`{id, old_hash, new_hash, prompt, fields, title}`) and what
    is wrong with the corrections (nothing is written unless that is empty). `docs` are
    the stored questions by id, and `hashes` every stored `text_hash` with its question id."""
    changes, problems, seen = [], [], set()
    for item in items:
        qid = item.get("id", "")
        if qid in seen:
            problems.append(f"{qid}: listed twice")
            continue
        seen.add(qid)
        doc = docs.get(qid)
        if doc is None:
            problems.append(f"{qid}: no such question")
            continue
        if doc.get("text_hash") != item.get("old_text_hash"):
            problems.append(f"{qid}: the stored text is not the reviewed one (already applied?)")
            continue
        try:
            prompt = apply_edits(doc["prompt"], item.get("edits") or [])
        except ValueError as exc:
            problems.append(f"{qid}: {exc}")
            continue
        if len(prompt["answers"]) != len(doc["prompt"]["answers"]):
            problems.append(f"{qid}: the number of answers changed")
            continue
        new_doc = {**doc, "prompt": prompt}
        try:
            EXAM_QUESTION.validate_python(new_doc)
        except ValidationError as exc:
            problems.append(f"{qid}: {exc.errors()[0]['msg']}")
            continue
        new_hash = text_hash(new_doc)
        owner = hashes.get(new_hash)
        if owner is not None and owner != qid:
            problems.append(f"{qid}: the corrected text is the same as question {owner}")
            continue
        fields = sorted(
            {e["field"] for e in item.get("edits") or []},
        )
        changes.append(
            {
                "id": qid,
                "old_hash": doc["text_hash"],
                "new_hash": new_hash,
                "prompt": prompt,
                "fields": fields,
                "title": item.get("title"),
                "source": doc.get("source"),
            }
        )
    return changes, problems


def rewrite_seed(text: str, renamed: dict[str, str]) -> tuple[str, int]:
    """The seed file's text with the items that named an old hash pointing at the new
    one, and how many. The file is laid out by hand, so only the hash strings change."""
    n = 0
    for old, new in renamed.items():
        needle = f'"hash": "{old}"'
        if needle in text:
            text = text.replace(needle, f'"hash": "{new}"')
            n += 1
    if n:
        json.loads(text)  # still valid
    return text, n


def _item_span(text: str, source_id: object) -> tuple[int, int]:
    """Where one item (by its numeric source `id`) sits in a source file's text."""
    decoder = json.JSONDecoder()
    for key in (f'"id":{source_id},', f'"id": {source_id},'):
        at = text.find(key)
        if at < 0:
            continue
        start = text.rfind("{", 0, at)
        while start >= 0:
            try:
                obj, end = decoder.raw_decode(text, start)
            except ValueError:
                start = text.rfind("{", 0, start)
                continue
            if isinstance(obj, dict) and obj.get("id") == source_id:
                return start, end
            start = text.rfind("{", 0, start)
    raise ValueError(f"item {source_id} not found in the file text")


def rewrite_source(text: str, source: str, changes: list[dict]) -> tuple[str, int, list[str]]:
    """The source file's text with the items that hold a changed question given the
    corrected prompt, how many, and problems. An item is matched by the old hash of its
    mapped text, and after the edit it must map to exactly the corrected stored prompt.
    Only those items' text changes (the files keep their own layout)."""
    by_old = {c["old_hash"]: c for c in changes}
    results = json.loads(text).get("results") or []
    kind = import_kind(source)
    docs, _ = to_documents(results, source, kind)
    n, problems, found = 0, [], set()
    for i, doc in enumerate(docs):
        change = by_old.get(doc["text_hash"])
        if change is None:
            continue
        found.add(change["id"])
        item = results[i]
        edited = {**item, "prompt": {**(item.get("prompt") or {}), **change["prompt"]}}
        (mapped,), _ = to_documents([edited], source, kind)
        if mapped["prompt"] != change["prompt"] or mapped["text_hash"] != change["new_hash"]:
            problems.append(f"{source}: item {i} ({change['id']}) does not map to the corrected text")
            continue
        start, end = _item_span(text, item.get("id"))
        text = text[:start] + json.dumps(edited, separators=(",", ":")) + text[end:]
        n += 1
    problems += [f"{source}: no item holds {c['id']}" for c in changes if c["id"] not in found]
    return text, n, problems


def _read(path: Path) -> str:
    with open(path, encoding="utf-8", newline="") as fh:  # keep the file's line endings
        return fh.read()


def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def _dump(path: Path, data: dict) -> None:
    _write(path, json.dumps(data, ensure_ascii=False, indent=1) + "\n")


async def correct(stores: Stores, items: list[dict], dry_run: bool) -> tuple[list[dict], list[str]]:
    ids = [object_id_or_none(i.get("id")) for i in items]
    docs: dict[str, dict] = {}
    async for doc in stores.examination.find({"_id": {"$in": [o for o in ids if o]}}):
        docs[str(doc["_id"])] = doc
    hashes = {}
    async for doc in stores.examination.find({"text_hash": {"$ne": None}}):
        hashes[doc["text_hash"]] = str(doc["_id"])
    changes, problems = plan(items, docs, hashes)
    if problems or dry_run:
        return changes, problems
    lost = []
    for change in changes:
        applied = await stores.examination.correct_prompt(
            object_id_or_none(change["id"]), change["prompt"], change["new_hash"], change["old_hash"]
        )
        if not applied:
            lost.append(f"{change['id']}: changed by someone else meanwhile, not written")
    return changes, lost


async def outdated_marks(db, question_ids: list[str]) -> dict[str, int]:
    """How many players' learned marks the new text of `question_ids` outdates (a mark
    counts only for the text it was learned on, `learned_repository.current_learned`);
    {} when none. Nothing is deleted: the mark counts again if the text comes back."""
    if not question_ids:
        return {}
    marks = (
        await db[collections.LEARNED]
        .find({"question_id": {"$in": list(question_ids)}}, {"player_id": 1})
        .to_list()
    )
    if not marks:
        return {}
    return {"marks": len(marks), "players": len({m["player_id"] for m in marks})}


def _diff(old: dict, change: dict) -> list[str]:
    lines = [
        f"== {change['id']} ({', '.join(change['fields'])})"
        + (f" -> {change['title']}" if change["title"] else "")
    ]
    new = change["prompt"]
    for name in FIELDS:
        a, b = old.get(name), new.get(name)
        pairs = (
            [(name, a, b)]
            if isinstance(a, str)
            else [(f"{name}.{i}", x, y) for i, (x, y) in enumerate(zip(a or [], b or []))]
        )
        for label, x, y in pairs:
            if x != y:
                lines += [f"  {label}", f"    - {x}", f"    + {y}"]
    return lines


async def main() -> int:
    argv = sys.argv[1:]
    dry_run = "--dry-run" in argv
    path = DEFAULT_FILE
    if "--file" in argv:
        path = Path(argv[argv.index("--file") + 1])
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--file")]
    items = json.loads(path.read_text(encoding="utf-8"))["items"]

    mongo: AsyncMongoClient = AsyncMongoClient(database_url(args[0] if args else None))
    try:
        stores = Stores.from_db(mongo.get_default_database())
        olds = {
            str(d["_id"]): d["prompt"]
            async for d in stores.examination.find(
                {"_id": {"$in": [object_id_or_none(i["id"]) for i in items]}}
            )
        }
        changes, problems = await correct(stores, items, dry_run=True)
        if problems:
            print("\n".join(problems))
            print(f"refused: {len(problems)} problem(s), nothing written")
            return 1

        renamed = {c["old_hash"]: c["new_hash"] for c in changes if c["old_hash"] != c["new_hash"]}
        seed, seeded = rewrite_seed(_read(SEED), renamed)
        sources, source_problems = {}, []
        for name in sorted({c["source"] for c in changes if c["old_hash"] in renamed and c["source"]}):
            file = SOURCES / name
            if not file.exists():
                source_problems.append(f"{name}: no such source file")
                continue
            text, n, more = rewrite_source(
                _read(file),
                name,
                [c for c in changes if c["source"] == name and c["old_hash"] in renamed],
            )
            source_problems += more
            sources[file] = (text, n)
        if source_problems:
            print("\n".join(source_problems))
            print("refused: the source files do not take the corrections, nothing written")
            return 1

        for change in changes:
            print("\n".join(_diff(olds[change["id"]], change)))
        print(
            f"\n{'would correct' if dry_run else 'correcting'} {len(changes)} question(s): "
            f"{len(renamed)} with new text (new hash), {len(changes) - len(renamed)} explanation/feedback only; "
            f"seed items repointed {seeded}; source items {sum(n for _, n in sources.values())}"
        )
        outdated = await outdated_marks(
            mongo.get_default_database(), [c["id"] for c in changes if c["old_hash"] in renamed]
        )
        if outdated:
            print(
                f"learned marks outdated: {outdated['marks']} of {outdated['players']} player(s): once the "
                "pipeline recomposes these questions they count as new until answered right again"
            )
        if dry_run:
            return 0

        changes, lost = await correct(stores, items, dry_run=False)
        if lost:
            print("\n".join(lost))
            return 1
        if seeded:
            _write(SEED, seed)
        for file, (text, n) in sources.items():
            if n:
                _write(file, text)
        log = path.with_suffix(".applied.json")
        _dump(
            log,
            {
                "applied": [
                    {k: c[k] for k in ("id", "old_hash", "new_hash", "fields", "title")} for c in changes
                ]
            },
        )
        print(f"written; log {log.resolve().relative_to(ROOT)}")
        if seeded:
            print(f"seed items repointed: {seeded} (do not reload the seed; the pipeline writes their story)")
        print("next: run the pipeline for these ids (scripts/run_pipeline.py ID), then the vault export")
        return 0
    finally:
        await mongo.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
