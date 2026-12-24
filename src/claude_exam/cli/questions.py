"""Which questions a script works on."""

import sys

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.content.records import matches
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.core import collections
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.knowledge import question_links as ql


def spread(items: list, n: int | None) -> list:
    """`n` of `items`, evenly spaced and in order (all of them without `n`)."""
    if not n or n >= len(items):
        return items
    return [items[i * len(items) // n] for i in range(n)]


async def section_ids(db, args) -> list[str]:
    """The question ids of the chosen section, in the vault's teaching order (a chapter:
    by stage and order)."""
    if args.ids:
        return [i.strip() for i in args.ids.split(",") if i.strip()]
    if args.chapter:
        cursor = (
            db[collections.STORY]
            .find({"scenario": args.chapter})
            .sort([("stage", 1), ("order", 1), ("question_id", 1)])
        )
        return [r["question_id"] async for r in cursor]
    stored = await db[collections.CAPABILITY_MAP].find_one({}) or {}
    domain = next((d for d in stored.get("domains") or [] if d.get("key") == args.domain), None)
    if domain is None:
        sys.exit(f"no domain {args.domain!r} in the capability map")
    keys = [k for c in domain.get("capabilities") or [] for k in c.get("problem_keys") or []]
    hubs = {p["key"]: p async for p in db[collections.PROBLEMS].find({"key": {"$in": keys}})}
    ids = [q for k in keys if k in hubs for q in hubs[k].get("question_ids") or []]
    return list(dict.fromkeys(ids))


async def section_docs(db, args) -> list[dict]:
    """The questions of the chosen section (`section_ids`), of the exam `args.kind` unless
    they are named one by one."""
    docs = []
    for question_id in await section_ids(db, args):
        doc = await db[collections.EXAMINATION].find_one({"_id": object_id_or_none(question_id)})
        if doc is not None and (args.ids or kind_of(doc) == args.kind):
            docs.append(doc)
    return docs


async def load_questions(db, args) -> tuple[list[ql.LinkQuestion], list[str]]:
    """The section's questions with a current case, in teaching order, and the ids
    without one."""
    found, missing = [], []
    hubs: dict[str, list[str]] = {}
    async for p in db[collections.PROBLEMS].find({}):
        for i in p.get("question_ids") or []:
            hubs.setdefault(i, []).append(p["key"])
    for doc in await section_docs(db, args):
        i = str(doc["_id"])
        case = await db[collections.CASE].find_one({"question_id": i})
        if not matches(case, doc):
            missing.append(i)
            continue
        objectives = await db[collections.OBJECTIVES].find_one({"question_id": i}) or {}
        stored = await db[collections.DECOMPOSITION].find_one({"question_id": i})
        found.append(
            ql.LinkQuestion(
                id=i,
                doc=doc,
                case=case,
                hubs=tuple(hubs.get(i, ())),
                objectives=tuple(objectives.get("objectives") or ()),
                difficulty=objectives.get("difficulty") or 0,
                confused={
                    n: d["confused_with"]
                    for n, d in enumerate(objectives.get("distractors") or [])
                    if d and d.get("confused_with")
                },
                decomposition=QuestionDecomposition.model_validate(stored["semantic"])
                if matches(stored, doc) and stored.get("semantic")
                else None,
            )
        )
    return found, missing
