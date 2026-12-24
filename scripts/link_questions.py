"""Link the questions of one section to each other with ICA (`knowledge/question_links.py`),
into `question_links`. Needs their cases first (`scripts/write_cases.py`).

Round 1 asks each question where it leads, among its nearest candidates. Rounds 2 and up
ask again, with candidates not shown before, only for the questions that still have no way
in or no way out (`--rounds`). What is unlinked after that is listed, never forced. A call
whose texts did not change is not made again, so a rerun asks only about new or changed
questions. `--audit` has every link judged a second time, by a call that does not see its
type, and stores the verdict on the link; `--settle` then keeps what the audit agrees
with, corrects a type and moves the rest to the record's `dropped`. `--relabel` asks once
more about a pair dropped only because the audit found another relation: the link comes
back with a line written for it, not audited yet. The order for a section: run, --audit,
--settle, then the same three again while --check finds gaps; then --relabel, --audit,
--settle.

Usage: uv run python scripts/link_questions.py [DATABASE_URL]
           (--domain KEY | --chapter KEY | --ids ID,ID,...) [--kind developer]
           [--rounds 3] [--limit N] [--model M] [--concurrency 6] [--force]
           [--dry-run] [--audit] [--settle] [--relabel] [--check] [--out FILE]
  --limit N   round 1 for only the first N questions, as a trial (no later rounds)
  --dry-run   print each question's candidates and the first prompt; ask no ICA model
  --settle    apply the audit verdicts, and keep one of two links that lead both ways;
              asks no model
  --check     only report the stored links; exit 1 on a gap or a contradiction
  --out FILE  write the links as Markdown for a review (holds the answer key)

Candidates need Ollama (`rag/settings.py`). Check `scripts/ica_health.py` first.
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from pymongo import AsyncMongoClient

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.content.records import matches
from claude_exam.api.content.schemas import QuestionDecomposition
from claude_exam.api.core import collections
from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.core.ids import object_id_or_none
from claude_exam.api.llm.ask import ask_validated
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.types import DEFAULT_MODEL, ModelId
from claude_exam.api.pipeline.step_key import step_key
from claude_exam.api.questions.domain import answers_of
from claude_exam.knowledge import question_links as ql
from claude_exam.rag.embed import OllamaEmbedder
from claude_exam.rag.settings import get_rag_settings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from write_cases import section_ids

AUDIT_VERSION = "1"


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("database_url", nargs="?")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--domain")
    which.add_argument("--chapter")
    which.add_argument("--ids")
    p.add_argument("--kind", default="developer")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(get_args(ModelId)))
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--settle", action="store_true")
    p.add_argument("--relabel", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", type=Path)
    return p.parse_args(argv)


async def load_questions(db, args) -> tuple[list[ql.LinkQuestion], list[str]]:
    """The section's questions with a current case, in teaching order, and the ids
    without one."""
    found, missing = [], []
    hubs: dict[str, list[str]] = {}
    async for p in db[collections.PROBLEMS].find({}):
        for i in p.get("question_ids") or []:
            hubs.setdefault(i, []).append(p["key"])
    for i in await section_ids(db, args):
        doc = await db[collections.EXAMINATION].find_one({"_id": object_id_or_none(i)})
        if doc is None or (not args.ids and kind_of(doc) != args.kind):
            continue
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


def embed_all(questions: list[ql.LinkQuestion]) -> ql.Vectors:
    """The vectors of every case text. Embedding is slow on a local machine, so they are
    kept by text in `<vault>/.rag/case_vectors.json` (delete it to embed again), saved
    after each batch so an interrupted run goes on where it was."""
    s = get_rag_settings()
    path = s.index_path.parent / "case_vectors.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    slots = [
        (q.id, slot, step_key(s.embed_model, str(s.embed_dims), text), text)
        for q in questions
        for slot, text in ql.embed_texts(q).items()
    ]
    todo = list({key: text for _, _, key, text in slots if key not in cache}.items())
    embedder = OllamaEmbedder(s.ollama_url, s.embed_model, s.embed_dims, 32, s.embed_timeout)
    try:
        for start in range(0, len(todo), 32):
            batch = todo[start : start + 32]
            vectors = embedder.embed_documents([text for _, text in batch])
            cache.update({key: [round(x, 6) for x in v] for (key, _), v in zip(batch, vectors)})
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps(cache), encoding="utf-8")
            partial.replace(path)
            print(f"embedded {start + len(batch)}/{len(todo)}", flush=True)
    finally:
        embedder.close()
    out: ql.Vectors = {}
    for i, slot, key, _ in slots:
        out.setdefault(i, {})[slot] = cache[key]
    return out


class Linker:
    def __init__(self, db, llm, questions, args) -> None:
        self.db, self.llm, self.args = db[collections.QUESTION_LINKS], llm, args
        self.questions = questions
        self.by_id = {q.id: q for q in questions}
        # The section's questions and those of other sections its replies asked about.
        self.known = dict(self.by_id)
        self.looked_up = set(self.by_id)
        self.bank = db
        self.sem = asyncio.Semaphore(args.concurrency)
        self.asked = self.skipped = self.failed = self.tokens = 0

    async def records(self) -> list[dict]:
        ids = list(self.by_id)
        found = [
            r
            async for r in self.db.find({"question_id": {"$in": ids}}).sort(
                [("round", 1), ("question_id", 1), ("direction", 1)]
            )
        ]
        # A reply from a run over another section is as good as one of this section's.
        others = {i for r in found for i in r["asked"]} - self.looked_up
        if others:
            self.looked_up |= others
            only = argparse.Namespace(
                ids=",".join(sorted(others)), chapter=None, domain=None, kind=self.args.kind
            )
            self.known.update({q.id: q for q in (await load_questions(self.bank, only))[0]})
        return found

    def key(self, q, asked: list[str], direction: str) -> str | None:
        """None when a question it asked about is gone or has no current case."""
        if any(i not in self.known for i in asked):
            return None
        return step_key(ql.CODE_VERSION, *ql.messages(q, [self.known[i] for i in asked], direction))

    def is_current(self, r: dict) -> bool:
        return r["input_key"] == self.key(self.by_id[r["question_id"]], r["asked"], r["direction"])

    async def current(self) -> list[dict]:
        """The stored replies whose texts are unchanged."""
        return [r for r in await self.records() if self.is_current(r)]

    async def edges(self) -> list[dict]:
        """The links inside the section."""
        found = [
            e
            for r in await self.current()
            for e in r["links"]
            if e["source"] in self.by_id and e["target"] in self.by_id
        ]
        return ql.merge([*found, *ql.same_case_links(self.questions)])

    async def ask(self, q, candidates: list[str], direction: str, round_: int) -> None:
        asked = [self.by_id[i] for i in candidates]
        system, user = ql.messages(q, asked, direction)
        async with self.sem:
            try:
                parsed, meta = await ask_validated(
                    self.llm,
                    self.args.model,
                    user,
                    system=system,
                    what="links",
                    validate=lambda p: ql.reply_errors(p, q, asked, direction),
                    max_attempts=4,
                    schema=ql.LinksReply,
                    label=q.id,
                )
            except Exception as exc:  # one question's failure must not lose the others
                self.failed += 1
                print(f"  FAILED {q.id} ({direction}, round {round_}): {str(exc)[:260]}")
                return
        self.asked += 1
        self.tokens += meta.total_tokens
        now = utc_now()
        await self.db.update_one(
            {"question_id": q.id, "direction": direction, "round": round_},
            {
                "$set": {
                    "asked": candidates,
                    "input_key": step_key(ql.CODE_VERSION, system, user),
                    "links": ql.links_of_reply(parsed, q, candidates, direction),
                    "ica": meta.model_dump(),
                    "updated_at": now,
                },
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )

    async def run(self, vectors: ql.Vectors) -> None:
        for round_ in range(1, (1 if self.args.limit else self.args.rounds) + 1):
            records = await self.records()
            if round_ == 1:
                wanted = [(q, "out") for q in self.questions[: self.args.limit]]
            else:
                gaps = ql.gaps(list(self.by_id), await self.edges())
                wanted = [(self.by_id[i], "in") for i in gaps["no_way_in"]]
                wanted += [(self.by_id[i], "out") for i in gaps["no_way_out"]]
                # A small group of its own: ask its members for a way to the rest.
                listed = {q.id for q, _ in wanted}
                wanted += [(self.by_id[i], "out") for i in gaps["cut_off"] if i not in listed]
            calls = []
            for q, direction in wanted:
                stored = [r for r in records if r["question_id"] == q.id and r["direction"] == direction]
                mine = [r for r in stored if self.is_current(r)]
                # A question asked before the links were settled goes on where it was, up
                # to `--rounds` in all, so a rerun does not ask for ever.
                number = ql.next_round(
                    stored,
                    {r["round"] for r in mine},
                    self.by_id,
                    first=round_ == 1,
                    rounds=self.args.rounds,
                    force=self.args.force,
                )
                if number is None:
                    self.skipped += 1
                    continue
                shown = {i for r in mine if r["round"] != number for i in r["asked"]}
                picked = ql.candidates(q, self.questions, vectors, direction=direction, skip=shown)
                if picked:
                    calls.append(self.ask(q, picked, direction, number))
            print(f"round {round_}: {len(wanted)} questions, {len(calls)} calls")
            await asyncio.gather(*calls)

    async def audit(self) -> None:
        """Judge every link of a current reply again, blind; the verdict goes on the link."""

        async def judge(record: dict, n: int, edge: dict) -> None:
            source, target = self.known[edge["source"]], self.known[edge["target"]]
            system, user = ql.audit_messages(source, target)
            key = step_key(AUDIT_VERSION, self.args.model, system, user)
            if not self.args.force and (edge.get("audit") or {}).get("key") == key:
                self.skipped += 1
                return
            async with self.sem:
                try:
                    parsed, meta = await ask_validated(
                        self.llm,
                        self.args.model,
                        user,
                        system=system,
                        what="link audit",
                        validate=ql.audit_errors,
                        label=source.id,
                    )
                except Exception as exc:
                    self.failed += 1
                    print(f"  AUDIT FAILED {source.id} -> {target.id}: {str(exc)[:200]}")
                    return
            self.asked += 1
            self.tokens += meta.total_tokens
            verdict = {
                "verdict": ql.audit_verdict(edge, parsed),
                "holds": parsed["holds"],
                "reason": str(parsed.get("reason") or ""),
                "model": self.args.model,
                "key": key,
            }
            await self.db.update_one({"_id": record["_id"]}, {"$set": {f"links.{n}.audit": verdict}})

        await asyncio.gather(
            *(judge(r, n, e) for r in await self.current() for n, e in enumerate(r["links"]))
        )

    async def settle(self) -> None:
        """Apply the audit's verdicts to the stored links."""
        kept = retyped = dropped = 0
        records = await self.current()

        def settled(e: dict) -> dict | None:
            return ql.settle(e, self.known[e["source"]], self.known[e["target"]])

        after = [s for r in records for e in r["links"] if (s := settled(e))]
        clash = {(x, y) for a, b, _ in ql.contradictions(after) for x, y in ((a, b), (b, a))}
        after = [s for s in after if not (s.get("was") and (s["source"], s["target"]) in clash)]
        backwards = ql.against_order(after, self.by_id)
        for r in records:
            links, gone = [], []
            for e in r["links"]:
                s = settled(e)
                # A corrected type must not lead against the opposite link.
                if s and s.get("was") and (s["source"], s["target"]) in clash:
                    s = None
                # Both directions held: the one along the teaching order stays.
                if s and (s["source"], s["target"], s["type"]) in backwards:
                    s, e = None, {**e, "audit": {**(e.get("audit") or {}), "verdict": "BOTH_WAYS"}}
                (gone if s is None else links).append(e if s is None else s)
                retyped += s is not None and s["type"] != e["type"]
                kept += s is not None and s["type"] == e["type"]
            dropped += len(gone)
            if links != r["links"]:
                await self.db.update_one(
                    {"_id": r["_id"]},
                    {"$set": {"links": links, "dropped": [*(r.get("dropped") or []), *gone]}},
                )
        print(f"kept {kept}, corrected the type of {retyped}, dropped {dropped}")

    async def relabel(self) -> None:
        """Ask again about the pairs dropped for a wrong type (`ql.recoverable`). The new
        link has no audit, so the next --audit and --settle decide on it."""

        async def again(record: dict, n: int) -> None:
            old = record["dropped"][n]
            source, target, holds = self.by_id[old["source"]], self.by_id[old["target"]], ql.held(old)
            system, user = ql.relabel_messages(source, target, holds)
            async with self.sem:
                try:
                    parsed, meta = await ask_validated(
                        self.llm,
                        self.args.model,
                        user,
                        system=system,
                        what="relabel",
                        validate=lambda p: ql.relabel_errors(p, source, target, holds),
                        max_attempts=4,
                        schema=ql.LinksReply,
                        label=source.id,
                    )
                except Exception as exc:  # not marked, so a rerun asks again
                    self.failed += 1
                    print(f"  RELABEL FAILED {source.id} -> {target.id}: {str(exc)[:260]}")
                    return
            self.asked += 1
            self.tokens += meta.total_tokens
            links = [{**e, "was": old["type"]} for e in ql.links_of_reply(parsed, source, [target.id])]
            await self.db.update_one(
                {"_id": record["_id"]},
                {"$set": {f"dropped.{n}.relabelled": True}, "$push": {"links": {"$each": links}}},
            )
            for e in links:
                print(f"  {e['was']} -> {e['type']} {source.id} -> {target.id}: {e['line']}")
            if not links:
                print(f"  {old['type']} -> none {source.id} -> {target.id}")

        found = [
            (r, n)
            for r, n in ql.recoverable(await self.current())
            if {r["dropped"][n]["source"], r["dropped"][n]["target"]} <= set(self.by_id)
        ]
        print(f"{len(found)} dropped links to ask about again")
        await asyncio.gather(*(again(r, n) for r, n in found))


def report(questions, edges, missing) -> bool:
    """Print what the links are worth; True when a gap or contradiction is left."""
    ids = [q.id for q in questions]
    by_id = {q.id: q for q in questions}
    gaps, clash = ql.gaps(ids, edges), ql.contradictions(edges)
    print(
        f"\n{len(ids)} questions, {len(edges)} links: "
        + ", ".join(f"{t} {n}" for t, n in Counter(e["type"] for e in edges).most_common())
    )
    across = sum(not set(by_id[e["source"]].hubs) & set(by_id[e["target"]].hubs) for e in edges)
    print(f"{across} links join different problems")
    for name, found in gaps.items():
        print(f"{name}: {len(found)}")
        for i in found:
            print(f"  {i} {by_id[i].stem[:100]}")
    print(f"contradictions: {len(clash)}")
    for a, b, t in clash:
        print(f"  {a} <-> {b} {t} both ways")
    verdicts = Counter((e.get("audit") or {}).get("verdict") for e in edges if e["type"] != ql.SAME_CASE)
    if set(verdicts) - {None}:
        judged = sum(n for v, n in verdicts.items() if v)
        print(
            f"audit: {verdicts['AGREE']}/{judged} agree; "
            + ", ".join(f"{v} {n}" for v, n in verdicts.items() if v and v != "AGREE")
        )
    if missing:
        print(f"without a current case: {', '.join(missing)}")
    return bool(any(gaps.values()) or clash or missing)


def as_markdown(questions, edges) -> str:
    by_id = {q.id: q for q in questions}
    out = []
    for q in questions:
        out += [f"## {q.stem}", f"`{q.id}` · {', '.join(q.hubs)} · difficulty {q.difficulty}", ""]
        answers = answers_of(q.doc)
        for e in (e for e in edges if e["source"] == q.id):
            verdict = (e.get("audit") or {}).get("verdict")
            after = f" (after {answers[e['answer']][:90]!r})" if e["answer"] is not None else ""
            out += [
                f"- **{e['type']}**{after} → {by_id[e['target']].stem[:160]} `{e['target']}`",
                f"  - line: {e['line']}",
                f"  - why: {e['why']}",
            ]
            if verdict and verdict != "AGREE":
                out.append(f"  - **audit {verdict}**: {e['audit']['reason']}")
        out.append("")
    return "\n".join(out)


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    client = AsyncMongoClient(database_url(args.database_url))
    llm = None
    try:
        db = client.get_default_database()
        questions, missing = await load_questions(db, args)
        print(f"{len(questions)} questions with a case, {len(missing)} without")
        if not questions:
            return 1
        if args.dry_run:
            vectors = await asyncio.to_thread(embed_all, questions)
            by_id = {q.id: q for q in questions}
            for q in questions[: args.limit]:
                print(f"\n{q.id} {q.stem[:110]}")
                for i in ql.candidates(q, questions, vectors):
                    s = ql.signals(q, by_id[i], vectors)
                    print(
                        "   " + " ".join(f"{k[:4]} {v:.2f}" for k, v in s.items()) + f"  {by_id[i].stem[:90]}"
                    )
            q = questions[0]
            asked = [by_id[i] for i in ql.candidates(q, questions, vectors)]
            print("\n--- first prompt ---\n" + "\n\n".join(ql.messages(q, asked)))
            return 0
        if not (args.check or args.settle):
            llm = build_llm(get_settings())
        linker = Linker(db, llm, questions, args)
        if args.settle:
            await linker.settle()
        elif not args.check:
            if args.audit:
                await linker.audit()
            elif args.relabel:
                await linker.relabel()
            else:
                await linker.run(await asyncio.to_thread(embed_all, questions))
            print(
                f"{linker.asked} asked, {linker.skipped} unchanged, {linker.failed} failed, {linker.tokens} tokens"
            )
        edges = await linker.edges()
        open_ends = report(questions, edges, missing)
        if args.out:
            args.out.write_text(as_markdown(questions, edges), encoding="utf-8")
            print(f"wrote {args.out}")
        return 1 if linker.failed or (args.check and open_ends) else 0
    finally:
        if llm is not None:
            await llm.aclose()
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(sys.argv[1:])))
