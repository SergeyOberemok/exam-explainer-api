"""MongoDB access to the vault's findings: the only code that touches `problems`,
`question_findings`, `problem_colours`, `capability_map`, `entity_catalog` and
`knowledge_relations`.

A problem (`problems`, unique `key`, and title where it is a string):

    {
      "_id": ObjectId,
      "key": str,               # stable slug, made from the first title; never changes
      "title": str,             # the hub's page name in the vault
      "order": int,             # position in the vault's Wiki/problems.json
      "summary": str,
      "question_ids": [str],    # examination ids; a question may be in several problems
      "see": [str],             # related vault pages, by name
      "synthesis": str,         # the hub's `## Synthesis` (markdown, without the heading)
      "created_at", "updated_at": datetime,
    }

A question's findings (`question_findings`, one per `question_id`, unique title):

    {
      "question_id": str, "title": str, "tags": [str],
      "entities": [{"ref": str, "name": str, "key": str}],   # cast/event links, optional
      "created_at", "updated_at",
    }

A problem's crate colour (`problem_colours`, unique `key` and `colour`, append-only):

    {"key": str, "colour": int, "created_at": datetime}

The capability map (`capability_map`, one document, unique `key`):

    {
      "key": "claude",
      "root": str,              # the mindmap's root
      "domains": [{
        "key": str, "title": str, "summary": str, "order": int,
        "capabilities": [{"title": str, "problem_keys": [str]}],   # problem keys, placed once
      }],
      "relations": [{"source": str, "target": str, "label": str}],  # domain keys
      "created_at", "updated_at": datetime,
    }

The entity catalog (`entity_catalog`, one document, unique `key`):

    {
      "key": "claude",
      "entities": [{
        "key": str, "name": str, "kind": "claude" | "scene" | "action", "type": str,
        "icons": [str], "aliases": [str], "summary": str,
      }],
      "created_at", "updated_at": datetime,
    }

The curated relations (`knowledge_relations`, one document, unique `key`):

    {
      "key": "claude",
      "hubs": [{"source": str, "target": str, "type": str, "why": str,
                "evidence": [str], "status": "proposed" | "reviewed"}],   # problem keys
      "objectives": [{...the same, objective keys, no evidence}],
      "created_at", "updated_at": datetime,
    }

Only the curated structure is stored: counts, colours, principles (the problems' `see`) and
the questions two problems share are read from `problems` and `problem_colours` when served.
"""

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.core.clock import utc_now
from claude_exam.api.core.repository import RecordRepository, upsert_fields


class QuestionFindingsRepository(RecordRepository):
    """`question_findings`: a question's title and tags from the vault."""

    async def all(self) -> dict[str, dict]:
        """Every record, by question id."""
        return {r["question_id"]: r async for r in self.find()}

    async def links(self, question_id: str) -> list | None:
        """The question's entity links (None when no pass linked it)."""
        record = await self.collection.find_one({"question_id": question_id}, {"entities": 1})
        return (record or {}).get("entities")

    async def set_links(self, question_id: str, links: list[dict]) -> None:
        """Store a question's entity links ([] removes them)."""
        if links:
            await self.upsert(question_id, {"entities": links})
        else:
            await self.collection.update_one({"question_id": question_id}, {"$unset": {"entities": ""}})

    async def clear_titles(self, question_ids: list[str]) -> None:
        """Remove these records' titles (the first step of a push that renames, so titles
        can swap without a unique-index clash); the push then sets the new ones."""
        if question_ids:
            await self.collection.update_many(
                {"question_id": {"$in": question_ids}}, {"$unset": {"title": ""}}
            )


class ProblemRepository:
    """`problems`: the problem groups of the vault."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def all(self) -> list[dict]:
        """Every problem, in the vault's order."""
        docs = [d async for d in self.collection.find({})]
        return sorted(docs, key=lambda d: (d.get("order", 0), d.get("key", "")))

    async def get(self, key: str) -> dict | None:
        return await self.collection.find_one({"key": key})

    async def with_question(self, question_id: str) -> list[dict]:
        """The problems listing `question_id`, in the vault's order."""
        docs = [d async for d in self.collection.find({"question_ids": question_id})]
        return sorted(docs, key=lambda d: (d.get("order", 0), d.get("key", "")))

    async def upsert(self, key: str, fields: dict) -> dict:
        return await self.collection.find_one_and_update(
            {"key": key},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

    async def set_order(self, key: str, order: int) -> None:
        """Move a problem without counting it as changed (`updated_at` is kept)."""
        await self.collection.update_one({"key": key}, {"$set": {"order": order}})

    async def clear_titles(self, keys: list[str]) -> None:
        """Remove these problems' titles before a push renames them (see
        `QuestionFindingsRepository.clear_titles`)."""
        if keys:
            await self.collection.update_many({"key": {"$in": keys}}, {"$unset": {"title": ""}})

    async def delete(self, keys: list[str]) -> None:
        if keys:
            await self.collection.delete_many({"key": {"$in": keys}})


class ProblemColourRepository:
    """`problem_colours`: each problem's crate colour in the game, a slot from 0.

    Append-only: a problem gets the next slot at its first push and keeps it through
    renames and moves in the vault's list (its `order` changes, its colour doesn't). A
    removed problem's entry stays, so its slot is never handed to another problem and a
    problem that comes back gets its colour again."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def all(self) -> dict[str, int]:
        """Every slot given, by problem key."""
        return {
            d["key"]: d["colour"]
            async for d in self.collection.find({})
            if isinstance(d.get("key"), str) and isinstance(d.get("colour"), int)
        }

    @staticmethod
    def plan(keys: list[str], given: dict[str, int]) -> dict[str, int]:
        """The slots `keys` without one would get, in the order given: the next after the
        highest ever given."""
        nxt = max(given.values(), default=-1) + 1
        new: dict[str, int] = {}
        for key in keys:
            if key not in given and key not in new:
                new[key] = nxt
                nxt += 1
        return new

    async def assign(self, keys: list[str]) -> dict[str, int]:
        """Give each of `keys` without a slot the next one; the slots given now."""
        new = self.plan(keys, await self.all())
        for key, colour in new.items():
            await self.collection.find_one_and_update(
                {"key": key},
                {"$setOnInsert": {"colour": colour, "created_at": utc_now()}},
                upsert=True,
            )
        return new


class CapabilityMapRepository:
    """`capability_map`: the vault's capability map, one document."""

    KEY = "claude"
    FIELDS = ("root", "domains", "relations")

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self) -> dict | None:
        return await self.collection.find_one({"key": self.KEY})

    async def replace(self, fields: dict) -> dict:
        """Store the map (`FIELDS`), keeping `created_at`."""
        return await self.collection.find_one_and_update(
            {"key": self.KEY},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )


class EntityCatalogRepository:
    """`entity_catalog`: the vault's entity catalog, one document."""

    KEY = "claude"

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self) -> dict | None:
        return await self.collection.find_one({"key": self.KEY})

    async def replace(self, entities: list[dict]) -> dict:
        """Store the catalog, keeping `created_at`."""
        return await self.collection.find_one_and_update(
            {"key": self.KEY},
            upsert_fields({"entities": entities}, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )


class KnowledgeRelationRepository:
    """`knowledge_relations`: the vault's curated relations between problem hubs and
    between learning objectives, one document."""

    KEY = "claude"
    FIELDS = ("hubs", "objectives")

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self) -> dict | None:
        return await self.collection.find_one({"key": self.KEY})

    async def replace(self, fields: dict) -> dict:
        """Store the relations (`FIELDS`), keeping `created_at`."""
        return await self.collection.find_one_and_update(
            {"key": self.KEY},
            upsert_fields(fields, utc_now()),
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )


class CampaignRepository:
    """`campaigns`: the approved campaign of a capability-map domain in one exam, as
    `scripts/load_campaign.py` stored it: its texts, its path and each question's doors."""

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self, domain: str, kind: str) -> dict | None:
        return await self.collection.find_one({"domain": domain, "kind": kind})


class ThemeRepository:
    """`game_theme`: the theme the game shows (`api/themes`: key, company, intro, chapter
    texts), one document, as `scripts/load_campaign.py` stored it."""

    KEY = "active"

    def __init__(self, collection: AsyncCollection) -> None:
        self.collection = collection

    async def get(self) -> dict | None:
        return await self.collection.find_one({"_id": self.KEY})
