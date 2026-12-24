"""In-memory stand-ins for the PyMongo async collections the API uses, and the base of
the fake model providers.

The collections implement only the operators the code sends, with MongoDB's semantics for
them (including array fields and `a.<n>` index paths). `tests/test_game_mongo.py` runs the
same repository calls against a real MongoDB when one is configured, to keep these honest.
"""

import asyncio
import copy
import re

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from claude_exam.api.core import collections
from claude_exam.api.llm.providers.ica.service import IcaInterrogationService
from claude_exam.api.pipeline.batch import run_simplification_job
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.stores import Stores


async def run_job(
    db, llm, ids, mode="full", only_missing=False, concurrency=1, model="claude-sonnet-5-5", stages=None
):
    """Queue and run a pipeline job over `db`'s collections (fake or real), as the
    backfill does; returns the job as stored (`SimplificationJob`)."""
    jobs = JobRepository.from_db(db)
    job_id = await jobs.create("t", model, len(ids), mode, only_missing)
    await run_simplification_job(
        Stores.from_db(db),
        jobs,
        llm,
        asyncio.Semaphore(1),
        job_id,
        ids,
        model,
        mode,
        only_missing,
        concurrency,
        stages,
    )
    return await jobs.read(job_id)


class OverIca:
    """Mixin for a fake ICA client (one with `chat_model` returning ICA's raw reply): it
    is also an `InterrogationService`, answering through the real ICA adapter, so a test
    exercises the adapter (reply shape, schema fallback) as production does. The
    adapter's memory of refused schemas lives as long as the fake."""

    def _service(self) -> IcaInterrogationService:
        service = self.__dict__.get("_ica_service")
        if service is None:
            service = self.__dict__["_ica_service"] = IcaInterrogationService(self)
        return service

    async def complete(self, request):
        return await self._service().complete(request)

    async def aclose(self) -> None:
        pass


MISSING = object()


def get_path(doc, path):
    for part in path.split("."):
        if isinstance(doc, dict) and part in doc:
            doc = doc[part]
        elif isinstance(doc, list) and part.isdigit() and int(part) < len(doc):
            doc = doc[int(part)]
        else:
            return MISSING
    return doc


def set_path(doc, path, value):
    *parents, last = path.split(".")
    for part in parents:
        doc = doc.setdefault(part, {})
    doc[last] = value


def _values(value):
    """What an operator compares against: an array field matches by any element."""
    if value is MISSING:
        return []
    return value if isinstance(value, list) else [value]


def matches(doc, query):
    for path, cond in query.items():
        if path == "$text":
            continue
        if path == "$or":
            if not any(matches(doc, q) for q in cond):
                return False
            continue
        value = get_path(doc, path)
        if not isinstance(cond, dict):
            if cond is None and value is MISSING:
                continue  # null matches a missing field
            if not (value == cond or cond in _values(value)):
                return False
            continue
        for op, arg in cond.items():
            if op == "$exists":
                if (value is not MISSING) != arg:
                    return False
            elif op == "$gt":
                if value is MISSING or not value > arg:
                    return False
            elif op == "$gte":
                if value is MISSING or not value >= arg:
                    return False
            elif op == "$lt":
                if value is MISSING or not value < arg:
                    return False
            elif op == "$lte":
                if value is MISSING or not value <= arg:
                    return False
            elif op == "$ne":
                if value == arg or arg in _values(value) or (arg is None and value is MISSING):
                    return False
            elif op == "$in":
                # As MongoDB: null in the list matches a missing field.
                if value is MISSING and None in arg:
                    continue
                if not any(v in arg for v in _values(value)):
                    return False
            elif op == "$nin":
                if any(v in arg for v in _values(value)):
                    return False
            elif op == "$size":
                if not isinstance(value, list) or len(value) != arg:
                    return False
            elif op == "$regex":
                flags = re.IGNORECASE if "i" in cond.get("$options", "") else 0
                if not any(isinstance(v, str) and re.search(arg, v, flags) for v in _values(value)):
                    return False
            elif op == "$options":
                continue
            else:
                raise NotImplementedError(op)
    return True


class FakeCursor:
    def __init__(self, docs):
        self.docs = docs
        self.limit_value = None

    def sort(self, *args, **kwargs):
        return self

    def skip(self, n):
        self.docs = self.docs[n:]
        return self

    def limit(self, n):
        self.limit_value = n
        return self

    async def to_list(self):
        return self.docs[: self.limit_value] if self.limit_value else list(self.docs)

    def __aiter__(self):
        async def docs():
            for doc in await self.to_list():
                yield doc

        return docs()


class _SortedCursor(FakeCursor):
    """A cursor whose `sort` applies plain `[(field, direction), ...]` keys; a document
    without the field sorts first ascending, as MongoDB's null."""

    def sort(self, keys, direction=None):
        if isinstance(keys, str):
            keys = [(keys, direction or 1)]
        for field, way in reversed(list(keys)):
            present = [d for d in self.docs if get_path(d, field) is not MISSING]
            absent = [d for d in self.docs if get_path(d, field) is MISSING]
            present.sort(key=lambda d: get_path(d, field), reverse=way == -1)
            self.docs = absent + present if way != -1 else present + absent
        return self


class FakeCollection:
    """`examination` (or any collection the tests read). `$sample` keeps the stored order (and its
    duplicates, as `$sample` may), so tests are deterministic."""

    def __init__(self, docs):
        self.docs = list(docs)
        self.pipelines = []

    async def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        docs = list(self.docs)
        for stage in pipeline:
            if "$match" in stage:
                docs = [d for d in docs if matches(d, stage["$match"])]
            elif "$sample" in stage:
                docs = docs[: stage["$sample"]["size"]]
            elif "$limit" in stage:
                docs = docs[: stage["$limit"]]
        return FakeCursor(docs)

    async def count_documents(self, query):
        return len({str(d["_id"]) for d in self.docs if matches(d, query)})

    async def find_one(self, query, projection=None):
        return next((d for d in self.docs if matches(d, query)), None)

    def find(self, query=None, projection=None):
        return FakeCursor([d for d in self.docs if matches(d, query or {})])

    async def distinct(self, field, query=None):
        return sorted({d[field] for d in self.docs if field in d and matches(d, query or {})})

    async def insert_many(self, docs):
        for doc in docs:
            doc.setdefault("_id", ObjectId())
        self.docs.extend(copy.deepcopy(docs))

        class Result:
            inserted_ids = [doc["_id"] for doc in docs]

        return Result()


class FakeRounds:
    """`game_rounds`; projections are ignored (the code reads what it projects)."""

    def __init__(self):
        self.docs = {}

    async def insert_one(self, doc):
        doc = {"_id": ObjectId(), **copy.deepcopy(doc)}
        self.docs[doc["_id"]] = doc

        class Result:
            inserted_id = doc["_id"]

        return Result()

    async def find_one(self, query, projection=None):
        doc = self.docs.get(query["_id"])
        return copy.deepcopy(doc) if doc and matches(doc, query) else None

    def find(self, query=None, projection=None):
        """Rounds matching `query`, sorted as asked (`_SortedCursor`)."""
        return _SortedCursor([copy.deepcopy(d) for d in self.docs.values() if matches(d, query or {})])

    async def find_one_and_update(self, query, update, projection=None, return_document=False):
        doc = self.docs.get(query["_id"])
        if doc is None or not matches(doc, query):
            return None
        before = copy.deepcopy(doc)
        for path, value in update.get("$set", {}).items():
            set_path(doc, path, value)
        for path, value in update.get("$inc", {}).items():
            set_path(doc, path, get_path(doc, path) + value)
        for path in update.get("$unset", {}):
            *parents, last = path.split(".")
            parent = get_path(doc, ".".join(parents)) if parents else doc
            if isinstance(parent, dict):
                parent.pop(last, None)
        for path, value in update.get("$push", {}).items():
            items = value["$each"] if isinstance(value, dict) and "$each" in value else [value]
            current = get_path(doc, path)
            set_path(doc, path, (current if current is not MISSING else []) + list(items))
        return copy.deepcopy(doc) if return_document else before


class FakeStore:
    """A writable collection (the findings' `problems` and `question_findings`): finds,
    upserts with `$set` / `$setOnInsert`, `update_one` / `update_many` with `$set` and
    `$unset`, and `delete_many`; copies on read, like a real driver. `unique` names fields
    that are unique without case where they hold a string (the `title_unique` indexes):
    a write that would repeat one raises `DuplicateKeyError` and changes nothing."""

    def __init__(self, docs=(), unique=()):
        self.docs = [copy.deepcopy(d) for d in docs]
        self.unique = tuple(unique)
        self.writes = 0

    def _first(self, query):
        return next((d for d in self.docs if matches(d, query)), None)

    def _apply(self, doc, update):
        """`doc` with `update` applied, as a new dict; raises on a unique clash."""
        new = copy.deepcopy(doc)
        for path, value in update.get("$set", {}).items():
            set_path(new, path, copy.deepcopy(value))
        for path in update.get("$unset", {}):
            new.pop(path, None)
        for field in self.unique:
            value = new.get(field)
            if not isinstance(value, str):
                continue
            for other in self.docs:
                if (
                    other is not doc
                    and isinstance(other.get(field), str)
                    and other[field].lower() == value.lower()
                ):
                    raise DuplicateKeyError(f"E11000 duplicate key: {field} {value!r}")
        return new

    def _replace(self, doc, new):
        self.docs[next(i for i, d in enumerate(self.docs) if d is doc)] = new

    async def find_one(self, query, projection=None):
        doc = self._first(query)
        return None if doc is None else copy.deepcopy(doc)

    def find(self, query=None, projection=None):
        return FakeCursor([copy.deepcopy(d) for d in self.docs if matches(d, query or {})])

    async def find_one_and_update(self, query, update, upsert=False, return_document=None):
        doc = self._first(query)
        if doc is None:
            if not upsert:
                return None
            fresh = {"_id": ObjectId(), **{k: v for k, v in query.items() if not isinstance(v, dict)}}
            fresh.update(copy.deepcopy(update.get("$setOnInsert", {})))
            new = self._apply(fresh, update)
            self.docs.append(new)
        else:
            new = self._apply(doc, update)
            self._replace(doc, new)
        self.writes += 1
        return copy.deepcopy(new)

    async def update_one(self, query, update):
        doc = self._first(query)
        if doc is not None:
            self._replace(doc, self._apply(doc, update))
            self.writes += 1

    async def update_many(self, query, update):
        for doc in [d for d in self.docs if matches(d, query)]:
            self._replace(doc, self._apply(doc, update))
            self.writes += 1

    async def delete_many(self, query):
        before = len(self.docs)
        self.docs = [d for d in self.docs if not matches(d, query)]
        self.writes += before != len(self.docs)


class FakeDatabase(dict):
    """The app's database, by collection name (`collections.X`): what a test does not set
    is empty. `DB` is the one the routes of a test use (`conftest.fresh_app_state`)."""

    def __missing__(self, name):
        players = (collections.LEARNED, collections.LEARNED_RESETS)
        self[name] = FakeStore() if name in players else FakeCollection([])
        return self[name]


DB = FakeDatabase()
