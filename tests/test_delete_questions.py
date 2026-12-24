"""scripts/delete_questions.py: deletes whole sources with their records, nothing else."""

import importlib.util
from pathlib import Path

import pytest
from bson import ObjectId

from claude_exam.api.core import collections

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("delete_questions", ROOT / "scripts" / "delete_questions.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _matches(doc, query):
    for field, want in query.items():
        have = doc.get(field)
        if isinstance(want, dict) and "$in" in want:
            if have not in want["$in"]:
                return False
        elif have != want:
            return False
    return True


class Coll:
    def __init__(self, docs=()):
        self.docs = list(docs)

    def find(self, query, projection=None):
        return [d for d in self.docs if _matches(d, query)]

    def count_documents(self, query):
        return len(self.find(query))

    def delete_many(self, query):
        self.docs = [d for d in self.docs if not _matches(d, query)]


class DB(dict):
    def __missing__(self, name):
        self[name] = Coll()
        return self[name]


@pytest.fixture
def db():
    old, other = ObjectId(), ObjectId()
    d = DB()
    d[collections.EXAMINATION] = Coll(
        [{"_id": old, "source": "old.json"}, {"_id": other, "source": "new.json"}]
    )
    for name in script.BY_QUESTION:
        d[name] = Coll([{"question_id": str(old)}, {"question_id": str(other)}])
    d[collections.PROBLEMS] = Coll([{"key": "p", "question_ids": [str(old), str(other)]}])
    d.ids = (old, other)
    return d


def test_dry_run_changes_nothing(db):
    lines = []
    assert script.run(db, ["old.json"], yes=False, force=False, out=lines.append) == 0
    assert db[collections.EXAMINATION].count_documents({}) == 2
    assert all(db[n].count_documents({}) == 2 for n in script.BY_QUESTION)
    assert any("would delete: 1 from question_objectives" in line for line in lines)


def test_deletes_the_source_and_its_records_only(db):
    old, other = db.ids
    assert script.run(db, ["old.json"], yes=True, force=False, out=lambda _: None) == 0
    assert [d["_id"] for d in db[collections.EXAMINATION].docs] == [other]
    for name in script.BY_QUESTION:
        assert [d["question_id"] for d in db[name].docs] == [str(other)]
    # the curated hubs are left for the next vault pass
    assert db[collections.PROBLEMS].docs[0]["question_ids"] == [str(old), str(other)]


def test_unknown_source_deletes_nothing(db):
    assert script.run(db, ["old.json", "typo.json"], yes=True, force=False, out=lambda _: None) == 1
    assert db[collections.EXAMINATION].count_documents({}) == 2


def test_refuses_while_a_job_runs(db):
    db[collections.JOBS] = Coll([{"status": "running"}])
    assert script.run(db, ["old.json"], yes=True, force=False, out=lambda _: None) == 1
    assert db[collections.EXAMINATION].count_documents({}) == 2
    assert script.run(db, ["old.json"], yes=True, force=True, out=lambda _: None) == 0


def test_parse():
    assert script.parse(["mongodb://x/db", "--source", "a.json", "--source", "a.json", "--yes"]) == (
        "mongodb://x/db",
        ["a.json"],
        {"--yes"},
    )
    for bad in ([], ["--source"], ["--source", "a", "--nope"], ["x", "y", "--source", "a"]):
        with pytest.raises(script.Usage):
            script.parse(bad)
