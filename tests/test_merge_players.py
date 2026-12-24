"""scripts/merge_players.py: one person's old player ids folded into one."""

import copy
import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from claude_exam.api.core import collections
from fakes import MISSING, get_path, matches, set_path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("merge_players", ROOT / "scripts" / "merge_players.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

INTO = "a" * 32
OLD = "b" * 32
OLDER = "c" * 32
T1, T2, T3 = datetime(2026, 12, 11), datetime(2026, 12, 13), datetime(2026, 12, 15)


class Coll:
    """The pymongo calls the script makes, with the unique key a real index would hold."""

    def __init__(self, docs=(), unique=()):
        self.docs = [copy.deepcopy(d) for d in docs]
        self.unique = unique

    def find(self, query, projection=None):
        return [copy.deepcopy(d) for d in self.docs if matches(d, query)]

    def count_documents(self, query):
        return len(self.find(query))

    def delete_many(self, query):
        self.docs = [d for d in self.docs if not matches(d, query)]

    def update_many(self, query, update):
        for doc in self.docs:
            if matches(doc, query):
                for path, value in update["$set"].items():
                    set_path(doc, path, value)

    def update_one(self, query, update, upsert=False):
        doc = next((d for d in self.docs if matches(d, query)), None)
        if doc is None:
            if not upsert:
                return
            doc = {k: v for k, v in query.items() if not isinstance(v, dict)}
            doc.update(update.get("$setOnInsert", {}))
            self.docs.append(doc)
        for path, value in update.get("$set", {}).items():
            set_path(doc, path, value)
        for path, value in update.get("$min", {}).items():
            have = get_path(doc, path)
            set_path(doc, path, value if have is MISSING else min(have, value))
        for path, value in update.get("$max", {}).items():
            have = get_path(doc, path)
            set_path(doc, path, value if have is MISSING else max(have, value))
        keys = [tuple(d.get(k) for k in self.unique) for d in self.docs]
        assert len(keys) == len(set(keys)), "unique index broken"


@pytest.fixture
def db():
    return {
        collections.LEARNED: Coll(
            [
                {"player_id": INTO, "question_id": "q1", "kind": "developer", "learned_at": T3},
                {
                    "player_id": OLD,
                    "question_id": "q1",
                    "kind": "developer",
                    "learned_at": T1,
                    "text_hash": "h1",
                },
                {"player_id": OLD, "question_id": "q2", "kind": "developer", "learned_at": T2},
                {"player_id": OLDER, "question_id": "q3", "kind": "architect", "learned_at": T1},
                {"player_id": "d" * 32, "question_id": "q4", "kind": "architect", "learned_at": T1},
            ],
            unique=("player_id", "question_id"),
        ),
        collections.LEARNED_RESETS: Coll(
            [{"player_id": OLD, "kind": "", "reset_at": T2}], unique=("player_id", "kind")
        ),
        collections.ROUNDS: Coll(
            [{"filters": {"player": OLD}}, {"filters": {"player": OLDER}}, {"filters": {"player": "d" * 32}}]
        ),
    }


def marks(db, player):
    return {d["question_id"]: d for d in db[collections.LEARNED].find({"player_id": player})}


def test_the_report_counts_what_would_move_and_changes_nothing(db):
    before = copy.deepcopy(db[collections.LEARNED].docs)
    report = script.report(db, INTO, [OLD, OLDER])
    assert report["target"] == 1 and report["after"] == 3
    assert report["sources"][OLD] == {"marks": 2, "shared": 1, "resets": 1, "rounds": 1}
    assert report["sources"][OLDER] == {"marks": 1, "shared": 0, "resets": 0, "rounds": 1}
    assert db[collections.LEARNED].docs == before


def test_merge_moves_marks_resets_and_rounds(db):
    script.merge(db, INTO, [OLD, OLDER])
    into = marks(db, INTO)
    assert sorted(into) == ["q1", "q2", "q3"]
    # A question both learned keeps the earliest time and the text it was learned on.
    assert into["q1"]["learned_at"] == T1 and into["q1"]["text_hash"] == "h1"
    assert into["q3"]["kind"] == "architect"
    assert marks(db, OLD) == {} and marks(db, OLDER) == {}
    assert sorted(marks(db, "d" * 32)) == ["q4"]  # not named: left alone
    assert db[collections.LEARNED_RESETS].find({"player_id": INTO})[0]["reset_at"] == T2
    assert db[collections.LEARNED_RESETS].find({"player_id": OLD}) == []
    players = [r["filters"]["player"] for r in db[collections.ROUNDS].docs]
    assert players == [INTO, INTO, "d" * 32]


def test_merge_again_changes_nothing(db):
    script.merge(db, INTO, [OLD, OLDER])
    once = copy.deepcopy([c.docs for c in db.values()])
    script.merge(db, INTO, [OLD, OLDER])
    assert [c.docs for c in db.values()] == once


def test_bad_arguments_are_refused():
    assert script.problems("", []) == ["--into is required", "at least one --from is required"]
    assert script.problems(INTO, [INTO]) == ["--into is one of the --from ids"]
    assert script.problems(INTO, ["short"]) == ["'short' is not a player id"]
    args, into, sources, yes = script.parse(["url", "--into", INTO, "--from", OLD, "--from", OLD, "--yes"])
    assert (args, into, sources, yes) == (["url"], INTO, [OLD], True)
