"""`scripts/prune_step_data.py`: removes only what the switched-off steps stored."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import matches

from claude_exam.api import collections

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prune_step_data", ROOT / "scripts" / "prune_step_data.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class Coll:
    """The pymongo calls the script makes."""

    def __init__(self, docs=()):
        self.docs = [copy.deepcopy(d) for d in docs]

    def find(self, query, projection=None):
        found = [copy.deepcopy(d) for d in self.docs if matches(d, query)]
        if projection:
            keep = {k for k, v in projection.items() if v}
            found = [{k: v for k, v in d.items() if k in keep} for d in found]
        return found

    def count_documents(self, query):
        return len(self.find(query))

    def update_many(self, query, update):
        n = 0
        for doc in self.docs:
            if matches(doc, query):
                for field in update["$unset"]:
                    doc.pop(field, None)
                n += 1
        return SimpleNamespace(modified_count=n)


STORY = {
    "question_id": "q1",
    "scenario": "dev-api",
    "stage": "scale",
    "order": 1001,
    "beat": "A line.",
    "win": "W.",
    "fail": "F.",
    "ica": {"model_id": "m"},
    "input_key": "k",
    "beat_ica": {"model_id": "m"},
    "beat_input_key": "bk",
    "frame_input_key": "fk",
}
DECOMPOSITION = {
    "question_id": "q1",
    "semantic": {"entities": []},
    "flow": {"nodes": []},
    "parts": [],
    "option_flows": {},
    "analogy": {},
    "background": {},
    "icons": {"question": "x"},
    "resolution": {},
    "resolution_ica": {},
    "resolution_input_key": "r",
    "playout": {},
    "playout_ica": {},
    "playout_input_key": "p",
    "highlights": {"phrases": ["x"]},
    "highlights_ica": {},
    "highlights_input_key": "h",
}


@pytest.fixture
def db():
    return {
        collections.STORY: Coll([STORY, {"question_id": "q2", "stage": "build", "order": 1}]),
        collections.DECOMPOSITION: Coll([DECOMPOSITION]),
    }


def test_it_removes_only_the_switched_off_steps_fields_and_backs_them_up(db):
    assert script.count(db)[collections.STORY]["win"] == 1
    saved = script.backup(db)
    assert saved[collections.STORY] == [
        {
            k: STORY[k]
            for k in ("question_id", "win", "fail", "ica", "input_key", "beat_ica", "beat_input_key")
        }
    ]
    assert saved[collections.DECOMPOSITION][0]["highlights"] == {"phrases": ["x"]}

    assert script.prune(db) == {collections.STORY: 1, collections.DECOMPOSITION: 1}
    story = db[collections.STORY].docs[0]
    # What places the question (the knowledge graph, filters, story order) and the beat stay.
    assert story == {
        k: STORY[k] for k in ("question_id", "scenario", "stage", "order", "beat", "frame_input_key")
    }
    kept = db[collections.DECOMPOSITION].docs[0]
    assert set(kept) == {
        "question_id",
        "semantic",
        "flow",
        "parts",
        "option_flows",
        "analogy",
        "background",
        "icons",
    }
    assert all(n == 0 for fields in script.count(db).values() for n in fields.values())


def test_it_refuses_while_a_removed_step_is_switched_on():
    assert script.still_on(frozenset({"highlights", "story", "beat", "resolve", "playout"})) == []
    assert script.still_on(frozenset({"highlights"})) == ["beat", "playout", "resolve", "story"]
