import importlib.util
import json
from pathlib import Path

from bson import ObjectId

from claude_exam.api.scenario_catalog import text_hash

ROOT = Path(__file__).resolve().parents[1]


def script():
    spec = importlib.util.spec_from_file_location("export_raw", ROOT / "scripts" / "export_raw.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Cursor(list):
    def sort(self, *_):
        return self


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def find(self, query=None):
        query = query or {}
        out = []
        for d in self.docs:
            if "source" in query and d.get("source") != query["source"]:
                continue
            if "pipeline_mode" in query and d.get("pipeline_mode") == "manual":
                continue
            out.append(d)
        return Cursor(out)


class FakeDb(dict):
    def __getitem__(self, name):
        return FakeCollection(self.get(name, []))


def question(**over):
    doc = {
        "_id": ObjectId(),
        "source": "file.json",
        "section": "Domain 4: Prompt Engineering & Structured Output",
        "assessment_type": "multiple-choice",
        "prompt": {
            "question": "Which option is best?",
            "answers": ["one", "two", "three"],
            "feedbacks": ["no", "yes", "no"],
            "explanation": "Because two.",
        },
        "correct_response": ["b"],
        "related_lectures": [],
    }
    doc.update(over)
    return doc


def test_build_export_maps_answers_and_key():
    mod = script()
    doc = question()
    item = mod.build_export(doc)
    assert item["id"] == str(doc["_id"])
    assert [a["correct"] for a in item["answers"]] == [False, True, False]
    assert item["answers"][1] == {"letter": "b", "text": "two", "feedback": "yes", "correct": True}
    assert item["objectives"] is None and item["story"] is None
    json.dumps(item)  # plain data only


def test_stale_records_are_null_and_current_ones_kept():
    mod = script()
    doc = question()
    record = {
        "text_hash": text_hash(doc),
        "objectives": ["agents-loop-control", "unknown-key"],
        "level": "apply",
        "difficulty": 2,
        "distractors": [
            {"misconception": "thinks one", "confused_with": "x"},
            None,
            {"misconception": "thinks three", "confused_with": None},
        ],
    }
    obj = mod.build_export(doc, record)["objectives"]
    assert [k["key"] for k in obj["keys"]] == ["agents-loop-control"]
    assert [d["answer"] for d in obj["distractors"]] == ["a", "c"]
    assert mod.build_export(doc, {**record, "text_hash": "old"})["objectives"] is None


def test_write_if_changed_is_idempotent(tmp_path):
    mod = script()
    path = tmp_path / "x.json"
    assert mod.write_if_changed(path, "a\n") is True
    assert mod.write_if_changed(path, "a\n") is False
    assert mod.write_if_changed(path, "b\n") is True


def test_export_skips_held_and_cleans(tmp_path):
    mod = script()
    keep, held = question(), question(pipeline_mode="manual")
    db = FakeDb(examination=[keep, held])
    (tmp_path / "stale.json").write_text("{}", encoding="utf-8")

    counts = mod.export(db, tmp_path, clean=True)
    assert counts == {"exported": 1, "written": 1, "removed": 1}
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [f"{keep['_id']}.json"]

    assert mod.export(db, tmp_path)["written"] == 0
    assert mod.export(db, tmp_path, include_held=True)["exported"] == 2
