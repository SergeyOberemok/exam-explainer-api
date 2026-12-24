import importlib.util
import json
from pathlib import Path

from bson import ObjectId

from claude_exam.api.catalogs.scenarios import text_hash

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

    def find(self, query=None, projection=None):
        query = query or {}
        out = []
        for d in self.docs:
            if "source" in query and d.get("source") != query["source"]:
                continue
            if "pipeline_mode" in query and d.get("pipeline_mode") == "manual":
                continue
            out.append(d)
        return Cursor(out)

    def find_one(self, query):
        return next((d for d in self.docs if all(d.get(k) == v for k, v in query.items())), None)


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


def test_objective_records_without_text_hash_are_kept():
    # question_objectives records store no text_hash: they used to be dropped, all of them.
    mod = script()
    doc = question()
    record = {
        "objectives": ["agents-loop-control"],
        "level": "apply",
        "difficulty": 2,
        "tempting": [2],
        "distractors": [{"misconception": "thinks one", "confused_with": "agents-loop-control"}, None, None],
    }
    obj = mod.build_export(doc, record)["objectives"]
    assert obj["keys"][0]["key"] == "agents-loop-control" and obj["tempting"] == ["c"]
    assert obj["distractors"][0]["confused_with_title"]


def game_doc(question_id, held=False):
    common = {"entity_ids": [], "condition_id": "", "source_status": "explicit", "added": False}
    node = {"id": "n1", "type": "start", "label": "Start", "is_question": False, **common}
    ask = {"id": "n2", "type": "decision", "label": "Which?", "is_question": True, **common}
    edge = {
        "source": "n1",
        "target": "n2",
        "type": "next",
        "label": "",
        "source_status": "explicit",
        "added": False,
    }
    return {
        "question_id": question_id,
        "held": held,
        "public": {
            "briefing": [{"role": "context", "text": "A team."}],
            "ask": {"text": "Which?"},
            "tools": [{"index": 0, "label": "Use one"}],
            "map": {"nodes": [node, ask], "edges": [edge]},
        },
        "key": {
            "rule": "Pick two.",
            "answer_requirements": ["needs two"],
            "resolution_flow": {"nodes": [], "edges": []},
            "outcomes": [
                {
                    "index": 0,
                    "verdict": "wrong",
                    "impact": "failure",
                    "consequence": "Breaks.",
                    "beats": [{"kind": "action", "text": "They try one."}],
                    "finding": "f",
                    "next_move": "n",
                },
            ],
        },
    }


def test_game_play_through_is_exported_and_held_is_null():
    mod = script()
    doc = question()
    game = mod.build_export(doc, game=game_doc(str(doc["_id"])))["game"]
    assert game["ask"] == "Which?" and game["rule"] == "Pick two."
    assert game["map_mermaid"].startswith("flowchart TD") and game["resolution_mermaid"] == ""
    assert game["outcomes"][0]["answer"] == "a" and game["outcomes"][0]["label"] == "Use one"
    assert mod.build_export(doc, game=game_doc(str(doc["_id"]), held=True))["game"] is None
    json.dumps(game)


def test_the_cast_and_actions_are_exported_with_their_catalog_entities(tmp_path):
    mod = script()
    doc = {**question(), "text_hash": "h1"}
    qid = str(doc["_id"])
    game = game_doc(qid)
    game["public"]["cast"] = [
        {
            "ref": "e1",
            "name": "PreToolUse Hook",
            "type": "system",
            "aliases": [],
            "icon": "before-tool",
            "entity": "hook-pre-tool-use",
            "scene": True,
        },
        {
            "ref": "e2",
            "name": "Refund",
            "type": "object",
            "aliases": ["refund"],
            "icon": "object",
            "entity": "",
            "scene": False,
        },
    ]
    game["public"]["actions"] = [
        {"ref": "ev1", "name": "spawns", "actor": "e1", "icon": "delegate", "entity": "delegate"}
    ]
    decomposition = {
        "question_id": qid,
        "text_hash": "h1",
        "semantic": {"entities": [{"id": "e1", "description": "Runs before a tool"}]},
    }
    item = mod.build_export(doc, game=game, decomposition=decomposition)["game"]
    assert item["cast"][0] == {
        "ref": "e1",
        "name": "PreToolUse Hook",
        "type": "system",
        "aliases": [],
        "description": "Runs before a tool",
        "scene": True,
        "icon": "before-tool",
        "entity": "hook-pre-tool-use",
    }
    assert item["cast"][1]["description"] == "" and item["cast"][1]["scene"] is False
    assert item["actions"] == [
        {
            "ref": "ev1",
            "name": "spawns",
            "actor": "e1",
            "target": "",
            "icon": "delegate",
            "entity": "delegate",
        }
    ]
    # A decomposition of another text: its ids may name other things, no descriptions.
    stale = {**decomposition, "text_hash": "old"}
    assert mod.build_export(doc, game=game, decomposition=stale)["game"]["cast"][0]["description"] == ""

    # The pushed catalog and links land in raw/ in the vault files' shapes.
    catalog = {
        "key": "claude",
        "entities": [
            {
                "key": "hook-pre-tool-use",
                "name": "PreToolUse hook",
                "kind": "claude",
                "type": "system",
                "icons": ["before-tool"],
                "aliases": [],
            }
        ],
    }
    links = [{"ref": "e1", "name": "PreToolUse Hook", "key": "hook-pre-tool-use"}]
    db = FakeDb(
        examination=[doc],
        entity_catalog=[catalog],
        question_findings=[{"question_id": qid, "entities": links}],
    )
    mod.export(db, tmp_path)
    entities = json.loads((tmp_path / "_entities.json").read_text(encoding="utf-8"))
    assert entities["entities"][0] == {**catalog["entities"][0], "summary": ""}
    assert json.loads((tmp_path / "_entity_links.json").read_text(encoding="utf-8")) == {
        "questions": {qid: links}
    }
    assert mod.export(db, tmp_path)["written"] == 0


def test_clean_with_a_filter_is_refused(tmp_path):
    mod = script()
    import pytest

    with pytest.raises(ValueError):
        mod.export(FakeDb(examination=[question()]), tmp_path, clean=True, source="file.json")
    with pytest.raises(SystemExit):
        mod.main(["mongodb://unused/db", "--clean", "--limit", "3"])


def test_export_skips_held_and_cleans(tmp_path):
    mod = script()
    keep, held = question(), question(pipeline_mode="manual")
    db = FakeDb(examination=[keep, held])
    (tmp_path / "stale.json").write_text("{}", encoding="utf-8")

    counts = mod.export(db, tmp_path, clean=True)
    assert counts == {"exported": 1, "written": 1, "removed": 1}
    assert {p.name for p in tmp_path.glob("*.json")} == {
        "_catalog.json",
        "_problems.json",
        f"{keep['_id']}.json",
    }
    catalog = json.loads((tmp_path / "_catalog.json").read_text(encoding="utf-8"))
    assert catalog["company"] and catalog["scenarios"] and catalog["objectives"]

    assert mod.export(db, tmp_path)["written"] == 0
    assert mod.export(db, tmp_path, include_held=True)["exported"] == 2


def test_findings_of_the_last_push_are_exported(tmp_path):
    mod = script()
    one, other = question(), question()
    qid = str(one["_id"])
    db = FakeDb(
        examination=[one, other],
        question_findings=[{"question_id": qid, "title": "Fresh reviewer", "tags": ["support"]}],
        problems=[
            {
                "key": "second",
                "order": 1,
                "title": "Second",
                "summary": "",
                "question_ids": [qid],
                "see": [],
                "synthesis": "",
            },
            {
                "key": "first",
                "order": 0,
                "title": "First",
                "summary": "S.",
                "question_ids": [qid],
                "see": ["Page"],
                "synthesis": "Why it recurs.",
            },
        ],
    )
    mod.export(db, tmp_path)
    item = json.loads((tmp_path / f"{qid}.json").read_text(encoding="utf-8"))
    assert item["title"] == "Fresh reviewer" and item["tags"] == ["support"]
    assert item["problems"] == [{"key": "first", "title": "First"}, {"key": "second", "title": "Second"}]
    bare = json.loads((tmp_path / f"{other['_id']}.json").read_text(encoding="utf-8"))
    assert bare["title"] is None and bare["tags"] == [] and bare["problems"] == []
    problems = json.loads((tmp_path / "_problems.json").read_text(encoding="utf-8"))["problems"]
    assert [p["key"] for p in problems] == ["first", "second"]
    assert problems[0] == {
        "key": "first",
        "title": "First",
        "summary": "S.",
        "questions": [qid],
        "see": ["Page"],
        "synthesis": "Why it recurs.",
        "colour": -1,
        "hex": "",
    }
    assert not (tmp_path / "_capability_map.json").exists()  # none pushed


def test_colours_and_the_capability_map_are_exported(tmp_path):
    from claude_exam.api.catalogs.palette import hex_of

    mod = script()
    one = question()
    qid = str(one["_id"])
    db = FakeDb(
        examination=[one],
        problems=[
            {"key": "first", "order": 0, "title": "First", "question_ids": [qid]},
            {"key": "second", "order": 1, "title": "Second", "question_ids": [qid]},
        ],
        problem_colours=[{"key": "first", "colour": 7}],
        capability_map=[
            {
                "key": "claude",
                "root": "Claude",
                "domains": [
                    {
                        "key": "tools",
                        "title": "Tool use",
                        "summary": "T.",
                        "order": 1,
                        "capabilities": [{"title": "Errors", "problem_keys": ["second"]}],
                    },
                    {
                        "key": "api",
                        "title": "Messages API",
                        "summary": "",
                        "order": 0,
                        "capabilities": [{"title": "Requests", "problem_keys": ["first"]}],
                    },
                ],
                "relations": [{"source": "api", "target": "tools", "label": "rides on"}],
            }
        ],
    )
    mod.export(db, tmp_path)
    problems = json.loads((tmp_path / "_problems.json").read_text(encoding="utf-8"))["problems"]
    assert [(p["colour"], p["hex"]) for p in problems] == [(7, hex_of(7)), (-1, "")]
    cmap = json.loads((tmp_path / "_capability_map.json").read_text(encoding="utf-8"))
    assert cmap == {
        "root": "Claude",
        "domains": [
            {
                "key": "api",
                "title": "Messages API",
                "summary": "",
                "capabilities": [{"title": "Requests", "problems": ["first"]}],
            },
            {
                "key": "tools",
                "title": "Tool use",
                "summary": "T.",
                "capabilities": [{"title": "Errors", "problems": ["second"]}],
            },
        ],
        "relations": [{"source": "api", "target": "tools", "label": "rides on"}],
    }
    assert mod.export(db, tmp_path)["written"] == 0


def test_angle_brackets_in_stored_text_survive():
    mod = script()
    doc = question()
    doc["prompt"]["question"] = "Is a < b > c, given Promise<Response>?"
    doc["prompt"]["answers"][0] = "Wrap them in <example> tags"
    item = mod.build_export(doc)
    assert item["question"] == "Is a < b > c, given Promise<Response>?"
    assert item["answers"][0]["text"] == "Wrap them in <example> tags"


def test_the_explainer_is_exported_by_letter_only_for_the_text_it_was_written_for():
    mod, doc = script(), question()
    results = [{"passes": False, "result": "No"}]
    record = {
        "text_hash": mod.text_hash(doc),
        "fact": "",
        "tests": ["Does it?"],
        "rule": "When x, do y.",
        "options": [{"index": 0, "results": results}],
        "trap": {"index": 2, "shared": "Both.", "difference": "One."},
        "terms": [],
        "ignore": [],
    }
    item = mod.build_export(doc, explainer=record)["explainer"]
    assert item["options"] == [{"answer": "a", "results": results}] and item["trap"]["answer"] == "c"
    assert "explainer" not in mod.build_export(doc, explainer={**record, "text_hash": "old"})
    assert "explainer" not in mod.build_export(doc)
