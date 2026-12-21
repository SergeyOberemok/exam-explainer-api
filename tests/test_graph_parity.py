"""The knowledge graph read from MongoDB (`scripts/graph_report.py` `inputs_from`) and
from the vault's export (`knowledge/vault.py`, over what `scripts/export_raw.py` writes)
is the same graph, node for node and edge for edge."""

import importlib.util
from collections import Counter

from bson import ObjectId
from test_export_raw import ROOT, FakeDb, question
from test_export_raw import script as export_script

from claude_exam.api.scenario_catalog import STAGE_KEYS, text_hash
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import vault as kv


def report_script():
    spec = importlib.util.spec_from_file_location("graph_report", ROOT / "scripts" / "graph_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def database() -> FakeDb:
    q1, q2, q3 = (question(_id=ObjectId()) for _ in range(3))
    q2["pipeline_mode"] = "manual"  # held: in neither graph
    ids = [str(q["_id"]) for q in (q1, q2, q3)]
    stage = STAGE_KEYS[0]
    return FakeDb({
        "examination": [q1, q2, q3],
        "question_objectives": [
            {"question_id": ids[0], "objectives": ["agents-loop-control", "agents-subagent-context"],
             "distractors": [{"confused_with": "agents-subagent-context"}, None, {"confused_with": "tools-errors"}]},
            {"question_id": ids[2], "objectives": ["tools-errors", "left-the-catalog"],
             "distractors": [{"confused_with": "left-the-catalog"}, {"confused_with": "agents-loop-control"}, None]},  # b is correct
        ],
        "question_story": [
            {"question_id": qid, "text_hash": text_hash(q), "stage": stage, "scenario": "dev-agents", "order": 1}
            for qid, q in zip(ids, (q1, q2, q3))
        ],
        "game_question": [
            {"question_id": ids[0], "public": {"cast": [{"ref": "c1", "entity": "main-agent"}, {"ref": "c2"}],
                                               "actions": [{"ref": "ev1", "entity": "delegate"}]}},
        ],
        "question_findings": [{"question_id": ids[0], "tags": ["pattern/near-twin", "subagents"]}],
        "problems": [
            {"key": "h-loop", "title": "Loop", "order": 0, "question_ids": [ids[0]]},
            {"key": "h-errors", "title": "Errors", "order": 1, "question_ids": [ids[2], ids[0]]},
        ],
        "capability_map": [{
            "key": "claude", "root": "Claude",
            "domains": [{"key": "agents", "title": "Agents", "summary": "", "order": 0,
                         "capabilities": [{"title": "Loops", "problem_keys": ["h-loop", "h-errors"]}]}],
            "relations": [],
        }],
        "knowledge_relations": [{
            "key": "claude",
            "hubs": [{"source": "h-loop", "target": "h-errors", "type": "CONTRASTS_WITH", "why": "w",
                      "evidence": [ids[0], ids[2]], "status": "reviewed"}],
            "objectives": [{"source": "agents-subagent-context", "target": "agents-loop-control",
                            "type": "REQUIRES", "why": "w", "evidence": [], "status": "proposed"}],
        }],
    })


def edges(g) -> Counter:
    keep = ("type", "main", "answer", "curated", "status")
    return Counter((u, v, tuple((k, d.get(k)) for k in keep)) for u, v, d in g.edges(data=True))


def test_the_vault_graph_is_the_mongo_graph(tmp_path):
    db = database()
    export_script().export(db, tmp_path / "raw")
    mongo = kg.build_graph(report_script().inputs_from(
        examination=db["examination"].find(),
        stories=db["question_story"].find(),
        game_questions=db["game_question"].find(),
        objectives=db["question_objectives"].find(),
        problems=db["problems"].find(),
        capability_map=db["capability_map"].find_one({"key": "claude"}),
        findings=db["question_findings"].find(),
        relations=db["knowledge_relations"].find_one({"key": "claude"}),
    ))
    vault = kg.build_graph(kv.graph_inputs(tmp_path))
    assert len(kg.nodes_of(mongo, "q")) == 2  # the held question is in neither
    assert sorted(mongo.nodes(data="kind")) == sorted(vault.nodes(data="kind"))
    assert edges(mongo) == edges(vault)
    assert {t for _, _, t in vault.edges(data="type")} >= {
        "POSES", "TEACHES", "CONFUSED_WITH", "FEATURES", "HAS_SHAPE", "SET_IN", "PART_OF",
        "CONTRASTS_WITH", "REQUIRES",
    }
