"""The knowledge graph read from MongoDB (`scripts/graph_report.py` `inputs_from`) and
from the vault's export (`knowledge/vault.py`, over what `scripts/export_raw.py` writes)
is the same graph, node for node and edge for edge."""

import importlib.util
import subprocess
import sys
from collections import Counter

import pytest
from bson import ObjectId

from claude_exam.api.catalogs.scenarios import STAGE_KEYS, text_hash
from claude_exam.knowledge import graph as kg
from claude_exam.knowledge import vault as kv
from test_export_raw import ROOT, FakeDb, question
from test_export_raw import script as export_script


def report_script():
    spec = importlib.util.spec_from_file_location("graph_report", ROOT / "scripts" / "graph_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def link(source, target, type_, answer=None, **more) -> dict:
    return {
        "source": source,
        "target": target,
        "type": type_,
        "answer": answer,
        "line": f"line {type_}",
        "why": "w",
        **more,
    }


def database() -> FakeDb:
    q1, q2, q3 = (question(_id=ObjectId()) for _ in range(3))
    q2["pipeline_mode"] = "manual"  # held: in neither graph
    q4 = question(_id=ObjectId())  # edited since its case was written
    ids = [str(q["_id"]) for q in (q1, q2, q3)]
    stage = STAGE_KEYS[0]
    return FakeDb(
        {
            "examination": [q1, q2, q3, q4],
            "question_objectives": [
                {
                    "question_id": ids[0],
                    "objectives": ["agents-loop-control", "agents-subagent-context"],
                    "distractors": [
                        {"confused_with": "agents-subagent-context"},
                        None,
                        {"confused_with": "tools-errors"},
                    ],
                },
                {
                    "question_id": ids[2],
                    "objectives": ["tools-errors", "left-the-catalog"],
                    "distractors": [
                        {"confused_with": "left-the-catalog"},
                        {"confused_with": "agents-loop-control"},
                        None,
                    ],
                },  # b is correct
            ],
            "question_story": [
                {
                    "question_id": qid,
                    "text_hash": text_hash(q),
                    "stage": stage,
                    "scenario": "dev-agents",
                    "order": 1,
                }
                for qid, q in zip(ids, (q1, q2, q3))
            ],
            "game_question": [
                {
                    "question_id": ids[0],
                    "public": {
                        "cast": [{"ref": "c1", "entity": "main-agent"}, {"ref": "c2"}],
                        "actions": [{"ref": "ev1", "entity": "delegate"}],
                    },
                },
            ],
            "question_findings": [{"question_id": ids[0], "tags": ["pattern/near-twin", "subagents"]}],
            "problems": [
                {"key": "h-loop", "title": "Loop", "order": 0, "question_ids": [ids[0]]},
                {"key": "h-errors", "title": "Errors", "order": 1, "question_ids": [ids[2], ids[0]]},
            ],
            "capability_map": [
                {
                    "key": "claude",
                    "root": "Claude",
                    "domains": [
                        {
                            "key": "agents",
                            "title": "Agents",
                            "summary": "",
                            "order": 0,
                            "capabilities": [{"title": "Loops", "problem_keys": ["h-loop", "h-errors"]}],
                        }
                    ],
                    "relations": [],
                }
            ],
            "question_case": [
                {
                    "question_id": str(q["_id"]),
                    "text_hash": text_hash(q),
                    "starts_from": "S",
                    "symptom": "Y",
                    "cause": "C",
                    "fixed": "F",
                    "leaves_open": "",
                    "if_wrong": [{"index": 0, "then": "T"}],
                }
                for q in (q1, q2, q3)
            ]
            + [{"question_id": str(q4["_id"]), "text_hash": "old", "fixed": "OLD"}],
            "question_explainer": [
                {
                    "question_id": ids[0],
                    "text_hash": text_hash(q1),
                    "tests": ["Is it?"],
                    "options": [{"index": 0, "results": [{"passes": False, "result": "no"}]}],
                    "trap": {"index": 0, "shared": "s", "difference": "d"},
                    "rule": "R",
                },
            ],
            "question_links": [
                {
                    "question_id": ids[0],
                    "direction": "out",
                    "round": 1,
                    "asked": [],
                    "links": [
                        link(ids[0], ids[2], "REPAIRS", 0, audit={"verdict": "AGREE", "reason": "r"}),
                        link(ids[0], ids[1], "DEEPENS"),
                        link(ids[0], str(q4["_id"]), "DEEPENS"),
                    ],
                    "dropped": [
                        link(ids[2], ids[0], "LEADS_TO", audit={"verdict": "MODEL_SAYS_NONE", "reason": "no"})
                    ],
                },
            ],
            "campaigns": [
                {
                    "domain": "agents",
                    "kind": "architect",
                    "title": "The Loop",
                    "goal": "G",
                    "opening": "O",
                    "meter": {"name": "M", "levels": ["a", "b"]},
                    "bridges": [],
                    "endings": {"good": "g"},
                    "acts": [
                        {
                            "hub": "h-loop",
                            "title": "One",
                            "intro": "I",
                            "outro": "X",
                            "question_ids": [ids[2], ids[0]],
                        }
                    ],
                    "doors": {
                        ids[0]: [
                            {"target": ids[2], "type": "REPAIRS", "answer": 0, "line": "line REPAIRS"},
                            {"target": ids[2], "type": "NEXT", "answer": None, "line": "On."},
                        ],
                        ids[2]: [{"target": ids[0], "type": "NEXT", "answer": None, "line": "Onwards."}],
                    },
                }
            ],
            "knowledge_relations": [
                {
                    "key": "claude",
                    "hubs": [
                        {
                            "source": "h-loop",
                            "target": "h-errors",
                            "type": "CONTRASTS_WITH",
                            "why": "w",
                            "evidence": [ids[0], ids[2]],
                            "status": "reviewed",
                        }
                    ],
                    "objectives": [
                        {
                            "source": "agents-subagent-context",
                            "target": "agents-loop-control",
                            "type": "REQUIRES",
                            "why": "w",
                            "evidence": [],
                            "status": "proposed",
                        }
                    ],
                }
            ],
        }
    )


def edges(g) -> Counter:
    keep = ("type", "main", "answer", "curated", "status", "link", "line", "audit", "served")
    return Counter((u, v, tuple((k, d.get(k)) for k in keep)) for u, v, d in g.edges(data=True))


def test_the_vault_graph_is_the_mongo_graph(tmp_path):
    db = database()
    export_script().export(db, tmp_path / "raw")
    mongo = kg.build_graph(
        report_script().inputs_from(
            examination=db["examination"].find(),
            stories=db["question_story"].find(),
            game_questions=db["game_question"].find(),
            objectives=db["question_objectives"].find(),
            problems=db["problems"].find(),
            capability_map=db["capability_map"].find_one({"key": "claude"}),
            findings=db["question_findings"].find(),
            relations=db["knowledge_relations"].find_one({"key": "claude"}),
            cases=db["question_case"].find(),
            links=db["question_links"].find(),
            campaigns=db["campaigns"].find(),
        )
    )
    vault = kg.build_graph(kv.graph_inputs(tmp_path))
    assert len(kg.nodes_of(mongo, "q")) == 3  # the held question is in neither
    assert sorted(mongo.nodes(data="kind")) == sorted(vault.nodes(data="kind"))
    assert edges(mongo) == edges(vault)
    differences = report_script().differences
    assert differences(mongo, vault) == ({}, {})
    # `graph_report.py --vault` names what one side lacks.
    vault.remove_node("ent:delegate")
    only_mongo, only_vault = differences(mongo, vault)
    assert {i[0] for i in only_mongo} == {"ent", "FEATURES"} and not only_vault
    vault = kg.build_graph(kv.graph_inputs(tmp_path))
    assert {t for _, _, t in vault.edges(data="type")} >= {
        "POSES",
        "TEACHES",
        "CONFUSED_WITH",
        "FEATURES",
        "HAS_SHAPE",
        "SET_IN",
        "PART_OF",
        "CONTRASTS_WITH",
        "REQUIRES",
        "REPAIRS",
        "NEXT",
    }


def test_question_links_are_exported_with_their_reasons_and_never_count_as_relations(tmp_path):
    db = database()
    export_script().export(db, tmp_path / "raw")
    first, _, third, edited = (str(q["_id"]) for q in db["examination"].docs)
    stored = kv.question_links(tmp_path)
    # Not the ones to a held question or to one edited since its case was written.
    assert sorted(
        (
            (e["source"], e["target"], e["type"], e["answer"], e["audit"], e["served"])
            for e in stored["links"]
        ),
        key=str,
    ) == sorted(
        [
            (first, third, "REPAIRS", "a", "AGREE", True),
            (first, third, "NEXT", None, "", True),
            (third, first, "NEXT", None, "", True),
        ],
        key=str,
    )
    assert [(e["type"], e["audit_reason"]) for e in stored["dropped"]] == [("LEADS_TO", "no")]
    records = kv.records(tmp_path)
    assert records[first]["case"]["if_wrong"] == [{"answer": "a", "then": "T"}]
    assert "case" not in records[edited]
    assert "doors" not in kv.campaigns(tmp_path)[0]
    g = kg.build_graph(kv.graph_inputs(tmp_path))
    assert len(kg.curated_edges(g)) == 2


def test_a_question_is_seen_from_its_links(tmp_path):
    pytest.importorskip("mcp")
    from claude_exam.vault_mcp import graph_view

    db = database()
    export_script().export(db, tmp_path / "raw")
    first, _, third, _ = (str(q["_id"]) for q in db["examination"].docs)
    view = graph_view.question_view(tmp_path, first)
    assert [(x.direction, x.type, x.other, x.answer) for x in view.links] == [
        ("out", "NEXT", third, None),
        ("out", "REPAIRS", third, "a"),
        ("in", "NEXT", third, None),
    ]
    assert [x.audit for x in view.dropped] == ["MODEL_SAYS_NONE"] and view.case["fixed"] == "F"
    assert view.explainer["rule"] == "R" and view.explainer["trap"]["answer"] == "a"
    assert graph_view.question_view(tmp_path, third).explainer == {}  # not written yet
    place = view.campaigns[0]
    assert (place.campaign, place.act, place.position, place.of, place.previous, place.next) == (
        "The Loop",
        "One",
        2,
        2,
        third,
        "",
    )
    assert graph_view.question_view(tmp_path, "no such thing") is None
    summary = graph_view.summary_view(tmp_path)
    assert summary.question_links == {"NEXT": 2, "REPAIRS": 1, "dropped": 1} and summary.campaigns == {
        "The Loop": 2
    }


def test_the_wiki_has_a_page_per_campaign(tmp_path):
    db = database()
    export_script().export(db, tmp_path / "raw")
    (tmp_path / "Questions").mkdir()
    run = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "build_wiki.py"), str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    page = (tmp_path / "Wiki" / "Campaigns" / "The Loop.md").read_text(encoding="utf-8")
    assert "## Act 1: One" in page and "**The mistake shows up in** (after answer a)" in page
    assert "line: Onwards." in page and "**If a:** T" in page and "← Reached from" in page
    assert "[[The Loop]] (agents, architect)" in (tmp_path / "index.md").read_text(encoding="utf-8")
