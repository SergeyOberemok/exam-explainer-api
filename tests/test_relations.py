"""The curated relations (Wiki/relations.json → `knowledge_relations`): the rules, the
push, the vault file (`qlib.relations.load_relations`), the wiki lines and the graph's edges."""

import json

import pytest

from claude_exam.api.findings import rules
from claude_exam.api.findings.errors import FindingInvalid
from claude_exam.api.findings.schemas import KnowledgeRelations
from claude_exam.knowledge import graph as kg
from qlib.relations import load_relations, relations_payload, write_relations_file
from test_findings import A, B, C, Db, iteration

pytestmark = pytest.mark.anyio

GRADING, SUBAGENT = "a-model-grading-its-own-work", "a-subagent-knows-only-what-it-is-given"
HUBS = {GRADING: {A}, SUBAGENT: {B, A}}
OBJS = {"agents-loop-control", "agents-subagent-context", "dev-prompts-context"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def edge(source=GRADING, target=SUBAGENT, type="CONTRASTS_WITH", **over):
    return {"source": source, "target": target, "type": type, "why": "Same symptom, other fix.", **over}


def relations(hubs=(), objectives=()):
    return KnowledgeRelations.model_validate({"hubs": list(hubs), "objectives": list(objectives)})


# ---------- rules ----------


def test_good_relations_have_no_fault():
    good = relations(
        [edge(evidence=[A, B]), edge(type="REQUIRES", status="reviewed")],
        [edge("agents-subagent-context", "agents-loop-control", "REQUIRES")],
    )
    assert rules.relation_faults(good, HUBS, OBJS) == []


@pytest.mark.parametrize(
    "hubs, objectives, fault",
    [
        ([edge(target="nope")], [], "no hub 'nope'"),
        ([edge(target=GRADING)], [], "cannot relate to itself"),
        ([edge(type="EXPLAINS")], [], "the type must be one of"),
        ([edge(why=" ")], [], "no 'why'"),
        ([edge(), edge(GRADING, SUBAGENT)], [], "listed twice"),
        # A symmetric type is one relation whichever way it is written.
        ([edge(), edge(SUBAGENT, GRADING)], [], "listed twice"),
        ([edge(evidence=[C])], [], f"evidence {C} is in neither hub"),
        ([edge(type="REQUIRES"), edge(SUBAGENT, GRADING, "REQUIRES")], [], "REQUIRES form a cycle"),
        ([], [edge("agents-loop-control", "nope", "REQUIRES")], "no objective 'nope'"),
        (
            [],
            [edge("agents-loop-control", "dev-prompts-context", "LEADS_TO")],
            "the type must be one of REQUIRES",
        ),
        (
            [],
            [edge("agents-loop-control", "dev-prompts-context", "REQUIRES", evidence=[A])],
            "carries no evidence",
        ),
        (
            [],
            [
                edge("agents-loop-control", "dev-prompts-context", "REQUIRES"),
                edge("dev-prompts-context", "agents-subagent-context", "REQUIRES"),
                edge("agents-subagent-context", "agents-loop-control", "REQUIRES"),
            ],
            "objective relations REQUIRES form a cycle",
        ),
    ],
)
def test_relation_rules(hubs, objectives, fault):
    faults = rules.relation_faults(relations(hubs, objectives), HUBS, OBJS)
    assert any(fault in f for f in faults), faults


def test_two_types_on_one_pair_are_fine():
    both = relations([edge(), edge(type="LEADS_TO")])
    assert rules.relation_faults(both, HUBS, OBJS) == []


# ---------- the push ----------


def with_relations(rel):
    it = iteration()
    it.relations = rel
    return it


async def test_a_push_stores_the_relations_whole_and_a_second_one_leaves_them():
    db = Db()
    service = db.service()
    rel = relations(
        [edge(evidence=[A])], [edge("agents-subagent-context", "agents-loop-control", "REQUIRES")]
    )
    report = await service.push(with_relations(rel))
    assert report.relations == "added"
    stored = db.relations.docs[0]
    assert stored["key"] == "claude"
    assert stored["hubs"] == [{**edge(evidence=[A]), "status": "proposed"}]
    assert stored["objectives"][0]["type"] == "REQUIRES"
    assert (await service.push(with_relations(rel))).relations == "unchanged"
    assert (await service.push(iteration())).relations == "none"  # none in the pass: left alone
    reviewed = relations([edge(evidence=[A], status="reviewed")])
    assert (await service.push(with_relations(reviewed))).relations == "changed"
    assert (
        db.relations.docs[0]["objectives"] == [] and db.relations.docs[0]["hubs"][0]["status"] == "reviewed"
    )


async def test_a_dry_run_reports_the_relations_and_stores_nothing():
    db = Db()
    report = await db.service().push(with_relations(relations([edge()])), dry_run=True)
    assert report.relations == "added" and db.relations.docs == []


async def test_bad_relations_write_nothing_at_all():
    db = Db()
    with pytest.raises(FindingInvalid) as exc:
        await db.service().push(with_relations(relations([edge(target="nope")])))
    assert any("nope" in f for f in exc.value.faults)
    assert db.problems.docs == [] and db.relations.docs == []


async def test_a_pass_without_relations_lists_stored_ones_naming_a_dropped_hub():
    db = Db()
    service = db.service()
    await service.push(with_relations(relations([edge()])))
    one = iteration()
    one.problems = [p for p in one.problems if p.title != "A model grading its own work"]
    report = await service.push(one)
    assert report.relations_stale == [GRADING]
    # A pass carrying relations must not name the dropped hub.
    one.relations = relations([edge()])
    with pytest.raises(FindingInvalid):
        await service.push(one)


# ---------- the vault file ----------


def write(tmp_path, data):
    (tmp_path / "Wiki").mkdir(exist_ok=True)
    (tmp_path / "Wiki" / "relations.json").write_text(json.dumps(data), encoding="utf8")


def test_the_vault_file_reads_keeps_extra_keys_and_writes_back(tmp_path):
    assert load_relations(str(tmp_path)) == (None, [])
    data = {"updated": "2026-12-21", "hubs": [{**edge(), "note": "from ICA"}], "objectives": []}
    write(tmp_path, data)
    loaded, errors = load_relations(str(tmp_path))
    assert errors == []
    assert loaded["hubs"][0]["status"] == "proposed" and loaded["hubs"][0]["extra"] == {"note": "from ICA"}
    assert relations_payload(loaded) == {
        "hubs": [{**edge(), "evidence": [], "status": "proposed"}],
        "objectives": [],
    }
    KnowledgeRelations.model_validate(relations_payload(loaded))
    write_relations_file(str(tmp_path / "Wiki" / "relations.json"), loaded)
    again, _ = load_relations(str(tmp_path))
    assert again == loaded


@pytest.mark.parametrize(
    "item, fault",
    [
        (edge(source="Not A Key"), "must be keys"),
        (edge(type="EXPLAINS"), "'type' must be one of"),
        (edge(why=""), "no 'why'"),
        (edge(status="accepted"), "'status' must be one of"),
        (edge(evidence="x"), "'evidence' must be a list"),
    ],
)
def test_a_malformed_vault_file_is_refused(tmp_path, item, fault):
    write(tmp_path, {"hubs": [item]})
    loaded, errors = load_relations(str(tmp_path))
    assert loaded is None and any(fault in e for e in errors), errors


# ---------- the graph ----------


def graph(reviewed_only=False):
    return kg.build_graph(
        kg.GraphInputs(
            questions={A: {}, B: {}},
            objectives={
                A: {"objectives": ["agents-loop-control"]},
                B: {"objectives": ["agents-subagent-context"]},
            },
            problems=[
                {"key": GRADING, "title": "Grading", "question_ids": [A], "order": 0},
                {"key": SUBAGENT, "title": "Subagent", "question_ids": [B], "order": 1},
            ],
            relations={
                "hubs": [edge(type="LEADS_TO", status="reviewed"), edge(target="gone")],
                "objectives": [edge("agents-subagent-context", "agents-loop-control", "REQUIRES")],
            },
            reviewed_only=reviewed_only,
        )
    )


def test_the_graph_carries_the_curated_relations():
    g = graph()
    hub = kg.curated_edges(g, "hub")
    # The edge to a hub the graph lacks is left out.
    assert [(u, v, d["type"], d["status"]) for u, v, d in hub] == [
        ("hub:" + GRADING, "hub:" + SUBAGENT, "LEADS_TO", "reviewed")
    ]
    check = kg.dag_check(kg.requires_dag(g, "obj"))
    assert check["tiers"][0] == ["obj:agents-loop-control"] and check["tiers"][1] == [
        "obj:agents-subagent-context"
    ]
    # Only reviewed ones: the proposed objective relation is left out.
    assert len(kg.curated_edges(graph(reviewed_only=True))) == 1


# ---------- proposals ----------

from claude_exam.knowledge import relations as kr  # noqa: E402


def reply(**over):
    item = {
        "type": "CONTRASTS_WITH",
        "why": "Both ignore a rule, but one is a personal file and one loads late.",
        "evidence": [A, B],
        **over,
    }
    return {"relations": [item]}


def test_the_reply_gate():
    a_ids, b_ids = {A}, {B}
    assert kr.hub_reply_errors(reply(), a_ids, b_ids) == []
    assert kr.hub_reply_errors({"relations": [{"type": "NONE"}]}, a_ids, b_ids) == []
    assert kr.hub_reply_errors({"relations": []}, a_ids, b_ids)
    assert "direction" in kr.hub_reply_errors(reply(type="LEADS_TO"), a_ids, b_ids)[0]
    assert kr.hub_reply_errors(reply(type="LEADS_TO", direction="B->A"), a_ids, b_ids) == []
    assert "each hub" in kr.hub_reply_errors(reply(evidence=[A]), a_ids, b_ids)[0]
    assert "not a question shown" in kr.hub_reply_errors(reply(evidence=[A, C]), a_ids, b_ids)[0]
    for letters in (
        "In A the file is personal; in B it loads late.",
        "A's file is personal while the other loads late.",
    ):
        assert '"A" or "B"' in kr.hub_reply_errors(reply(why=letters), a_ids, b_ids)[0]
    # "A" as an article is fine.
    assert (
        kr.hub_reply_errors(
            reply(why="A personal file reaches nobody, while a late rule reaches everyone."), a_ids, b_ids
        )
        == []
    )


def test_reply_edges_and_the_merge():
    one_way = kr.edges_of_reply(reply(type="LEADS_TO", direction="B->A"), "x", "y")
    assert (one_way[0]["source"], one_way[0]["target"], one_way[0]["status"]) == ("y", "x", "proposed")
    sym = kr.edges_of_reply(reply(), "y", "x")
    assert (sym[0]["source"], sym[0]["target"]) == ("x", "y")  # a symmetric edge in key order
    existing = [
        {"source": "x", "target": "y", "type": "REQUIRES", "why": "w", "evidence": [], "status": "reviewed"}
    ]
    proposed = [
        {"source": "y", "target": "x", "type": "REQUIRES", "why": "w", "evidence": []},  # a cycle
        {"source": "x", "target": "y", "type": "REQUIRES", "why": "w", "evidence": []},  # listed
        {"source": "y", "target": "z", "type": "REQUIRES", "why": "w", "evidence": []},
        {"source": "x", "target": "z", "type": "REQUIRES", "why": "w", "evidence": [], "status": "proposed"},
    ]
    merged, dropped = kr.merge(existing, proposed)
    assert [why for _, why in dropped] == ["would close a REQUIRES cycle", "already listed"]
    assert merged[0] is existing[0] and len(merged) == 3
    assert [(e["source"], e["target"]) for e in kr.redundant_requires(merged)] == [("x", "z")]


def test_candidates_need_a_confusion_or_a_shared_objective():
    g = graph()
    assert [(c.a, c.b) for c in kr.hub_candidates(g)] == []  # different main objectives, no confusion
    shared = kg.build_graph(
        kg.GraphInputs(
            questions={A: {}, B: {}},
            objectives={
                A: {"objectives": ["agents-loop-control"]},
                B: {"objectives": ["agents-loop-control"]},
            },
            problems=[{"key": GRADING, "question_ids": [A]}, {"key": SUBAGENT, "question_ids": [B]}],
        )
    )
    [c] = kr.hub_candidates(shared)
    assert (c.a, c.b, c.shared_objectives) == (GRADING, SUBAGENT, ["agents-loop-control"])


# ---------- the graph read from the vault (MCP `graph` tool) ----------


def make_vault(tmp_path):
    from pathlib import Path

    v = Path(tmp_path)
    (v / "raw").mkdir()
    (v / "Wiki").mkdir()
    for qid, obj, chapter in (
        (A, "agents-loop-control", "support"),
        (B, "agents-subagent-context", "research"),
    ):
        (v / "raw" / f"{qid}.json").write_text(
            json.dumps(
                {
                    "id": qid,
                    "scenario": {"key": chapter},
                    "story": {"stage": "build"},
                    "answers": [{"letter": "a"}, {"letter": "b"}],
                    "objectives": {
                        "keys": [{"key": obj, "title": obj.title()}],
                        "distractors": [
                            {"answer": "b", "confused_with": "agents-subagent-context" if qid == A else ""}
                        ],
                    },
                    "tags": [],
                    "game": None,
                }
            ),
            encoding="utf8",
        )
    (v / "Wiki" / "problems.json").write_text(
        json.dumps(
            {
                "problems": [
                    {"key": GRADING, "title": "Grading", "questions": [A]},
                    {"key": SUBAGENT, "title": "Subagent", "questions": [B]},
                ]
            }
        ),
        encoding="utf8",
    )
    (v / "Wiki" / "relations.json").write_text(
        json.dumps(
            {
                "unrelated": ["x|y"],
                "hubs": [edge(type="LEADS_TO", evidence=[A, B])],
                "objectives": [edge("agents-subagent-context", "agents-loop-control", "REQUIRES")],
            }
        ),
        encoding="utf8",
    )
    return v


def test_the_graph_tool_reads_the_vault(tmp_path):
    from claude_exam.vault_mcp import graph_view as gv

    v = make_vault(tmp_path)
    hub = gv.node_view(v, "grading")
    assert (hub.kind, hub.key, hub.questions, hub.chapters) == ("hub", GRADING, 1, {"support": 1})
    [rel] = hub.relations
    assert (rel.type, rel.direction, rel.other, rel.evidence) == ("LEADS_TO", "out", SUBAGENT, [A, B])
    # The confusion makes the other hub a neighbour, already related.
    assert [(n.key, n.confusions, n.related) for n in hub.neighbours] == [(SUBAGENT, 1, True)]
    assert hub.tier == 0  # its question's main objective needs nothing first
    obj = gv.node_view(v, "agents-subagent-context")
    assert (obj.kind, obj.tier, obj.relations[0].direction) == ("objective", 1, "out")
    summary = gv.summary_view(v)
    assert summary.relations == {"hub LEADS_TO proposed": 1, "obj REQUIRES proposed": 1}
    assert summary.objective_tiers == [["agents-loop-control"], ["agents-subagent-context"]]
    assert summary.unrelated_pairs == 1 and summary.cycles == []
    # The consistency findings: both edges wait for review; no fault.
    assert [(f.level, f.code) for f in summary.findings] == [("warn", "PROPOSED_LEFT")]
    assert gv.summary_view(v, reviewed_only=True).relations == {}
    with pytest.raises(gv.GraphRefError):
        gv.node_view(v, "nope")


def test_the_route_tool_walks_a_chapter_of_the_vault(tmp_path):
    from claude_exam.vault_mcp import graph_view as gv

    v = make_vault(tmp_path)
    # A third question puts the subagent hub in the support chapter too.
    (v / "raw" / f"{C}.json").write_text(
        json.dumps(
            {
                "id": C,
                "scenario": {"key": "support"},
                "story": {"stage": "design"},
                "answers": [],
                "objectives": {"keys": [{"key": "agents-subagent-context"}]},
                "tags": [],
                "game": None,
            }
        ),
        encoding="utf8",
    )
    problems = json.loads((v / "Wiki" / "problems.json").read_text(encoding="utf8"))
    problems["problems"][1]["questions"].append(C)
    (v / "Wiki" / "problems.json").write_text(json.dumps(problems), encoding="utf8")
    (v / "raw" / "_catalog.json").write_text(
        json.dumps(
            {
                "stages": [{"key": "design"}, {"key": "build"}],
                "scenarios": [
                    {"key": "support", "title": "The Front Desk", "district": "Desk"},
                    {"key": "research", "title": "R"},
                ],
            }
        ),
        encoding="utf8",
    )
    # The game's route: no relation is reviewed and both are tier 0, so the stage orders
    # the walk (design before build).
    route = gv.route_view(v, "the front desk")
    assert (route.chapter, route.title, route.reviewed_only, route.links) == (
        "support",
        "The Front Desk",
        True,
        [],
    )
    assert [(s.key, s.count, s.stage, s.also_in) for s in route.stations] == [
        (SUBAGENT, 1, "design", {"research": 1}),
        (GRADING, 1, "build", {}),
    ]
    # The preview with proposals: grading LEADS_TO subagent puts grading first, and the
    # proposed objective prerequisite tiers the subagent hub.
    preview = gv.route_view(v, "support", reviewed_only=False)
    assert [(s.key, s.tier) for s in preview.stations] == [(GRADING, 0), (SUBAGENT, 1)]
    assert [(x.type, x.status) for x in preview.links] == [("LEADS_TO", "proposed")]
    summary = gv.routes_summary(v)
    assert [(c.chapter, c.stations) for c in summary.chapters] == [("support", 2), ("research", 1)]
    assert summary.thin == ["research"] and summary.hubs_on_no_route == [] and summary.shared_hubs == 1
    # The graph tool places a hub on its routes.
    hub = gv.node_view(v, SUBAGENT, reviewed_only=True)
    assert [(r.chapter, r.position, r.of, r.previous) for r in hub.routes] == [
        ("support", 1, 2, ""),
        ("research", 1, 1, ""),
    ]
    with pytest.raises(gv.GraphRefError):
        gv.route_view(v, "nope")


# ---------- the audit (scripts/audit_relations.py) ----------


def test_a_blind_rejudge_is_compared_with_the_stored_edge():
    stored = {"source": "x", "target": "y", "type": "LEADS_TO"}
    assert kr.rejudge_verdict(stored, []) == "MODEL_SAYS_NONE"
    assert kr.rejudge_verdict(stored, [{"source": "x", "target": "y", "type": "LEADS_TO"}]) == "AGREE"
    assert (
        kr.rejudge_verdict(stored, [{"source": "y", "target": "x", "type": "LEADS_TO"}])
        == "DIRECTION_FLIPPED"
    )
    assert kr.rejudge_verdict(stored, [{"source": "x", "target": "y", "type": "REQUIRES"}]) == "TYPE_DIFFERS"
    # A symmetric type agrees whichever way round the reply names the pair.
    sym = {"source": "x", "target": "y", "type": "CONTRASTS_WITH"}
    assert kr.rejudge_verdict(sym, [{"source": "y", "target": "x", "type": "CONTRASTS_WITH"}]) == "AGREE"
    # One of two relations in the reply is enough.
    two = [
        {"source": "x", "target": "y", "type": "CONTRASTS_WITH"},
        {"source": "x", "target": "y", "type": "LEADS_TO"},
    ]
    assert kr.rejudge_verdict(stored, two) == "AGREE"


def test_the_audit_reply_gates_and_the_direction_probe():
    assert kr.grounding_errors({"supported": "partly", "reason": "Only one question shows the link."}) == []
    assert len(kr.grounding_errors({"supported": "maybe", "reason": "x"})) == 2
    assert kr.needed_errors({"needed": False, "reason": "They share a topic, nothing more."}) == []
    assert kr.needed_errors({"needed": "no", "reason": "They share a topic, nothing more."})
    assert [
        kr.direction_verdict(f, b) for f, b in ((True, False), (True, True), (False, True), (False, False))
    ] == ["AGREE", "BOTH", "REVERSED", "NOT_NEEDED"]
