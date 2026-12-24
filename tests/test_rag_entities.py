"""The cards' cast members and actions in the search index: one `entity` row each, from
the raw exports (`raw/<id>.json` `game.cast` / `game.actions`), left out of searches
unless asked for, and grouped by the catalog entity they are drawn as
(`distances --by entity`)."""

import json

import pytest

pytest.importorskip("lancedb")

from rag_fixtures import SUBAGENT, TOKEN, FakeEmbedder, make_vault

from claude_exam.rag import indexer
from claude_exam.rag.chunking import chunk_note
from claude_exam.rag.distances import distances
from claude_exam.rag.notes import in_scope, parse_raw
from claude_exam.rag.search import search, similar
from claude_exam.rag.store import VaultIndex


def member(ref, name, type="actor", entity="", description=""):
    return {
        "ref": ref,
        "name": name,
        "type": type,
        "aliases": [],
        "description": description,
        "scene": True,
        "icon": "agent",
        "entity": entity,
    }


def raw(qid, title, cast, actions=()):
    return {"id": qid, "title": title, "stem": "", "game": {"cast": cast, "actions": list(actions)}}


def write(vault, data):
    (vault / "raw" / f"{data['id']}.json").write_text(json.dumps(data), encoding="utf-8")


def test_only_question_exports_are_in_scope():
    assert in_scope("raw/6b0da10b0812eafe54e025c0.json")
    assert (
        not in_scope("raw/_catalog.json") and not in_scope("raw/x.md") and not in_scope("Wiki/problems.json")
    )


def test_a_raw_export_gives_one_chunk_per_member_without_the_question_title():
    data = raw(
        "q1",
        "A long question title",
        [member("e1", "Report Subagent", description="Writes the report")],
        [{"ref": "ev1", "name": "spawns the reporter", "entity": "delegate"}],
    )
    note = parse_raw("raw/q1.json", json.dumps(data))
    assert (note.kind, note.note_id, note.question_id) == ("entity", "raw/q1.json", "q1")
    chunks = chunk_note(note)
    assert [(c.id, c.section_kind, c.option) for c in chunks] == [
        ("q1#entity#e1", "entity", "e1"),
        ("q1#action#ev1", "action", "ev1"),
    ]
    assert chunks[0].text == "Entity: Report Subagent (actor)\n\nWrites the report"
    assert "question title" not in chunks[0].text and chunks[1].text == "Action: spawns the reporter"
    assert chunk_note(parse_raw("raw/q2.json", "{not json")) == []


@pytest.fixture
def env(tmp_path):
    vault = make_vault(tmp_path / "vault")
    write(
        vault,
        raw(
            SUBAGENT["id"],
            SUBAGENT["title"],
            [
                member("e1", "Coordinator subagent", entity="subagent"),
                member("e2", "Research subagent", entity="subagent"),
                member("e3", "Findings report", "artifact"),
            ],
        ),
    )
    write(
        vault,
        raw(
            TOKEN["id"],
            TOKEN["title"],
            [
                member("e1", "Synthesis subagent"),
                member("e2", "Summary report", "artifact", entity="report"),
                member("e3", "Final report", "artifact", entity="report"),
            ],
        ),
    )
    index = VaultIndex(tmp_path / "index", 64)
    indexer.sync(vault, index, FakeEmbedder())
    return vault, index


def test_entity_rows_are_indexed_but_stay_out_of_searches_unless_asked(env):
    vault, index = env
    rows = index.rows("kind = 'entity'")
    assert len(rows) == 6 and {r["section_kind"] for r in rows} == {"entity"}
    hits = search(index, FakeEmbedder(), "subagent report", mode="text", limit=20)
    assert all(h.kind != "entity" for h in hits)
    asked = search(
        index, FakeEmbedder(), "subagent", mode="text", section_kind="entity", per_note=False, limit=20
    )
    assert asked and all("#entity#" in h.chunk_id for h in asked)
    # A title names the question note, not its raw export as well.
    assert similar(index, SUBAGENT["title"])
    # A member is compared with the other members.
    near = similar(index, f"{TOKEN['id']}#entity#e1", limit=3)
    assert near and all("#entity#" in h.chunk_id for h in near)
    assert near[0].section.endswith("subagent")
    # Unchanged files are skipped on the next sync.
    assert indexer.sync(vault, index, FakeEmbedder()).files_changed == []


def test_distances_group_members_by_the_entity_they_are_drawn_as(env):
    vault, index = env
    report = distances(index, vault, by="entity")
    assert {g.group for g in report.groups} == {"subagent", "report"}
    placed = {p.title: p.nearest[0].group for p in report.placements}
    # The undrawn members, placed by their vectors: what link_entities.py proposes.
    assert placed == {"Findings report": "report", "Synthesis subagent": "subagent"}
