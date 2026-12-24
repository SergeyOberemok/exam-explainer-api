"""What the scripts share: `claude_exam.cli` and `scripts/relation_run.py`, with a scripted
model and an in-memory database."""

import copy
import json
from contextlib import asynccontextmanager

import pytest
from bson import ObjectId

import relation_run
import write_cases
from claude_exam.api.pipeline.steps import case
from claude_exam.cli import write_step as ws
from claude_exam.cli.arguments import add_section, script_parser
from claude_exam.cli.questions import section_docs, spread
from test_case import DOC, REPLY, Llm
from test_jobs import FakeMongo


@pytest.fixture
def anyio_backend():
    return "asyncio"


def doc(kind="developer") -> dict:
    return {**copy.deepcopy(DOC), "_id": ObjectId(), "kind": kind}


def model(*replies):
    """`open_llm` as the scripts call it, with one scripted model, and that model."""
    llm = Llm(*replies)

    @asynccontextmanager
    async def open_llm():
        yield llm

    return open_llm, llm


def arguments(*argv):
    parser = script_parser("Doc.")
    add_section(parser)
    ws.add_run(parser)
    return parser.parse_args(argv)


async def write(db, docs, *argv):
    return await ws.write_step(
        db,
        "case",
        "test",
        docs,
        arguments("--ids", "x", *argv),
        lambda d, records: case.messages(d),
        write_cases.as_markdown,
    )


@pytest.mark.anyio
async def test_a_step_is_written_shown_and_then_current(monkeypatch, capsys, tmp_path):
    question = doc()
    db = FakeMongo([question]).get_default_database()
    open_llm, llm = model(REPLY)
    monkeypatch.setattr(ws, "open_llm", open_llm)

    assert await write(db, [question], "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"{question['_id']} to write" in out and "--- first prompt ---" in out
    assert llm.asked == 0 and db["simplification_jobs"].docs == []

    assert await write(db, [question], "--show", "--out", str(tmp_path / "cases.md")) == 0
    out = capsys.readouterr().out
    assert "wrote 1, skipped 0, failed 0" in out and REPLY["symptom"] in out
    assert REPLY["symptom"] in (tmp_path / "cases.md").read_text(encoding="utf-8")

    assert await write(db, [question]) == 0  # the model has no second reply to give
    assert "wrote 0, skipped 1, failed 0" in capsys.readouterr().out and llm.asked == 1
    assert await write(db, [question], "--dry-run") == 0
    assert f"{question['_id']} current" in capsys.readouterr().out


@pytest.mark.anyio
async def test_a_failed_question_is_named_and_fails_the_script(monkeypatch, capsys):
    question = {**doc(), "correct_response": []}
    db = FakeMongo([question]).get_default_database()
    monkeypatch.setattr(ws, "open_llm", model()[0])
    assert await write(db, [question]) == 1
    assert f"  {question['_id']}: 422" in capsys.readouterr().out


@pytest.mark.anyio
async def test_named_questions_ignore_the_exam_and_the_unknown():
    ours, other = doc(), doc("architect")
    db = FakeMongo([ours, other]).get_default_database()
    args = arguments("--ids", f"{ours['_id']},{other['_id']},{ObjectId()}")
    assert [d["_id"] for d in await section_docs(db, args)] == [ours["_id"], other["_id"]]


def test_a_sample_is_spread_over_the_section():
    assert spread(list(range(10)), None) == list(range(10))
    sample = spread(list(range(10)), 3)
    assert len(sample) == 3 and sample[0] == 0 and sample[-1] > 5


@pytest.mark.anyio
async def test_one_failed_ask_does_not_lose_the_others(monkeypatch):
    monkeypatch.setattr(relation_run, "open_llm", model()[0])

    async def ask(_llm, n):
        if n == 2:
            raise ValueError("no")
        return n * 10

    first, second, third = await relation_run.ask_each([1, 2, 3], ask, 2)
    assert (first, third) == (10, 30) and isinstance(second, ValueError)


def test_new_relations_are_written_only_when_asked(tmp_path, capsys):
    (tmp_path / "Wiki").mkdir()
    vault = str(tmp_path)
    current = relation_run.read_relations(vault)
    edge = {
        "source": "a",
        "target": "b",
        "type": "REQUIRES",
        "why": "It builds on it.",
        "evidence": [],
        "status": "proposed",
    }
    itself = {**edge, "target": "a"}
    merged = relation_run.take_up(current["hubs"], [edge, itself], lambda e: e["target"], lambda e: "")
    assert [e["target"] for e in merged] == ["b"] and "DROPPED  a:" in capsys.readouterr().out

    file = tmp_path / "Wiki" / "relations.json"
    relation_run.write_side(vault, current, "hubs", merged, write=False)
    assert not file.exists()
    relation_run.write_side(vault, current, "hubs", merged, write=True, unrelated=["c|d"])
    stored = json.loads(file.read_text(encoding="utf-8"))
    assert [e["target"] for e in stored["hubs"]] == ["b"] and stored["unrelated"] == ["c|d"]
    assert relation_run.read_relations(vault)["hubs"][0]["source"] == "a"
