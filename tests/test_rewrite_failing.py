"""The improvement loop stores a new text only when it is better (`cli/rewrite_failing.py`)."""

import asyncio
from types import SimpleNamespace

import pytest

from claude_exam.cli import rewrite_failing as loop

BAD = {"scores": "bad"}
GOOD = {"scores": "good"}


class Store:
    def __init__(self):
        self.stored = []

    async def upsert(self, question_id, fields):
        self.stored.append(fields)


@pytest.mark.parametrize(
    ("grades", "tries", "better"),
    [((True,), 1, True), ((False, True), 2, True), ((False, False), 2, False)],
)
def test_a_text_the_grader_refuses_is_not_stored(monkeypatch, grades, tries, better):
    notes = []

    async def written(*_args, note):
        notes.append(note)
        graded = SimpleNamespace(passed=grades[len(notes) - 1])
        return SimpleNamespace(), SimpleNamespace(total_tokens=1), graded

    async def judged(*_args):
        return None, SimpleNamespace(total_tokens=1)

    async def load(_question_id):
        return SimpleNamespace(
            quality=BAD,
            explainer={"grade": {"passed": True}},
            case={},
            decomposition=None,
            objectives=None,
            evidence=None,
            needs=None,
        )

    text = {"problem": "p", "fact": "f"}
    monkeypatch.setattr(loop.explainer, "current_case", lambda *_: {})
    monkeypatch.setattr(loop.explainer, "background_facts", lambda *_: [])
    monkeypatch.setattr(loop.explainer, "reply_of", lambda _: SimpleNamespace(model_dump=dict))
    monkeypatch.setattr(loop.explainer, "explainer_item", written)
    monkeypatch.setattr(loop.explainer, "record_fields", lambda *_: text)
    monkeypatch.setattr(loop.measure, "measure_item", judged)
    monkeypatch.setattr(loop.measure, "record_fields", lambda *_: GOOD)
    monkeypatch.setattr(loop.grade, "faults", lambda _: ["hard to read"])
    monkeypatch.setattr(loop, "reasons", lambda _: [])
    monkeypatch.setattr(loop, "_scores", lambda quality: quality["scores"])
    monkeypatch.setattr(loop, "is_better", lambda new, old: (new, old) == ("good", "bad"))
    monkeypatch.setattr(loop, "failed_gates", lambda s: [] if s == "good" else ["fact_precision"])
    explainers, qualities = Store(), Store()
    stores = SimpleNamespace(records=SimpleNamespace(load=load), explainer=explainers, quality=qualities)
    done = asyncio.run(loop.rewrite_one(stores, None, {"_id": "q"}, "claude-sonnet-5-6", store=True))
    assert (done.better, len(notes)) == (better, tries)
    assert explainers.stored == ([text] if better else [])
    assert "hard to read" in notes[-1] or tries == 1
