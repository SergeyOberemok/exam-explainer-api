"""The improvement loop stores a new text only when it is better, and one question's trouble
stays its own (`cli/rewrite_failing.py`)."""

import asyncio
from types import SimpleNamespace

import pytest

from claude_exam.api.llm.errors import LlmTimeout
from claude_exam.api.llm.types import ChatReply, ChatRequest
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.errors import NotProcessable
from claude_exam.cli import rewrite_failing as loop

BAD = {"scores": "bad", "input_key": "k"}
GOOD = {"scores": "good", "input_key": "k"}
TEXT = {"problem": "p", "fact": "f"}


class Store:
    def __init__(self):
        self.stored = []

    async def upsert(self, question_id, fields):
        self.stored.append(fields)


class Loop:
    """The loop with its steps replaced; `written` counts the texts asked for."""

    def __init__(self, monkeypatch, grades=(True,)):
        self.notes, self.composed, self.grades = [], [], grades
        self.records = {
            "quality": BAD,
            "explainer": {"grade": {"passed": True}},
            "case": {},
            "decomposition": None,
            "objectives": None,
            "evidence": None,
            "needs": {"conflicts": []},
        }
        self.explainers, self.qualities = Store(), Store()

        async def load(_question_id):
            return SimpleNamespace(**self.records)

        self.stores = SimpleNamespace(
            records=SimpleNamespace(load=load), explainer=self.explainers, quality=self.qualities
        )

        async def written(calls, *_args, note):
            self.notes.append(note)
            for _ in ("writer", "grader"):
                await calls.complete(ChatRequest("m", "s", "u"))
            return SimpleNamespace(), None, SimpleNamespace(passed=self.grades[len(self.notes) - 1])

        async def judged(calls, *_args):
            await calls.complete(ChatRequest("m", "s", "u"))
            return None, None

        async def run_step(stage, *_args):
            self.composed.append(stage)

        monkeypatch.setattr(loop.explainer, "current_case", lambda *_: {})
        monkeypatch.setattr(loop.explainer, "background_facts", lambda *_: [])
        monkeypatch.setattr(loop.explainer, "reply_of", lambda _: SimpleNamespace(model_dump=dict))
        monkeypatch.setattr(loop.explainer, "explainer_item", written)
        monkeypatch.setattr(loop.explainer, "record_fields", lambda *_: TEXT)
        monkeypatch.setattr(loop.measure, "measure_item", judged)
        monkeypatch.setattr(loop.measure, "record_fields", lambda *_: GOOD)
        monkeypatch.setattr(loop.measure, "input_key", lambda *_: "k")
        monkeypatch.setattr(loop.grade, "faults", lambda g: [] if g.passed else ["hard to read"])
        monkeypatch.setattr(loop.grade, "stored_texts", lambda record, _doc: record.get("grade"))
        monkeypatch.setattr(loop, "run_step", run_step)
        monkeypatch.setattr(loop, "reasons", lambda q, _before: ["it is wrong"] if q is BAD else [])
        monkeypatch.setattr(loop, "_scores", lambda quality: quality["scores"])
        monkeypatch.setattr(loop, "is_better", lambda new, old: (new, old) == ("good", "bad"))
        monkeypatch.setattr(loop, "failed_gates", lambda s: [] if s == "good" else ["fact_precision"])

    def rewrite(self, llm=None, ids=("q",)):
        docs = [{"_id": i} for i in ids]
        return asyncio.run(
            loop.rewrite_failing(self.stores, llm or Model(), docs, "claude-sonnet-5-6", concurrency=1)
        )


class Model:
    """Ten tokens a reply; `errors` are raised first."""

    def __init__(self, *errors):
        self.errors, self.asked = list(errors), 0

    async def complete(self, request):
        self.asked += 1
        if self.errors:
            raise self.errors.pop(0)
        return ChatReply("{}", "m", "stop", False, total_tokens=10)

    async def aclose(self):
        pass


@pytest.mark.parametrize(
    ("grades", "tries", "better"),
    [((True,), 1, True), ((False, True), 2, True), ((False, False), 2, False)],
)
def test_a_text_the_grader_refuses_is_not_stored(monkeypatch, grades, tries, better):
    run = Loop(monkeypatch, grades)
    (done,) = run.rewrite()
    assert (done.better, len(run.notes)) == (better, tries)
    assert run.explainers.stored == ([TEXT] if better else [])
    assert run.composed == (["compose"] if better else [])
    assert "hard to read" in run.notes[-1] or tries == 1


def test_the_tokens_of_every_reply_count(monkeypatch):
    (done,) = Loop(monkeypatch, (False, True)).rewrite()
    assert done.tokens == 2 * 30  # writer, grader and judge, twice


def test_a_short_outage_repeats_only_its_call(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)
    run, model = Loop(monkeypatch), Model(LlmTimeout("slow"))
    (done,) = run.rewrite(model)
    assert done.better and (len(run.notes), model.asked) == (1, 4)


def test_nothing_is_asked_without_a_reason(monkeypatch):
    run = Loop(monkeypatch)
    monkeypatch.setattr(loop, "is_better", lambda *_: False)
    (done,) = run.rewrite()
    assert not done.better and len(run.notes) == 1  # the new text fails nothing, yet is no better


def test_a_question_that_crashes_does_not_stop_the_others(monkeypatch):
    run = Loop(monkeypatch, (True,) * 3)
    monkeypatch.setattr(
        loop.explainer, "current_case", lambda doc, _case: {}[doc["_id"]] if doc["_id"] == "b" else {}
    )
    done = run.rewrite(ids=("a", "b", "c"))
    assert [r.better for r in done] == [True, False, True] and "KeyError" in done[1].error


def test_a_text_that_could_not_be_composed_is_reported(monkeypatch):
    run = Loop(monkeypatch)

    async def refused(*_args):
        raise NotProcessable("no briefing")

    monkeypatch.setattr(loop, "run_step", refused)
    (done,) = run.rewrite()
    assert done.better and "not in the game document: no briefing" in done.error


def test_old_texts_and_disputed_keys_are_not_for_the_loop(monkeypatch):
    run = Loop(monkeypatch)

    def picked():
        return asyncio.run(loop.failing(run.stores, [{"_id": "q"}]))

    assert picked() == ([{"_id": "q"}], {})
    run.records["explainer"] = {}
    assert "old text" in picked().left_out["q"]
    run.records["needs"] = {"conflicts": [{"source": "D1"}]}
    assert "contradicts" in picked().left_out["q"] and not picked().docs
    run.records["quality"] = GOOD
    assert picked() == ([], {})
