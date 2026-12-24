"""Links between questions (`knowledge/question_links.py`): candidates, gate, gaps, audit."""

import argparse
import asyncio
import importlib.util
from pathlib import Path

import pytest

from fakes import FakeCollection

from claude_exam.knowledge import question_links as ql


def question(i, *, hubs=("h",), difficulty=2, paragraph="", objectives=(), confused=None, **case):
    text = f"The bill keeps growing in situation {i}. What should the team change?"
    if paragraph:
        text = f"SCENARIO: {paragraph} QUESTION: {text}"
    return ql.LinkQuestion(
        id=i,
        doc={
            "_id": i,
            "correct_response": ["b"],
            "prompt": {
                "question": text,
                "answers": [
                    "Drop the oldest turns",
                    "Set cache_control on the repeated system instructions",
                    "Lower the output limit",
                ],
            },
        },
        case={
            "starts_from": f"start {i}",
            "symptom": f"symptom {i}",
            "cause": f"cause {i}",
            "fixed": f"fixed {i}",
            "leaves_open": f"open {i}",
            "if_wrong": [{"index": 0, "then": f"wrong a {i}"}, {"index": 2, "then": f"wrong c {i}"}],
            **case,
        },
        hubs=hubs,
        difficulty=difficulty,
        objectives=objectives,
        confused=confused or {},
    )


A, B, C, D = (question(i) for i in "abcd")
WHY = "What the first fix leaves open is exactly what the second is about."
LINE = "The job now runs well, but the bill still climbs on quiet days."


def link(**changes):
    return {"question": "C1", "type": "LEADS_TO", "answer": "", "why": WHY, "line": LINE, **changes}


def errors(*links, q=A, asked=(B, C), direction="out"):
    return "\n".join(ql.reply_errors({"links": list(links)}, q, list(asked), direction))


def test_each_signal_names_its_own_best_candidate():
    vectors = {
        "a": {"leaves_open": [1, 0, 0], "wrong:0": [0, 1, 0], "symptom": [0, 0, 1]},
        "b": {"symptom": [1, 0, 0]},
        "c": {"symptom": [0, 1, 0]},
        "d": {"symptom": [0, 0, 1]},
    }
    qs = [question(i, hubs=(i,)) for i in "abcd"]
    assert ql.candidates(qs[0], qs, vectors, limit=3) == ["b", "c", "d"]
    assert ql.candidates(qs[0], qs, vectors, skip=["b"], limit=3) == ["c", "d"]
    # Asked the other way, `a` is what leads to `b`.
    assert ql.candidates(qs[1], qs, vectors, direction="in", limit=1) == ["a"]


def test_an_easier_question_does_not_deepen_and_a_confused_objective_nominates():
    hard, easy = (
        question("a", difficulty=3, hubs=("x",), confused={0: "obj"}),
        question("b", difficulty=1, objectives=("obj",)),
    )
    found = ql.signals(hard, easy, {"a": {"fixed": [1.0]}, "b": {"fixed": [1.0]}})
    assert found["deepens"] == 0 and found["confused"] > 0 and found["hub"] == 0


def test_a_good_reply_and_an_empty_one_pass():
    assert errors(link()) == ""
    assert errors() == ""
    assert errors(link(type="REPAIRS", answer="C")) == ""


@pytest.mark.parametrize(
    ("links", "expected"),
    [
        ([link(question="C9")], "no such candidate"),
        ([link(), link()], "listed twice"),
        ([link(type="SAME_CASE")], "type must be one of"),
        ([link(type="REPAIRS", answer="B")], "wrong answer of FROM (A, C)"),
        ([link(answer="A")], "only REPAIRS"),
        ([link(why="Same topic.")], "why must have"),
        ([link(line="Costs climb again.")], "words"),
        ([link(line="After option B the bill still climbs on quiet days.")], "answer letter"),
        ([link(line="The bill still climbs by 40 dollars on every quiet day.")], "number"),
        (
            [link(line="The team now wonders where to put cache_control in its requests.")],
            "answer of the next question",
        ),
    ],
)
def test_the_gate_names_what_is_wrong(links, expected):
    assert expected in errors(*links)


def test_a_link_may_not_lead_two_ways_too_often_nor_deepen_downwards():
    leads = [link(question=f"C{n}") for n in (1, 2, 3)]
    assert "at most 2 LEADS_TO" in errors(*leads, asked=(B, C, D))
    assert "at least as difficult" in errors(link(type="DEEPENS"), q=question("a", difficulty=3))


def test_a_company_is_not_named():
    q = question("a", paragraph="Threadwell, a community forum platform, uses Claude to classify posts.")
    assert "company (Threadwell)" in errors(
        link(line="Threadwell now sees the bill climb again on quiet days."), q=q
    )


def test_an_inward_call_makes_the_candidate_the_source():
    system, user = ql.messages(A, [B, C], "in")
    assert user.startswith("TO (this question)") and "each a possible FROM" in user
    assert "{{" not in system
    [edge] = ql.links_of_reply({"links": [link(type="REPAIRS", answer="C")]}, A, ["b", "c"], "in")
    assert (edge["source"], edge["target"], edge["answer"]) == ("b", "a", 2)


def edge(a, b, type="LEADS_TO", **more):
    return {"source": a, "target": b, "type": type, "answer": None, "why": "", "line": "", **more}


def test_one_company_is_a_chain_and_only_fills_unlinked_pairs():
    qs = [question(i, paragraph="Threadwell, a forum, uses Claude.") for i in "abc"] + [question("d")]
    # An architect question's paragraph is its chapter, not a company.
    assert ql.same_case_links(qs) == []
    for q in qs:
        q.doc["kind"] = "developer"
    chain = ql.same_case_links(qs)
    assert [(e["source"], e["target"]) for e in chain] == [("a", "b"), ("b", "c")]
    merged = ql.merge([edge("a", "b"), *chain])
    assert [e["type"] for e in merged] == ["LEADS_TO", "SAME_CASE"]


def test_gaps_and_contradictions():
    found = ql.gaps(
        list("abcde"), [edge("a", "b"), edge("b", "a"), edge("b", "c"), edge("d", "e"), edge("a", "gone")]
    )
    assert found == {"no_way_in": ["d"], "no_way_out": ["c", "e"], "cut_off": ["d", "e"]}
    assert ql.contradictions(
        [edge("b", "a"), edge("a", "b"), edge("a", "c", "CONTRASTS_WITH"), edge("c", "a", "CONTRASTS_WITH")]
    ) == [("a", "b", "LEADS_TO")]


@pytest.mark.parametrize(
    ("stored", "holds", "repairs", "verdict"),
    [
        (edge("a", "b"), ["LEADS_TO", "DEEPENS"], [], "AGREE"),
        (edge("a", "b"), ["DEEPENS"], [], "TYPE_DIFFERS"),
        (edge("a", "b"), ["LEADS_BACK"], [], "REVERSED"),
        (edge("a", "b"), [], [], "NONE"),
        (edge("a", "b", "CONTRASTS_WITH"), ["LEADS_BACK"], [], "NONE"),
        (edge("a", "b", "REPAIRS") | {"answer": 2}, ["REPAIRS"], ["A"], "TYPE_DIFFERS"),
        (edge("a", "b", "REPAIRS") | {"answer": 2}, ["REPAIRS"], ["A", "C"], "AGREE"),
    ],
)
def test_the_audit_compares_with_the_stored_type(stored, holds, repairs, verdict):
    parsed = {"holds": holds, "repairs": repairs}
    assert ql.audit_errors(parsed) == []
    assert ql.audit_verdict(stored, parsed) == verdict


def test_the_audit_does_not_show_the_stored_link():
    _system, user = ql.audit_messages(A, B)
    assert WHY not in user and "wrong answer A" in user
    assert ql.audit_errors({"holds": ["REPAIRS"], "repairs": []}) and ql.audit_errors({"holds": ["X"]})


@pytest.mark.parametrize(
    ("type_", "verdict", "holds", "expected"),
    [
        ("LEADS_TO", "AGREE", ["LEADS_TO"], "LEADS_TO"),
        ("LEADS_TO", "TYPE_DIFFERS", ["DEEPENS"], "DEEPENS"),
        ("LEADS_TO", "TYPE_DIFFERS", ["REPAIRS"], None),
        ("REPAIRS", "TYPE_DIFFERS", ["CONTRASTS_WITH"], None),
        ("LEADS_TO", "REVERSED", ["LEADS_BACK"], None),
        ("DEEPENS", "NONE", [], None),
    ],
)
def test_settling_keeps_corrects_or_drops(type_, verdict, holds, expected):
    audited = edge("a", "b", type_, audit={"verdict": verdict, "holds": holds})
    settled = ql.settle(audited, A, B)
    assert (settled and settled["type"]) == expected
    if settled and expected != type_:
        assert settled["was"] == type_ and ql.settle(settled, A, B) == settled


def test_settling_leaves_an_unaudited_link_and_never_deepens_downwards():
    assert ql.settle(edge("a", "b"), A, B) == edge("a", "b")
    audited = edge("a", "b", audit={"verdict": "TYPE_DIFFERS", "holds": ["DEEPENS"]})
    assert ql.settle(audited, question("a", difficulty=3), B) is None


def stored_reply(round_, *asked):
    return {"round": round_, "asked": list(asked)}


def test_a_reply_of_another_section_is_never_replaced():
    cost = stored_reply(1, "b", "c", "d")
    # A smaller or overlapping section: a round of its own, then nothing more to ask.
    assert ql.next_round([cost], {1}, ["a", "b"], first=True, rounds=3) == 2
    both = [cost, stored_reply(2, "b")]
    assert ql.next_round(both, {1, 2}, ["a", "b"], first=True, rounds=3) is None
    assert ql.next_round(both, {1, 2}, ["a", "b"], first=True, rounds=3, force=True) == 2
    # Outdated or not, another section's reply is left to that section.
    assert ql.next_round([cost], set(), ["a", "b"], first=True, rounds=3) == 2


def test_a_section_asks_again_only_what_is_outdated_up_to_its_rounds():
    section = ["a", "b", "c", "d"]
    one, two = stored_reply(1, "b", "c"), stored_reply(2, "d")
    assert ql.next_round([], set(), section, first=True, rounds=2) == 1
    assert ql.next_round([one, two], {1, 2}, section, first=True, rounds=2) is None
    assert ql.next_round([one, two], {2}, section, first=True, rounds=2) == 1
    assert ql.next_round([one], {1}, section, first=False, rounds=2) == 2
    assert ql.next_round([one, two], {1, 2}, section, first=False, rounds=2) is None


def test_a_smaller_selection_keeps_the_replies_about_questions_outside_it(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "link_questions", Path(__file__).resolve().parents[1] / "scripts" / "link_questions.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    asked = ["b", "c"]
    record = {
        "question_id": "a",
        "direction": "out",
        "round": 1,
        "asked": asked,
        "input_key": script.step_key(ql.CODE_VERSION, *ql.messages(A, [B, C], "out")),
        "links": [edge("a", "b"), edge("a", "c")],
    }

    class Links(FakeCollection):
        def find(self, query=None, projection=None):
            docs = self.docs

            class Cursor:
                def sort(self, _):
                    return self

                async def __aiter__(self):
                    for d in docs:
                        yield d

            return Cursor()

    async def load(db, args):
        assert args.ids == "c"
        return [C], []

    monkeypatch.setattr(script, "load_questions", load)
    args = argparse.Namespace(concurrency=1, kind="developer")
    linker = script.Linker({script.collections.QUESTION_LINKS: Links([record])}, None, [A, B], args)
    assert [r["round"] for r in asyncio.run(linker.current())] == [1]
    # Only the links inside the selection are reported.
    assert [(e["source"], e["target"]) for e in asyncio.run(linker.edges())] == [("a", "b")]


def test_of_two_links_that_lead_both_ways_the_one_against_the_teaching_order_goes():
    both = [
        edge("b", "a", "DEEPENS"),
        edge("a", "b", "DEEPENS"),
        edge("a", "c"),
        edge("c", "b", "CONTRASTS_WITH"),
    ]
    assert ql.against_order(both, ["a", "b", "c"]) == {("b", "a", "DEEPENS")}
    assert ql.against_order(both, ["b", "a", "c"]) == {("a", "b", "DEEPENS")}
    assert ql.against_order(both[1:], ["b", "a"]) == set()


def dropped(source, target, type_="REPAIRS", verdict="TYPE_DIFFERS", holds=("DEEPENS",), **extra):
    return edge(source, target, type_, audit={"verdict": verdict, "holds": list(holds)}, **extra)


def reply(links=(), gone=()):
    return {"question_id": "a", "direction": "out", "round": 1, "links": list(links), "dropped": list(gone)}


def test_only_a_pair_dropped_for_its_type_and_not_joined_since_is_asked_about_again():
    records = [
        reply(
            [edge("c", "a")],
            [dropped("a", "b"), dropped("a", "c"), dropped("a", "d", verdict="NONE", holds=())],
        ),
        # The same pair the other way round, and one asked about before.
        reply((), [dropped("b", "a"), dropped("d", "b"), dropped("b", "d", relabelled=True)]),
    ]
    assert [(r is records[0], n) for r, n in ql.recoverable(records)] == [(True, 0)]


def test_a_relabelled_link_must_be_of_a_type_the_audit_found():
    holds = ql.held(dropped("a", "b", holds=("LEADS_BACK", "CONTRASTS_WITH", "DEEPENS")))
    assert sorted(holds) == ["CONTRASTS_WITH", "DEEPENS"]
    _system, user = ql.relabel_messages(A, B, holds)
    assert "one of these types" in user and "LEADS_BACK" not in user
    assert ql.relabel_errors({"links": [link(type="DEEPENS")]}, A, B, holds) == []
    assert ql.relabel_errors({"links": []}, A, B, holds) == []
    assert "type must be one of" in ql.relabel_errors({"links": [link()]}, A, B, holds)[0]
    # The gate of every reply still applies.
    assert ql.relabel_errors(
        {"links": [link(type="DEEPENS", line="Set cache_control on it and the bill goes down for good.")]},
        A,
        B,
        holds,
    )


def test_a_relabelled_link_comes_back_without_an_audit_and_is_asked_about_once(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "link_questions", Path(__file__).resolve().parents[1] / "scripts" / "link_questions.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    record = {"_id": 1, "asked": ["b"], **reply((), [dropped("a", "b")])}

    async def answer(*_args, validate, **_kwargs):
        parsed = {"links": [link(type="DEEPENS")]}
        assert validate(parsed) == []
        return parsed, argparse.Namespace(total_tokens=5)

    class Links:
        async def update_one(self, query, update):
            assert query == {"_id": 1}
            record["dropped"][0]["relabelled"] = update["$set"]["dropped.0.relabelled"]
            record["links"] += update["$push"]["links"]["$each"]

    async def current():
        return [record]

    monkeypatch.setattr(script, "ask_validated", answer)
    args = argparse.Namespace(concurrency=1, kind="developer", model="m")
    linker = script.Linker({script.collections.QUESTION_LINKS: Links()}, None, [A, B], args)
    linker.current = current
    asyncio.run(linker.relabel())
    (new,) = record["links"]
    assert (new["type"], new["was"], new["line"]) == ("DEEPENS", "REPAIRS", LINE) and "audit" not in new
    record["links"].clear()  # the audit dropped it again
    asyncio.run(linker.relabel())
    assert linker.asked == 1 and record["links"] == []
