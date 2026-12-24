import asyncio
import importlib.util
import json
import sys
from pathlib import Path

from claude_exam.api.llm.types import ChatReply

ROOT = Path(__file__).resolve().parents[1]


def script():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "classify_patterns", ROOT / "scripts" / "classify_patterns.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = script()


def question(qid="q1", kind="multiple-choice", correct=("b",)):
    return {
        "id": qid,
        "assessment_type": kind,
        "question": "The trace shows a refusal. What should the harness do?",
        "answers": [
            {"letter": "a", "text": "Repeat the rule in capital letters", "feedback": "no"},
            {"letter": "b", "text": "Branch on the refusal and send it to another model", "feedback": "yes"},
            {"letter": "c", "text": "Branch on the refusal and send it to the same model", "feedback": "no"},
            {"letter": "d", "text": "Buy more memory for the server", "feedback": "no"},
        ],
        "correct_response": list(correct),
        "explanation": "A refusal is a stop reason, not an error.",
    }


NOTE = '---\nid: "q1"\nstatus: new\ntags:\n  - eval-testing-debug\n---\n\n# Title\n'


def test_the_message_marks_the_key_and_the_type():
    text = cp.message(question())
    assert "b) [CORRECT]" in text and "c) [WRONG]" in text
    assert "TYPE: multiple-choice (1 correct)" in text
    assert "A refusal is a stop reason" in text


def test_parse_labels_keeps_only_labels_that_hold():
    d = question()
    parsed = {
        "labels": [
            {"label": "near-twin", "options": ["c"], "why": "one clause"},
            {"label": "near-twin", "options": ["c"], "why": "duplicate"},
            {"label": "evident", "options": ["a", "d", "b"], "why": "two on their face"},
            {"label": "one-clause", "options": ["c"], "why": "single answer"},
            {"label": "use-strict", "options": ["a"], "why": "unknown and names a fix"},
            "not an object",
        ]
    }
    labels = cp.parse_labels(parsed, d)
    assert [x["label"] for x in labels] == ["near-twin", "evident"]
    assert labels[1]["options"] == ["a", "d"]  # a correct letter is never an option


def test_a_near_twin_needs_shared_wording():
    d = question()
    assert cp.twin_similarity(d, ["c"]) >= cp.NEAR_TWIN_MIN
    assert cp.parse_labels({"labels": [{"label": "near-twin", "options": ["d"]}]}, d) == []


def test_one_clause_only_on_multi_select():
    d = question(kind="multi-select", correct=("b", "d"))
    labels = cp.parse_labels({"labels": [{"label": "one-clause", "options": ["c"]}]}, d)
    assert [x["label"] for x in labels] == ["one-clause"]


def test_select_sends_new_and_changed_questions_only():
    docs = {"q1": question("q1"), "q2": question("q2"), "q3": question("q3")}
    changed = question("q2")
    changed["explanation"] = "older text"
    ledger = {
        "q1": {"hash": cp.content_hash(docs["q1"]), "labels": []},
        "q2": {"hash": cp.content_hash(changed), "labels": []},
    }
    assert cp.select(docs, ledger) == ["q2", "q3"]
    assert cp.select(docs, ledger, only={"q1"}) == ["q1"]
    assert cp.select(docs, ledger, every=True) == ["q1", "q2", "q3"]


def test_the_hash_covers_feedback_and_type():
    d = question()
    feedback = question()
    feedback["answers"][2]["feedback"] = "corrected"
    multi = question(kind="multi-select")
    assert len({cp.content_hash(d), cp.content_hash(feedback), cp.content_hash(multi)}) == 3


def test_edit_tags_appends_without_duplicates_and_keeps_line_endings():
    new, n, _ = cp.edit_tags(NOTE, ["pattern/near-twin", "eval-testing-debug"])
    assert n == 1
    assert "  - eval-testing-debug\n  - pattern/near-twin\n---\n" in new
    assert cp.edit_tags(new, ["pattern/near-twin"]) == (new, 0, 0)
    crlf, n, _ = cp.edit_tags(NOTE.replace("\n", "\r\n"), ["pattern/partial"])
    assert n == 1 and "\n" not in crlf.replace("\r\n", "")
    bare, n, _ = cp.edit_tags('---\nid: "q1"\ntags: []\n---\nbody\n', ["pattern/partial"])
    assert n == 1 and "tags:\n  - pattern/partial\n---\nbody" in bare
    none, n, _ = cp.edit_tags('---\nid: "q1"\n---\nbody\n', ["pattern/partial"])
    assert n == 1 and 'id: "q1"\ntags:\n  - pattern/partial\n---\n' in none
    assert cp.edit_tags("no frontmatter", ["pattern/partial"]) == (None, 0, 0)


def test_edit_tags_keeps_flow_scalar_and_unindented_lists():
    flow, n, _ = cp.edit_tags('---\ntags: [eval, "domain-3"]\nstatus: new\n---\n', ["pattern/partial"])
    assert n == 1
    assert flow == '---\ntags:\n  - eval\n  - "domain-3"\n  - pattern/partial\nstatus: new\n---\n'
    assert cp.note_tags(flow) == ["eval", "domain-3", "pattern/partial"]
    scalar, n, _ = cp.edit_tags("---\ntags: eval\n---\n", ["pattern/partial"])
    assert scalar == "---\ntags:\n  - eval\n  - pattern/partial\n---\n"
    flat = "---\ntags:\n- eval\n- pattern/partial\nstatus: new\n---\n"
    assert cp.note_tags(flat) == ["eval", "pattern/partial"]
    assert cp.edit_tags(flat, ["pattern/partial"]) == (flat, 0, 0)
    more, n, _ = cp.edit_tags(flat, ["pattern/evident"])
    assert more == "---\ntags:\n- eval\n- pattern/partial\n- pattern/evident\nstatus: new\n---\n"


def test_edit_tags_removes():
    note = "---\ntags:\n  - eval\n  - pattern/partial\n---\n"
    new, added, removed = cp.edit_tags(note, [], ["pattern/partial"])
    assert (new, added, removed) == ("---\ntags:\n  - eval\n---\n", 0, 1)
    empty, _, _ = cp.edit_tags("---\ntags:\n  - pattern/partial\n---\n", [], ["pattern/partial"])
    assert empty == "---\ntags: []\n---\n"


def label(name):
    return {"label": name, "options": ["c"], "why": "x"}


def test_reconcile_adds_rejects_and_removes():
    # A seeded entry (never applied): add what is missing, reject nothing.
    entry = {"labels": [label("near-twin"), label("partial")]}
    assert cp.reconcile(entry, ["eval", "pattern/near-twin"]) == (
        ["pattern/partial"],
        [],
        ["pattern/near-twin", "pattern/partial"],
        [],
    )
    # The user removed one it applied: rejected, never added again.
    entry = {
        "labels": [label("near-twin"), label("partial")],
        "applied": ["pattern/near-twin", "pattern/partial"],
    }
    add, remove, now, rejected = cp.reconcile(entry, ["eval", "pattern/near-twin"])
    assert (add, remove, now, rejected) == ([], [], ["pattern/near-twin"], ["pattern/partial"])
    entry.update(applied=now, rejected=rejected)
    assert cp.reconcile(entry, ["eval", "pattern/near-twin"])[:2] == ([], [])
    # Put back by hand: no longer rejected.
    assert cp.reconcile(entry, ["pattern/near-twin", "pattern/partial"])[3] == []
    # A relabel drops one it applied: removed; a hand tag it never applied stays.
    entry = {"labels": [], "applied": ["pattern/near-twin"]}
    assert cp.reconcile(entry, ["pattern/near-twin", "pattern/evident"]) == (
        [],
        ["pattern/near-twin"],
        [],
        [],
    )


class FakeLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatReply(text=reply, model_id=request.model, finish_reason="stop", stopped_early=False)


def test_classify_retries_then_reports_a_failure(monkeypatch):
    monkeypatch.setattr(cp, "MAX_TRIES", 2)

    async def no_sleep(_):
        return None

    monkeypatch.setattr(cp.asyncio, "sleep", no_sleep)
    docs = {"q1": question("q1"), "q2": question("q2")}
    good = json.dumps({"labels": [{"label": "near-twin", "options": ["c"], "why": "x"}]})
    done = {}
    llm = FakeLlm(["not json", good, "not json", "still not json"])
    failed = asyncio.run(
        cp.classify(llm, "m", docs, ["q1", "q2"], 1, lambda i, labels: done.update({i: labels}))
    )
    assert failed == ["q2"]
    assert [x["label"] for x in done["q1"]] == ["near-twin"]


def test_a_malformed_reply_is_retried_and_never_stops_the_others(monkeypatch):
    monkeypatch.setattr(cp, "MAX_TRIES", 2)

    async def no_sleep(_):
        return None

    monkeypatch.setattr(cp.asyncio, "sleep", no_sleep)
    docs = {"q1": question("q1"), "q2": question("q2")}
    odd = json.dumps({"labels": [{"label": "partial", "options": [{"letter": "c"}]}]})
    good = json.dumps({"labels": [{"label": "near-twin", "options": ["c"], "why": "x"}]})
    done = {}
    llm = FakeLlm(["[1, 2]", good, odd, json.dumps({"labels": 5}), json.dumps({"labels": 7})])
    failed = asyncio.run(
        cp.classify(llm, "m", docs, ["q1", "q2"], 1, lambda i, labels: done.update({i: labels}))
    )
    # q1: a list, then a good reply; q2: an object option (dropped, not a crash).
    assert failed == []
    assert [x["label"] for x in done["q1"]] == ["near-twin"]
    assert done["q2"] == [{"label": "partial", "options": [], "why": ""}]
    assert cp.parse_labels(
        {"labels": [{"label": ["x"]}, {"label": "evident", "options": "a"}]}, question()
    ) == [{"label": "evident", "options": ["a"], "why": ""}]


def test_a_crash_in_one_question_is_reported_not_raised(monkeypatch):
    docs = {"q1": question("q1"), "q2": question("q2")}
    good = json.dumps({"labels": []})
    done = {}

    def on_done(i, labels):
        if i == "q1":
            raise RuntimeError("boom")
        done[i] = labels

    failed = asyncio.run(cp.classify(FakeLlm([good, good]), "m", docs, ["q1", "q2"], 1, on_done))
    assert failed == ["q1"] and done == {"q2": []}


def test_main_writes_the_ledger_and_the_tags(tmp_path, monkeypatch):
    vault = tmp_path
    (vault / "raw").mkdir()
    (vault / "Wiki").mkdir()
    (vault / "Questions" / "X").mkdir(parents=True)
    (vault / "raw" / "q1.json").write_text(json.dumps(question("q1")), encoding="utf8")
    note = vault / "Questions" / "X" / "n.md"
    note.write_text(NOTE, encoding="utf8")

    async def fake_classify(llm, model, docs, ids, concurrency, on_done):
        for i in ids:
            on_done(i, [{"label": "near-twin", "options": ["c"], "why": "x"}])
        return []

    monkeypatch.setattr(cp, "classify", fake_classify)
    monkeypatch.setattr(sys, "argv", ["classify_patterns.py", str(vault)])
    assert cp.main() == 0
    ledger = json.loads((vault / "Wiki" / "pattern_labels.json").read_text(encoding="utf8"))
    assert ledger["q1"]["hash"] == cp.content_hash(question("q1"))
    assert "  - pattern/near-twin\n" in note.read_text(encoding="utf8")

    assert ledger["q1"]["applied"] == ["pattern/near-twin"]

    # A second run sends nothing and changes nothing.
    monkeypatch.setattr(sys, "argv", ["classify_patterns.py", str(vault), "--dry-run"])
    before = note.read_text(encoding="utf8")
    assert cp.main() == 0
    assert note.read_text(encoding="utf8") == before

    # The user removes the tag: the next run rejects it and does not put it back.
    note.write_text(NOTE, encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["classify_patterns.py", str(vault)])
    assert cp.main() == 0
    assert "pattern/near-twin" not in note.read_text(encoding="utf8")
    ledger = json.loads((vault / "Wiki" / "pattern_labels.json").read_text(encoding="utf8"))
    assert ledger["q1"]["rejected"] == ["pattern/near-twin"] and ledger["q1"]["applied"] == []

    # A changed question is relabelled; a label it lost comes off the note.
    changed = question("q1")
    changed["answers"][2]["feedback"] = "corrected"
    (vault / "raw" / "q1.json").write_text(json.dumps(changed), encoding="utf8")
    note.write_text(
        NOTE.replace("  - eval-testing-debug\n", "  - eval-testing-debug\n  - pattern/partial\n"),
        encoding="utf8",
    )
    ledger["q1"].update(labels=[label("partial")], applied=["pattern/partial"], rejected=[])
    (vault / "Wiki" / "pattern_labels.json").write_text(json.dumps(ledger), encoding="utf8")

    async def no_labels(llm, model, docs, ids, concurrency, on_done):
        assert ids == ["q1"]
        for i in ids:
            on_done(i, [])
        return []

    monkeypatch.setattr(cp, "classify", no_labels)
    assert cp.main() == 0
    assert "pattern/partial" not in note.read_text(encoding="utf8")
    assert "eval-testing-debug" in note.read_text(encoding="utf8")
