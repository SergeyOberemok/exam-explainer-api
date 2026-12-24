"""scripts/correct_questions.py: in-place corrections of stored questions, over a fake
`examination`, and the seed and source-file rewrites."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from bson import ObjectId

from claude_exam.api.catalogs.kinds import ARCHITECT
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.questions.mappers import to_documents
from claude_exam.api.questions.repository import QuestionRepository
from fakes import FakeStore

pytestmark = pytest.mark.anyio

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "claude-certified-architect-practice-9.json"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def script():
    spec = importlib.util.spec_from_file_location(
        "correct_questions", ROOT / "scripts" / "correct_questions.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_item(n: int, question: str) -> dict:
    return {
        "_class": "assessment",
        "id": 1000 + n,
        "assessment_type": "multiple-choice",
        "prompt": {
            "question": f"<p>SCENARIO: A team builds agents. QUESTION: {question}</p>",
            "answers": ["Add a PreToolUse hook on the Task tool.", "Rewrite the prompt."],
            "feedbacks": ["Right: it blocks the Task call.", "Wrong: prompts only guide."],
            "explanation": "<p>Hooks run in code before the Task tool executes.</p>",
        },
        "correct_response": ["a"],
        "section": "Domain 1: Agentic Architecture",
        "related_lectures": [],
    }


@pytest.fixture
def bank():
    items = [
        source_item(0, "Which change enforces the order?"),
        source_item(1, "Which change blocks the spawn?"),
    ]
    docs, _ = to_documents(items, SOURCE, ARCHITECT)
    for doc in docs:
        doc["_id"] = ObjectId()
    return items, docs


def stores_of(docs):
    return SimpleNamespace(examination=QuestionRepository(FakeStore(docs, unique=("text_hash",))))


def correction(doc, edits, title=None):
    return {"id": str(doc["_id"]), "old_text_hash": doc["text_hash"], "title": title, "edits": edits}


async def test_corrects_text_and_hash_once(bank):
    m = script()
    _, docs = bank
    stores = stores_of(docs)
    items = [
        correction(
            docs[0],
            [
                {"field": "answers.0", "old": "Task", "new": "Agent"},
                {"field": "explanation", "old": "the Task tool", "new": "the Agent tool"},
            ],
        )
    ]
    changes, problems = await m.correct(stores, items, dry_run=False)
    assert problems == []
    stored = await stores.examination.get(docs[0]["_id"])
    assert stored["prompt"]["answers"][0] == "Add a PreToolUse hook on the Agent tool."
    assert stored["prompt"]["explanation"] == "Hooks run in code before the Agent tool executes."
    assert stored["text_hash"] == text_hash(stored) == changes[0]["new_hash"] != docs[0]["text_hash"]
    assert stored["correct_response"] == ["a"]

    # The reviewed text is gone, so the same file refuses to apply again.
    _, again = await m.correct(stores, items, dry_run=False)
    assert again and "already applied" in again[0]


async def test_explanation_only_keeps_the_hash(bank):
    m = script()
    _, docs = bank
    stores = stores_of(docs)
    items = [correction(docs[0], [{"field": "feedbacks.1", "set": "Wrong: a prompt is guidance."}])]
    changes, problems = await m.correct(stores, items, dry_run=False)
    assert problems == [] and changes[0]["new_hash"] == docs[0]["text_hash"]
    assert (await stores.examination.get(docs[0]["_id"]))["prompt"]["feedbacks"][
        1
    ] == "Wrong: a prompt is guidance."


async def test_any_fault_writes_nothing(bank):
    m = script()
    _, docs = bank
    stores = stores_of(docs)
    same_as_second = docs[1]["prompt"]["question"]
    items = [
        correction(docs[0], [{"field": "explanation", "old": "Hooks", "new": "Hook callbacks"}]),
        correction(docs[0] | {"_id": ObjectId()}, []),  # no such question
        correction(docs[1], [{"field": "answers.1", "old": "absent text", "new": "x"}]),
    ]
    _, problems = await m.correct(stores, items, dry_run=False)
    assert len(problems) == 2
    assert stores.examination.examination.writes == 0

    # A correction that would make a question the same as another one is refused.
    clash = [correction(docs[0], [{"field": "question", "set": same_as_second}])]
    _, problems = await m.correct(stores, clash, dry_run=False)
    assert problems and "same as question" in problems[0]
    assert stores.examination.examination.writes == 0


async def test_dry_run_writes_nothing(bank):
    m = script()
    _, docs = bank
    stores = stores_of(docs)
    changes, problems = await m.correct(
        stores, [correction(docs[0], [{"field": "answers.0", "old": "Task", "new": "Agent"}])], dry_run=True
    )
    assert problems == [] and len(changes) == 1
    assert stores.examination.examination.writes == 0


def test_unknown_field_is_refused():
    with pytest.raises(ValueError, match="unknown field"):
        script().apply_edits(
            {"question": "q", "answers": ["a", "b"]}, [{"field": "correct_response", "set": "b"}]
        )


def test_seed_and_source_follow_the_new_hash(bank):
    m = script()
    items, docs = bank
    changes, problems = m.plan(
        [correction(docs[0], [{"field": "answers.0", "old": "Task", "new": "Agent"}])],
        {str(d["_id"]): d for d in docs},
        {d["text_hash"]: str(d["_id"]) for d in docs},
    )
    assert problems == []
    for change in changes:
        change["source"] = SOURCE
    old, new = changes[0]["old_hash"], changes[0]["new_hash"]

    seed = (
        f'{{\n  "items": [\n    {{"hash": "{old}", "stage": "design"}},\n    {{"hash": "other"}}\n  ]\n}}\n'
    )
    text, n = m.rewrite_seed(seed, {old: new})
    assert n == 1 and f'"hash": "{new}"' in text and '"hash": "other"' in text

    # An indented source file keeps its layout; only the corrected item changes.
    source = json.dumps({"count": 2, "results": items}, indent=4)
    text, n, problems = m.rewrite_source(source, SOURCE, changes)
    assert (n, problems) == (1, [])
    assert text.count("\n") < source.count("\n")  # the one item is written compactly
    reread, _ = to_documents(json.loads(text)["results"], SOURCE, ARCHITECT)
    assert reread[0]["text_hash"] == new and reread[0]["prompt"] == changes[0]["prompt"]
    assert reread[1]["text_hash"] == docs[1]["text_hash"]
