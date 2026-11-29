"""`/questions`: list, read and create questions of the bank (router → `QuestionService` →
`QuestionRepository`)."""

import pytest
from bson import ObjectId
from fakes import FakeCollection
from fastapi.testclient import TestClient

from claude_exam.api.dependencies import get_async_collection
from claude_exam.api.main import app
from claude_exam.api.pipeline import hold
from claude_exam.api.scenario_catalog import text_hash


def stored(question="Which model?", section="Tools", source="exam.json", **kw):
    doc = {
        "_id": ObjectId(),
        "source": source,
        "section": section,
        "assessment_type": "multiple-choice",
        "correct_response": ["b"],
        "prompt": {
            "question": question,
            "answers": ["Haiku", "Sonnet"],
            "feedbacks": ["", ""],
            "explanation": "Sonnet fits.",
        },
        "related_lectures": [],
        **kw,
    }
    doc["text_hash"] = text_hash(doc)
    return doc


def body(**kw):
    return {
        "section": "Domain 1: Agents",
        "question": "<p>Which <b>tool</b> runs code?</p>",
        "answers": ["Bash", "Read", "Grep"],
        "feedbacks": ["Yes.", "No.", "No."],
        "correct_response": ["a"],
        "explanation": "Bash runs <code>commands</code> for you.",
        **kw,
    }


@pytest.fixture
def bank():
    collection = FakeCollection([])
    app.dependency_overrides[get_async_collection] = lambda: collection
    return collection


@pytest.fixture
def client():
    return TestClient(app)


def test_list_filters_and_pages(bank, client):
    bank.docs += [stored("Which model?"), stored("Which tool?"), stored("Which hook?", section="Hooks")]
    page = client.get("/questions/", params={"section": "Tools", "limit": 1}).json()
    assert page["total"] == 2 and page["limit"] == 1 and len(page["items"]) == 1
    assert page["items"][0]["question"] == "Which model?"
    found = client.get("/questions/", params={"q": "TOOL"}).json()
    assert [i["question"] for i in found["items"]] == ["Which tool?"]
    assert client.get("/questions/", params={"limit": 101}).status_code == 422


def test_get_returns_the_key_and_unknown_ids_are_question_not_found(bank, client):
    doc = stored()
    bank.docs.append(doc)
    got = client.get(f"/questions/{doc['_id']}").json()
    assert got["id"] == str(doc["_id"]) and got["correct_response"] == ["b"]
    assert got["answers"] == ["Haiku", "Sonnet"] and got["explanation"] == "Sonnet fits."
    for missing in (str(ObjectId()), "nope"):
        r = client.get(f"/questions/{missing}")
        assert r.status_code == 404 and r.json()["code"] == "question_not_found"


def test_create_stores_the_question_as_an_import_would(bank, client):
    r = client.post("/questions/", json=body())
    assert r.status_code == 201
    created = r.json()
    assert created["question"] == "Which tool runs code?"
    assert created["explanation"] == "Bash runs commands for you."
    assert created["source"] == "api" and created["correct_response"] == ["a"]
    [doc] = bank.docs
    assert str(doc["_id"]) == created["id"]
    assert doc["text_hash"] == text_hash(doc) and not hold.is_held(doc)
    assert client.get(f"/questions/{created['id']}").json() == created


def test_create_refuses_a_question_the_bank_holds(bank, client):
    assert client.post("/questions/", json=body()).status_code == 201
    # The same text and answers once HTML is stripped.
    again = client.post("/questions/", json=body(question="Which tool runs code?", source="other"))
    assert again.status_code == 409 and again.json()["code"] == "question_duplicate"
    assert len(bank.docs) == 1


def test_create_manual_stores_it_held(bank, client):
    r = client.post("/questions/", params={"manual": True}, json=body())
    assert r.status_code == 201
    assert hold.is_held(bank.docs[0])


@pytest.mark.parametrize(
    "bad",
    [
        {"answers": ["only one"]},
        {"correct_response": ["d"]},
        {"correct_response": []},
        {"correct_response": ["A"]},
        {"feedbacks": ["one"]},
        {"question": ""},
    ],
)
def test_create_validates_the_body(bank, client, bad):
    r = client.post("/questions/", json=body(**bad))
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    assert bank.docs == []


def test_questions_need_the_api_key_when_one_is_set(bank, client):
    app.state.api_key = "secret"
    assert client.get("/questions/").status_code == 401
    assert client.post("/questions/", json=body()).status_code == 401
    assert client.get("/questions/", headers={"X-API-Key": "secret"}).status_code == 200
