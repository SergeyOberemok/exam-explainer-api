"""The vault's findings: the rules, the push (`FindingsService.push`) and the read routes."""

import importlib.util
from pathlib import Path

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from claude_exam.api.dependencies import (
    get_async_collection,
    get_async_problems_collection,
    get_async_question_findings_collection,
)
from claude_exam.api.findings import rules
from claude_exam.api.findings.errors import FindingInvalid
from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.main import app
from claude_exam.api.objective_catalog import OBJECTIVES
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.scenario_catalog import SCENARIOS
from claude_exam.api.schemas.findings import VaultIteration
from fakes import FakeCollection, FakeStore

pytestmark = pytest.mark.anyio

ROOT = Path(__file__).resolve().parents[1]
# Fixed, so that every process of a parallel run gives the tests the same names.
A, B, C = (f"65f0000000000000000000{n}" for n in ("aa", "bb", "cc"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def qlib():
    spec = importlib.util.spec_from_file_location("qlib", ROOT / "scripts" / "qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Db:
    def __init__(self, ids=(A, B, C)):
        self.examination = FakeCollection([{"_id": ObjectId(i)} for i in ids])
        self.problems = FakeStore(unique=("title",))
        self.findings = FakeStore(unique=("title",))
        self.colours = FakeStore()
        self.maps = FakeStore()
        self.catalog = FakeStore()
        self.relations = FakeStore()

    def service(self):
        return FindingsService(
            QuestionRepository(self.examination),
            ProblemRepository(self.problems),
            QuestionFindingsRepository(self.findings),
            ProblemColourRepository(self.colours),
            CapabilityMapRepository(self.maps),
            EntityCatalogRepository(self.catalog),
            KnowledgeRelationRepository(self.relations),
        )

    def colour_of(self):
        return {d["key"]: d["colour"] for d in self.colours.docs}


def iteration(questions=None, problems=None, capability_map=None):
    return VaultIteration.model_validate(
        {
            "capability_map": capability_map,
            "questions": questions
            if questions is not None
            else [
                {
                    "question_id": A,
                    "title": "Fresh reviewer catches self-approved refunds",
                    "tags": ["support", "domain-4"],
                },
                {"question_id": B, "title": "Delegation prompt carries the findings", "tags": ["dev-tools"]},
            ],
            "problems": problems
            if problems is not None
            else [
                {
                    "title": "A model grading its own work",
                    "summary": "Self-review shares blind spots.",
                    "question_ids": [A],
                    "see": ["Self-assessment is not evidence"],
                    "synthesis": "Use a fresh context.",
                },
                {"title": "A subagent knows only what it is given", "question_ids": [B, A]},
            ],
        }
    )


# --- rules ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "Ends with a dot.",
        "Has a: colon",
        "Links [[x]]",
        "Notes CLAUDE.md",
        "Two  spaces",
        " Padded",
        "",
        "Hash #1",
    ],
)
def test_titles_qlib_would_change_are_refused(title):
    assert rules.title_faults(title)
    # The vault's own rule agrees: page_name changes the title, or (".md", which page_name
    # keeps) load_problems and new_from_raw refuse or extend it.
    if title.strip() and not title.endswith(".md"):
        assert qlib().page_name(title) != title


def test_a_plain_title_passes_and_qlib_keeps_it():
    title = "Pass subagent definitions to claude -p with --agents"
    assert rules.title_faults(title) == [] and qlib().page_name(title) == title


def test_tags_are_kebab_case_and_listed_once():
    assert rules.tag_faults(["domain-1", "agents/subagents"]) == []
    assert rules.tag_faults(["Domain 1"]) and rules.tag_faults(["a", "a"])


def test_reserved_titles_are_the_catalog_pages():
    reserved = rules.reserved_titles()
    assert SCENARIOS[0].title.lower() in reserved and OBJECTIVES[0].title.lower() in reserved
    assert "index" in reserved


def test_new_keys_are_slugs_made_unique():
    assert rules.key_of("A model grading its own work", set()) == "a-model-grading-its-own-work"
    assert rules.key_of("Batch API, when?", {"batch-api-when"}) == "batch-api-when-2"


# --- the push ---------------------------------------------------------------------------


async def test_a_push_stores_the_pass_and_a_second_one_writes_nothing():
    db = Db()
    service = db.service()
    report = await service.push(iteration())
    assert [c.change for c in report.questions] == ["added", "added"]
    assert [c.change for c in report.problems] == ["added", "added"]
    assert report.keys == {
        "A model grading its own work": "a-model-grading-its-own-work",
        "A subagent knows only what it is given": "a-subagent-knows-only-what-it-is-given",
    }
    stored = {p["key"]: p for p in db.problems.docs}
    assert stored["a-model-grading-its-own-work"]["synthesis"] == "Use a fresh context."
    assert [p["order"] for p in db.problems.docs] == [0, 1]

    found = await service.question(A)
    assert found.title == "Fresh reviewer catches self-approved refunds"
    assert [p.key for p in found.problems] == [
        "a-model-grading-its-own-work",
        "a-subagent-knows-only-what-it-is-given",
    ]

    writes = db.problems.writes + db.findings.writes
    again = await service.push(iteration())
    assert again.questions == [] and again.problems == []
    assert again.unchanged_questions == 2 and again.unchanged_problems == 2
    assert db.problems.writes + db.findings.writes == writes


async def test_a_dry_run_reports_and_writes_nothing():
    db = Db()
    report = await db.service().push(iteration(), dry_run=True)
    assert report.dry_run and len(report.questions) == 2
    assert db.problems.docs == [] and db.findings.docs == []


async def test_a_renamed_hub_keeps_its_key_and_a_dropped_one_is_deleted():
    db = Db()
    service = db.service()
    keys = (await service.push(iteration())).keys
    renamed = [
        {
            "key": keys["A model grading its own work"],
            "title": "Self-review shares blind spots",
            "question_ids": [A, C],
            "synthesis": "Use a fresh context.",
        },
    ]
    report = await service.push(iteration(problems=renamed))
    changes = {c.ref: c for c in report.problems}
    assert changes["a-model-grading-its-own-work"].change == "changed"
    assert changes["a-model-grading-its-own-work"].fields == ["title", "summary", "question_ids", "see"]
    assert changes["a-subagent-knows-only-what-it-is-given"].change == "removed"
    assert [p["key"] for p in db.problems.docs] == ["a-model-grading-its-own-work"]


async def test_a_vault_that_lost_its_keys_finds_them_by_title():
    db = Db()
    service = db.service()
    await service.push(iteration())
    report = await service.push(iteration())  # the same pass, without keys again
    assert report.problems == []
    assert len(db.problems.docs) == 2


async def test_a_title_change_of_a_question_is_reported_by_field():
    db = Db()
    service = db.service()
    await service.push(iteration())
    questions = [
        {
            "question_id": A,
            "title": "Independent reviewer instead of self-review",
            "tags": ["support", "domain-4"],
        },
        {
            "question_id": B,
            "title": "Delegation prompt carries the findings",
            "tags": ["dev-tools", "domain-1"],
        },
    ]
    report = await service.push(iteration(questions=questions))
    assert [(c.ref, c.fields) for c in report.questions] == [(A, ["title"]), (B, ["tags"])]


@pytest.mark.parametrize(
    ("questions", "problems", "fault"),
    [
        (
            [
                {"question_id": A, "title": "Same", "tags": []},
                {"question_id": B, "title": "same", "tags": []},
            ],
            [],
            "also question",
        ),
        (
            [{"question_id": A, "title": "One", "tags": []}, {"question_id": A, "title": "Two", "tags": []}],
            [],
            "listed twice",
        ),
        ([{"question_id": str(ObjectId()), "title": "Ghost", "tags": []}], [], "no such question"),
        ([{"question_id": "not-an-id", "title": "Ghost", "tags": []}], [], "no such question"),
        ([{"question_id": A, "title": "Bad: colon", "tags": []}], [], "holds one of"),
        ([{"question_id": A, "title": "Fine", "tags": ["Not Kebab"]}], [], "kebab-case"),
        ([{"question_id": A, "title": OBJECTIVES[0].title, "tags": []}], [], "name of a wiki page"),
        (
            [{"question_id": A, "title": "Shared", "tags": []}],
            [{"title": "Shared", "question_ids": [A]}],
            "also a problem",
        ),
        ([], [{"title": "Empty", "question_ids": []}], "lists no question"),
        ([], [{"title": "Twice", "question_ids": [A, A]}], "listed twice"),
        ([], [{"title": "Unknown", "question_ids": [str(ObjectId())]}], "the bank has no question"),
        ([], [{"title": "X", "question_ids": [A]}, {"title": "x", "question_ids": [B]}], "title used twice"),
        (
            [],
            [
                {"key": "k", "title": "X", "question_ids": [A]},
                {"key": "k", "title": "Y", "question_ids": [B]},
            ],
            "used twice",
        ),
    ],
)
async def test_a_pass_that_breaks_a_rule_writes_nothing(questions, problems, fault):
    db = Db()
    good = iteration().questions[1:] if not any(q["question_id"] == B for q in questions) else []
    bad = VaultIteration.model_validate({"questions": questions, "problems": problems})
    bad.questions += good  # one good item does not get through either
    with pytest.raises(FindingInvalid) as exc:
        await db.service().push(bad)
    assert any(fault in f for f in exc.value.faults), exc.value.faults
    assert db.problems.docs == [] and db.findings.docs == []


async def test_questions_can_swap_titles_and_pass_one_on():
    db = Db()
    service = db.service()
    await service.push(iteration())
    swap = [
        {"question_id": A, "title": "Delegation prompt carries the findings", "tags": []},
        {"question_id": B, "title": "Fresh reviewer catches self-approved refunds", "tags": []},
    ]
    report = await service.push(iteration(questions=swap))
    assert {c.ref: c.fields for c in report.questions} == {A: ["title", "tags"], B: ["title", "tags"]}
    titles = {f["question_id"]: f["title"] for f in db.findings.docs}
    assert titles == {A: swap[0]["title"], B: swap[1]["title"]}

    chain = [  # A takes B's title, B a new one: A comes first, so its old title holder moves after it
        {"question_id": A, "title": "Fresh reviewer catches self-approved refunds", "tags": []},
        {"question_id": B, "title": "Subagent gets the findings in its prompt", "tags": []},
    ]
    await service.push(iteration(questions=chain))
    assert {f["question_id"]: f["title"] for f in db.findings.docs} == {
        A: chain[0]["title"],
        B: chain[1]["title"],
    }
    assert (await service.push(iteration(questions=chain))).questions == []


async def test_problems_can_swap_titles():
    db = Db()
    service = db.service()
    keys = (await service.push(iteration())).keys
    first, second = "A model grading its own work", "A subagent knows only what it is given"
    swapped = [
        {"key": keys[first], "title": second, "question_ids": [A]},
        {"key": keys[second], "title": first, "question_ids": [B, A]},
    ]
    report = await service.push(iteration(problems=swapped))
    assert {c.ref for c in report.problems} == set(keys.values())
    assert {p["key"]: p["title"] for p in db.problems.docs} == {keys[first]: second, keys[second]: first}


async def test_a_reorder_is_reported_as_moved():
    db = Db()
    service = db.service()
    pushed = iteration()
    await service.push(pushed)
    reversed_ = iteration(problems=[p.model_dump() for p in reversed(pushed.problems)])
    dry = await service.push(reversed_, dry_run=True)
    assert dry.problems == [] and dry.moved == 2
    assert [p["order"] for p in sorted(db.problems.docs, key=lambda d: d["key"])] == [0, 1]
    report = await service.push(reversed_)
    assert report.moved == 2 and report.unchanged_problems == 2
    assert (await service.push(reversed_)).moved == 0


# --- crate colours ----------------------------------------------------------------------

GRADING, SUBAGENT = "a-model-grading-its-own-work", "a-subagent-knows-only-what-it-is-given"


async def test_the_first_push_gives_each_problem_its_order_as_colour():
    db = Db()
    report = await db.service().push(iteration())
    assert report.colours_assigned == 2
    assert db.colour_of() == {GRADING: 0, SUBAGENT: 1}
    again = await db.service().push(iteration())
    assert again.colours_assigned == 0 and len(db.colours.docs) == 2


async def test_a_dry_run_gives_no_colour():
    db = Db()
    report = await db.service().push(iteration(), dry_run=True)
    assert report.colours_assigned == 2 and db.colours.docs == []


async def test_a_colour_survives_a_reorder_and_a_rename():
    db = Db()
    service = db.service()
    pushed = iteration()
    keys = (await service.push(pushed)).keys
    moved = [{**p.model_dump(), "key": keys[p.title]} for p in reversed(pushed.problems)]
    moved[0]["title"] = "Renamed subagent problem"
    await service.push(iteration(problems=moved))
    assert db.colour_of() == {GRADING: 0, SUBAGENT: 1}


async def test_a_new_problem_takes_the_next_colour_and_a_removed_one_keeps_its_own():
    db = Db()
    service = db.service()
    keys = (await service.push(iteration())).keys
    # The first problem goes; a new one comes in first in the list.
    after = [
        {"title": "A brand new problem", "question_ids": [C]},
        {
            "key": keys["A subagent knows only what it is given"],
            "title": "A subagent knows only what it is given",
            "question_ids": [B, A],
        },
    ]
    report = await service.push(iteration(problems=after))
    assert report.colours_assigned == 1
    assert db.colour_of() == {GRADING: 0, SUBAGENT: 1, "a-brand-new-problem": 2}
    # It comes back: its colour again, nobody else's.
    back = await service.push(
        iteration(
            problems=[*after, {"key": GRADING, "title": "A model grading its own work", "question_ids": [A]}]
        )
    )
    assert back.colours_assigned == 0 and db.colour_of()[GRADING] == 0


def test_colour_plan_continues_after_the_highest_slot_ever_given():
    assert ProblemColourRepository.plan(["a", "b", "c", "b"], {"b": 4}) == {"a": 5, "c": 6}
    assert ProblemColourRepository.plan([], {}) == {}


class ReadOnly:
    """`examination` behind a guard: reads pass through, any other call fails the test."""

    READS = {"find", "find_one", "count_documents", "aggregate", "distinct"}

    def __init__(self, collection):
        self._collection = collection

    def __getattr__(self, name):
        if name not in self.READS:
            raise AssertionError(f"the findings wrote to examination: {name}")
        return getattr(self._collection, name)


async def test_no_push_ever_writes_the_question_bank():
    """`examination` is the source every derived record comes from: a push only reads it."""
    import copy

    db = Db()
    before = copy.deepcopy(db.examination.docs)
    service = FindingsService(
        QuestionRepository(ReadOnly(db.examination)),
        ProblemRepository(db.problems),
        QuestionFindingsRepository(db.findings),
    )
    first = iteration()
    keys = (await service.push(first, dry_run=True)).keys
    await service.push(first)
    swapped = iteration(
        questions=[
            {"question_id": A, "title": "Delegation prompt carries the findings", "tags": []},
            {"question_id": B, "title": "Fresh reviewer catches self-approved refunds", "tags": ["x"]},
        ],
        problems=[{"key": keys["A model grading its own work"], "title": "Renamed", "question_ids": [C]}],
    )
    await service.push(swapped)  # renamed, swapped, a problem removed
    await service.push(iteration(problems=[p.model_dump() for p in reversed(first.problems)]))  # moved
    await service.question(A)
    await service.problem_list()
    assert db.examination.docs == before


async def test_a_title_stored_for_a_question_the_pass_does_not_name_is_taken():
    db = Db()
    service = db.service()
    await service.push(iteration())
    clash = [{"question_id": C, "title": "Delegation prompt carries the findings", "tags": []}]
    with pytest.raises(FindingInvalid) as exc:
        await service.push(iteration(questions=clash))
    assert "is stored for question" in exc.value.detail


# --- routes -----------------------------------------------------------------------------


@pytest.fixture
def stored():
    """A database after one push, served through the app."""
    import anyio

    db = Db()
    anyio.run(db.service().push, iteration())
    app.dependency_overrides[get_async_collection] = lambda: db.examination
    app.dependency_overrides[get_async_problems_collection] = lambda: db.problems
    app.dependency_overrides[get_async_question_findings_collection] = lambda: db.findings
    return db


@pytest.fixture
def client():
    return TestClient(app)


def test_problem_routes(stored, client):
    listed = client.get("/problems").json()
    assert listed["total"] == 2 and listed["items"][0]["title"] == "A model grading its own work"
    one = client.get("/problems/a-model-grading-its-own-work").json()
    assert one["question_ids"] == [A] and one["synthesis"] == "Use a fresh context."
    missing = client.get("/problems/nope")
    assert missing.status_code == 404 and missing.json()["code"] == "problem_not_found"


def test_question_findings_route(stored, client):
    found = client.get(f"/questions/{A}/findings").json()
    assert found["title"] == "Fresh reviewer catches self-approved refunds"
    assert found["tags"] == ["support", "domain-4"] and len(found["problems"]) == 2
    unnamed = client.get(f"/questions/{C}/findings").json()
    assert unnamed["title"] is None and unnamed["tags"] == [] and unnamed["problems"] == []
    for bad in (str(ObjectId()), "nope"):
        response = client.get(f"/questions/{bad}/findings")
        assert response.status_code == 404 and response.json()["code"] == "question_not_found"


def test_findings_need_the_api_key_when_one_is_set(stored, client):
    app.state.api_key = "secret"
    assert client.get("/problems").status_code == 401
    assert client.get("/problems", headers={"X-API-Key": "secret"}).status_code == 200


# --- the capability map -------------------------------------------------------------------

GRADING_TITLE, SUBAGENT_TITLE = "A model grading its own work", "A subagent knows only what it is given"


def a_map(**over):
    cmap = {
        "root": "Claude",
        "domains": [
            {
                "key": "agents",
                "title": "Agents and orchestration",
                "summary": "When the model drives.",
                "capabilities": [{"title": "Coordinator and subagents", "problems": [SUBAGENT_TITLE]}],
            },
            {
                "key": "eval",
                "title": "Evaluation and release",
                "capabilities": [{"title": "Independent review", "problems": [GRADING_TITLE]}],
            },
        ],
        "relations": [{"source": "eval", "target": "agents", "label": "outputs need a check"}],
    }
    return {**cmap, **over}


def resolved(refs):
    return {r: r for r in refs} | {r.lower(): r for r in refs}


@pytest.mark.parametrize(
    "change, fault",
    [
        ({"root": " "}, "the root is empty"),
        ({"domains": []}, "no domain"),
        (
            {
                "domains": [
                    {"key": "Bad Key", "title": "X", "capabilities": [{"title": "c", "problems": ["p"]}]}
                ]
            },
            "not a kebab-case slug",
        ),
        (
            {
                "domains": [
                    {"key": "a", "title": "X", "capabilities": [{"title": "c", "problems": ["p"]}]},
                    {"key": "a", "title": "Y", "capabilities": [{"title": "c", "problems": ["q"]}]},
                ]
            },
            "key used twice",
        ),
        (
            {
                "domains": [
                    {"key": "a", "title": "X", "capabilities": [{"title": "c", "problems": ["p"]}]},
                    {"key": "b", "title": "x", "capabilities": [{"title": "c", "problems": ["q"]}]},
                ]
            },
            "used twice",
        ),
        ({"domains": [{"key": "a", "title": "X", "capabilities": []}]}, "no capability"),
        (
            {"domains": [{"key": "a", "title": "X", "capabilities": [{"title": "c", "problems": []}]}]},
            "places no problem",
        ),
        (
            {"domains": [{"key": "a", "title": "X", "capabilities": [{"title": "c", "problems": ["nope"]}]}]},
            "no problem 'nope'",
        ),
        (
            {
                "domains": [
                    {
                        "key": "a",
                        "title": "X",
                        "capabilities": [
                            {"title": "c", "problems": ["p"]},
                            {"title": "d", "problems": ["P"]},
                        ],
                    }
                ]
            },
            "already placed",
        ),
        (
            {
                "domains": [
                    {
                        "key": "a",
                        "title": "X",
                        "capabilities": [
                            {"title": "c", "problems": ["p"]},
                            {"title": "C", "problems": ["q"]},
                        ],
                    }
                ]
            },
            "title used twice in the domain",
        ),
        ({"relations": [{"source": "eval", "target": "nowhere"}]}, "no domain 'nowhere'"),
        ({"relations": [{"source": "eval", "target": "eval"}]}, "cannot build on itself"),
        (
            {"relations": [{"source": "eval", "target": "agents"}, {"source": "eval", "target": "agents"}]},
            "listed twice",
        ),
        (
            {"relations": [{"source": "eval", "target": "agents"}, {"source": "agents", "target": "eval"}]},
            "opposite relation",
        ),
    ],
)
def test_capability_map_rules(change, fault):
    from claude_exam.api.schemas.findings import PushedCapabilityMap

    cmap = PushedCapabilityMap.model_validate(a_map(**change))
    faults = rules.capability_map_faults(cmap, resolved(["p", "q", GRADING_TITLE, SUBAGENT_TITLE]))
    assert any(fault in f for f in faults), faults


def test_a_good_capability_map_has_no_fault():
    from claude_exam.api.schemas.findings import PushedCapabilityMap

    assert (
        rules.capability_map_faults(
            PushedCapabilityMap.model_validate(a_map()), resolved([GRADING_TITLE, SUBAGENT_TITLE])
        )
        == []
    )


async def test_a_push_stores_the_map_by_key_and_a_second_one_leaves_it():
    db = Db()
    service = db.service()
    report = await service.push(iteration(capability_map=a_map()))
    assert report.capability_map == "added" and report.unmapped == []
    stored = db.maps.docs[0]
    assert stored["key"] == "claude" and stored["root"] == "Claude"
    assert [d["key"] for d in stored["domains"]] == ["agents", "eval"]
    assert [d["order"] for d in stored["domains"]] == [0, 1]
    # Titles in the vault's map are stored as the keys the push gave the problems.
    assert stored["domains"][1]["capabilities"][0]["problem_keys"] == [report.keys[GRADING_TITLE]]
    assert stored["relations"] == [{"source": "eval", "target": "agents", "label": "outputs need a check"}]
    keyed = a_map()
    keyed["domains"][0]["capabilities"][0]["problems"] = [report.keys[SUBAGENT_TITLE]]
    again = await service.push(iteration(capability_map=keyed))
    assert again.capability_map == "unchanged"
    assert (await service.push(iteration())).capability_map == "none"  # no map: left alone
    assert len(db.maps.docs) == 1
    edited = a_map(relations=[])
    assert (await service.push(iteration(capability_map=edited))).capability_map == "changed"
    assert db.maps.docs[0]["relations"] == []


async def test_a_dry_run_reports_the_map_and_stores_nothing():
    db = Db()
    report = await db.service().push(iteration(capability_map=a_map()), dry_run=True)
    assert report.capability_map == "added" and db.maps.docs == []


async def test_a_problem_the_map_does_not_place_is_listed_not_refused():
    db = Db()
    cmap = a_map()
    del cmap["domains"][1]
    cmap["relations"] = []
    report = await db.service().push(iteration(capability_map=cmap))
    assert report.unmapped == [GRADING_TITLE] and report.capability_map == "added"


async def test_a_bad_map_writes_nothing_at_all():
    db = Db()
    cmap = a_map()
    cmap["domains"][1]["capabilities"][0]["problems"] = ["No such problem"]
    with pytest.raises(FindingInvalid) as exc:
        await db.service().push(iteration(capability_map=cmap))
    assert any("No such problem" in f for f in exc.value.faults)
    assert db.problems.docs == [] and db.findings.docs == [] and db.maps.docs == []


async def test_a_pass_without_a_map_lists_what_the_stored_map_places_that_is_gone():
    db = Db()
    service = db.service()
    first = await service.push(iteration(capability_map=a_map()))
    assert first.map_stale == []
    grading = first.keys[GRADING_TITLE]
    # The next pass drops the grading problem and carries no map: the stored map is stale.
    one = iteration()
    one.problems = [p for p in one.problems if p.title != GRADING_TITLE]
    report = await service.push(one)
    assert report.capability_map == "none" and report.map_stale == [grading]
    assert db.maps.docs[0]["domains"][1]["capabilities"][0]["problem_keys"] == [grading]  # left alone


# --- the entity catalog and links -------------------------------------------------------

ENTITY_CATALOG = {
    "entities": [
        {
            "key": "hook-pre-tool-use",
            "name": "PreToolUse hook",
            "kind": "claude",
            "type": "system",
            "icons": ["before-tool"],
            "aliases": ["pretooluse"],
        },
        {
            "key": "report",
            "name": "Report",
            "kind": "scene",
            "type": "artifact",
            "icons": ["report", "summary"],
        },
    ]
}


def with_entities(catalog=ENTITY_CATALOG, links=None):
    data = iteration().model_dump()
    data["entity_catalog"] = catalog
    data["entity_links"] = links
    return VaultIteration.model_validate(data)


async def test_a_pass_stores_the_catalog_and_the_links_and_again_writes_nothing():
    db = Db()
    links = [
        {"question_id": A, "entities": [{"ref": "e2", "name": "PreToolUse Hook", "key": "hook-pre-tool-use"}]}
    ]
    report = await db.service().push(with_entities(links=links))
    assert (report.entity_catalog, report.entity_links_changed) == ("added", 1)
    stored = await EntityCatalogRepository(db.catalog).get()
    assert [e["key"] for e in stored["entities"]] == ["hook-pre-tool-use", "report"]
    assert await QuestionFindingsRepository(db.findings).links(A) == links[0]["entities"]

    again = await db.service().push(with_entities(links=links))
    assert (again.entity_catalog, again.entity_links_changed) == ("unchanged", 0)

    # Links replace all stored ones; a pass without links or a catalog leaves them.
    assert (await db.service().push(with_entities(None, None))).entity_catalog == "none"
    assert await QuestionFindingsRepository(db.findings).links(A) == links[0]["entities"]
    dropped = await db.service().push(with_entities(links=[]))
    assert (
        dropped.entity_links_changed == 1 and await QuestionFindingsRepository(db.findings).links(A) is None
    )


async def test_a_bad_catalog_or_link_writes_nothing():
    db = Db()
    bad = {"entities": [{"key": "x", "name": "X", "kind": "claude", "icons": ["no-such-icon"]}]}
    with pytest.raises(FindingInvalid) as caught:
        await db.service().push(with_entities(bad))
    assert "not in the icon catalog" in "\n".join(caught.value.faults)
    with pytest.raises(FindingInvalid) as caught:
        await db.service().push(
            with_entities(links=[{"question_id": A, "entities": [{"ref": "e1", "name": "n", "key": "nope"}]}])
        )
    assert "which the catalog has not" in "\n".join(caught.value.faults)
    assert db.catalog.docs == [] and db.problems.docs == [] and db.findings.docs == []
