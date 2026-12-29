"""The game document (`compose.py`): put together by the last step of a "full" job from
the stored records, only when everything is there, with nothing of the answer key in
what is sent before answering; current exactly while composing again gives the same
document."""

import json

import pytest

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core.errors import ApiError
from claude_exam.api.game.schemas import GameCard, GameCardKey
from claude_exam.api.pipeline import batch
from claude_exam.api.pipeline.stages import is_current
from claude_exam.api.pipeline.steps import compose
from claude_exam.api.pipeline.stores import Stores
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    decomposition_with_plan_mode,
    in_chapter,
    objectives_reply,
    reply,
    run_job,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


def stores_of(mongo) -> Stores:
    return Stores.from_db(mongo.get_default_database())


async def composed(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    ica = ScriptedIca(decompose=[reply(decomposition_with_plan_mode())], **ica)
    job = await run_job(mongo, ica, [q["_id"]], "full")
    assert (job.failed, job.errors) == (0, [])
    return q, mongo, mongo.get_default_database()["game_question"].docs


async def test_a_full_job_composes_the_game_document():
    q, _, docs = await composed()
    assert len(docs) == 1
    doc = docs[0]
    card, key = GameCard.model_validate(doc["public"]), GameCardKey.model_validate(doc["key"])
    assert (doc["question_id"], doc["held"], doc["count"]) == (str(q["_id"]), False, 2)
    assert (doc["scenario"], doc["stage"]) == (card.scenario, card.stage) == ("pipeline", "build")

    # 1. The briefing in play order, then the question's own ask, apart.
    roles = [p.role for p in card.briefing]
    assert "ask" not in roles and roles == sorted(roles, key=compose.BRIEFING_ORDER.index)
    assert card.ask.text == "Which mode?"
    # 2. One tool per answer: its text, what it proposes and what it is made of. The
    #    concept the icon step does not draw is in the cast too, with an icon by type.
    assert [t.text for t in card.tools] == ["acceptEdits mode", "plan mode"]
    assert [t.label for t in card.tools] == ["a proposal", "a proposal"]
    assert card.tools[1].components == ["e3"]
    cast = {c.ref: c for c in card.cast}
    assert cast["e2"].type == "concept" and cast["e2"].icon == "idea"
    # Only answer B names plan mode: it is not part of the scene.
    assert cast["e3"].scene is False
    # 3. The map is the pre-answer flow.
    assert [n.id for n in card.map.nodes] == ["n1", "n2", "n3"]
    # 4. The key: an outcome per answer, from the question's key.
    assert key.correct == 1
    assert [(o.verdict, o.impact) for o in key.outcomes] == [("incorrect", "failure"), ("correct", "success")]
    # The contract's other fields stay empty (the steps that wrote them were removed).
    assert not any(o.consequence or o.misconception or o.beats for o in key.outcomes)
    assert (key.win, key.fail, key.rule, key.resolution_flow.nodes) == ("", "", "", [])


async def test_nothing_of_the_key_is_in_what_is_sent_before_answering():
    q = in_chapter(section=TAGGABLE)
    q["prompt"]["explanation"] = "SENTINEL-EXPLANATION"
    q["prompt"]["feedbacks"] = ["SENTINEL-FEEDBACK-A", "SENTINEL-FEEDBACK-B"]
    tagged = objectives_reply()
    tagged["distractors"][0]["misconception"] = "SENTINEL-MISCONCEPTION"
    mongo = FakeMongo([q])
    ica = ScriptedIca(objectives=[reply(tagged)])
    await run_job(mongo, ica, [q["_id"]], "full")
    doc = mongo.get_default_database()["game_question"].docs[0]
    public = json.dumps(doc["public"])
    assert "SENTINEL" not in public
    assert not {"correct", "verdict", "impact", "outcomes"} & set(doc["public"])
    # ... and the question's own texts are in the key.
    key = json.dumps(doc["key"])
    assert "SENTINEL-EXPLANATION" in key and "SENTINEL-FEEDBACK-B" in key


def _explained(q, **changes):
    """The stored case and explainer of `q` (two answers, B correct)."""
    now = compose.text_hash(q)
    case = {"text_hash": now, "cause": "MARKER-CAUSE", "if_wrong": [{"index": 0, "then": "MARKER-THEN"}]}
    record = {
        "text_hash": now,
        "fact": "MARKER-FACT",
        "tests": ["MARKER-TEST?"],
        "options": [
            {"index": 0, "results": [{"passes": False, "result": "MARKER-NO"}]},
            {"index": 1, "results": [{"passes": True, "result": "MARKER-YES"}]},
        ],
        "trap": {"index": 0, "shared": "MARKER-SHARED", "difference": "MARKER-DIFFERENCE"},
        "terms": [{"term": "MARKER-TERM", "meaning": "MARKER-MEANING"}],
        "ignore": ["MARKER-IGNORE"],
        "rule": "MARKER-RULE",
        "input_key": "k",
        **changes,
    }
    return case, record


async def _with_explainer(case_changes=None, **changes):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    case, record = _explained(q, **changes)
    db = mongo.get_default_database()
    db["question_case"].docs.append({"question_id": str(q["_id"]), **case, **(case_changes or {})})
    db["question_explainer"].docs.append({"question_id": str(q["_id"]), **record})
    job = await run_job(
        mongo, ScriptedIca(decompose=[reply(decomposition_with_plan_mode())]), [q["_id"]], "full"
    )
    assert (job.failed, job.errors) == (0, [])
    assert await is_current("compose", stores_of(mongo), q)
    return db["game_question"].docs[0]


async def test_the_explainer_is_in_the_key_and_never_in_what_is_sent_before_answering():
    doc = await _with_explainer()
    assert "MARKER" not in json.dumps(doc["public"])
    told = GameCardKey.model_validate(doc["key"]).explainer
    assert (told.cause, told.fact, told.rule) == ("MARKER-CAUSE", "MARKER-FACT", "MARKER-RULE")
    # What a wrong answer leads to comes from the case; a correct one has none.
    assert [(o.index, o.results[0].passes, o.then) for o in told.options] == [
        (0, False, "MARKER-THEN"),
        (1, True, ""),
    ]
    assert told.trap.index == 0 and told.terms[0].term == "MARKER-TERM" and told.ignore == ["MARKER-IGNORE"]


@pytest.mark.parametrize("current", [True, False])
async def test_the_analogy_of_the_explainer_is_a_part_of_the_briefing(current):
    """Also from a record that holds nothing else, and only while it was written for the
    question's text as it is."""
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    db = mongo.get_default_database()
    db["question_explainer"].docs.append(
        {
            "question_id": str(q["_id"]),
            "text_hash": text_hash(q) if current else "old",
            "analogy": "A **picture** of the problem.",
        }
    )
    job = await run_job(
        mongo, ScriptedIca(decompose=[reply(decomposition_with_plan_mode())]), [q["_id"]], "full"
    )
    assert (job.failed, job.errors) == (0, [])
    doc = db["game_question"].docs[0]
    parts = [p for p in doc["public"]["briefing"] if p["role"] == "analogy"]
    assert [p["text"] for p in parts] == (["A picture of the problem."] if current else [])
    assert "explainer" not in doc["key"]


async def test_a_plain_explainer_brings_its_own_cause_and_a_line_for_every_answer():
    old = await _with_explainer()
    # So its input key is what it was.
    assert "plain" not in old["key"]["explainer"]
    options = [
        {"index": 0, "results": [{"passes": False, "result": "No"}], "why": "MARKER-WHY-A"},
        {"index": 1, "results": [{"passes": True, "result": "Yes"}], "why": "MARKER-WHY-B"},
    ]
    fact = "MARKER-FACT\n\n**Rules** load for `**/*.sql` files."
    doc = await _with_explainer(problem="MARKER-PROBLEM", fact=fact, options=options, grade={"passed": True})
    assert doc["key"]["explainer"]["plain"]
    assert "MARKER" not in json.dumps(doc["public"])
    told = GameCardKey.model_validate(doc["key"]).explainer
    assert told.plain and told.cause == "MARKER-PROBLEM"
    # Paragraphs stay; marks the game would show raw go, a file pattern is none.
    assert told.fact == "MARKER-FACT\n\nRules load for **/*.sql files."
    assert [o.then for o in told.options] == ["MARKER-WHY-A", "MARKER-WHY-B"]


@pytest.mark.parametrize(
    "changes",
    [
        {"text_hash": "old"},
        {"case_changes": {"text_hash": "old"}},
        # The key was corrected since: the table argues for the old answer.
        {
            "options": [
                {"index": 0, "results": [{"passes": True, "result": "Yes"}]},
                {"index": 1, "results": [{"passes": False, "result": "No"}]},
            ]
        },
        {"options": [{"index": 1, "results": [{"passes": True, "result": "Yes"}]}]},
        {"tests": ["One?", "Two?"]},
        {"tests": []},
        {"trap": {"index": 1, "shared": "s", "difference": "d"}},
        {"trap": None},
    ],
)
async def test_an_explainer_that_does_not_fit_the_question_is_left_out(changes):
    doc = await _with_explainer(**changes)
    # The key is what it was before explainers existed, so its input key is too.
    assert "explainer" not in doc["key"]
    assert GameCardKey.model_validate(doc["key"]).explainer.tests == []


async def test_a_question_is_composed_only_when_everything_is_there():
    q = in_chapter(section=TAGGABLE)
    assert compose.missing(q, None, None, None) == ["decomposition", "story", "objectives"]

    # The flow fails: no game document, and the job says what is missing.
    mongo = FakeMongo([q])
    ica = ScriptedIca(flow=[ApiError("x")])
    job = await run_job(mongo, ica, [q["_id"]], "full")
    assert job.stages_failed == {"flow": 1, "compose": 1}
    assert "flow" in job.errors[-1].detail and job.errors[-1].status_code == 422
    assert mongo.get_default_database()["game_question"].docs == []


async def test_an_edited_question_loses_its_game_document():
    q, mongo, docs = await composed()
    db = mongo.get_default_database()
    db["examination"].docs[0]["prompt"]["question"] += " Pick one."
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "compose")
    assert job.stages_failed == {"compose": 1} and "decomposition" in job.errors[0].detail
    assert db["game_question"].docs == []


async def test_the_document_is_current_while_composing_again_gives_the_same():
    q, mongo, docs = await composed()
    stores = stores_of(mongo)
    assert await is_current("compose", stores, q)
    db = mongo.get_default_database()

    # What the game does not show (the decomposition's own context text) changes nothing.
    db["question_decomposition"].docs[0]["semantic"]["context"]["description"] = "Another reading."
    assert await is_current("compose", stores, q)

    # A new beat shows: the document is outdated, and a compose job writes it again.
    db["question_story"].docs[0]["beat"] = "A new line before the question."
    assert not await is_current("compose", stores, q)
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "compose", only_missing=True)
    assert job.succeeded == 1
    assert db["game_question"].docs[0]["public"]["beat"] == "A new line before the question."
    assert await is_current("compose", stores, q)
    again = await run_job(mongo, ScriptedIca(), [q["_id"]], "compose", only_missing=True)
    assert again.skipped == 1


def _event(id, name, sequence, **refs):
    return {
        "id": id,
        "name": name,
        "actor_id": refs.get("actor"),
        "target_id": refs.get("target"),
        "input_ids": refs.get("inputs", []),
        "output_ids": [],
        "sequence": sequence,
        "source_status": "inferred",
        "evidence": "",
    }


def _with_claude_code(d, name="Claude Code", type="actor"):
    d["entities"].append(
        {
            "id": "e5",
            "name": name,
            "type": type,
            "aliases": ["Claude Agent SDK"],
            "description": "Runs in CI",
            "source_status": "inferred",
            "evidence": "",
        }
    )
    d["events"] = [
        _event("v2", "applies the edits", 2, actor="e5", target="e3", inputs=["e5", "e3"]),
        _event("v1", "starts the job", 1, actor="e5"),
        _event("v9", "waits for a review", None, actor="e5"),
    ]
    return d


async def _recomposed(d, picks=None, catalog=None, links=None):
    """A full job over `d`, then the card composed again from the stored records with the
    old icon step's `picks` (stored as it stored them), the entity `catalog` and `links`."""
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(decompose=[reply(d)]), [q["_id"]], "full")
    assert (job.failed, job.errors) == (0, [])
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    assert record["icons"] is None  # no step picks icons any more
    if picks is not None:
        record["icons"] = picks
    stored = [db[c].docs[0] for c in ("question_objectives", "question_story")]
    composed, lacks = compose.compose(q, *stored, record, catalog, links)
    assert lacks == []
    return GameCard.model_validate(composed["public"])


async def test_without_a_catalog_the_icons_the_old_icon_step_stored_are_kept():
    picks = {
        "entities": {"e2": "rule", "e3": "plan", "e5": "terminal"},
        "actions": {"v1": "run", "v2": "write"},
        "question": "mode",
        "answers": ["write", "plan"],
    }
    card = await _recomposed(_with_claude_code(decomposition_with_plan_mode()), picks)
    cast = {c.ref: c.icon for c in card.cast}
    # The stored picks; e1 got none: its type's.
    assert (cast["e2"], cast["e3"], cast["e5"], cast["e1"]) == ("rule", "plan", "terminal", "actor")
    # The actions that happened, in order, with their verbs' icons; plan mode is only
    # answer B's, so the action does not point at it.
    assert [(a.ref, a.sequence, a.icon, a.entity) for a in card.actions] == [
        ("v1", 1, "run", ""),
        ("v2", 2, "write", ""),
    ]
    assert (card.actions[1].actor, card.actions[1].target, card.actions[1].inputs) == ("e5", "", ["e5"])
    # Answer B's only component is no catalog entity: the stored pick.
    assert [t.icon for t in card.tools] == ["write", "plan"] and card.icon == "mode"


CATALOG = {
    "entities": [
        {
            "key": "claude-code",
            "name": "Claude Code",
            "kind": "claude",
            "type": "system",
            "icons": ["terminal"],
            "aliases": ["claude code cli"],
        },
        {"key": "plan-mode", "name": "Plan mode", "kind": "claude", "type": "concept", "icons": ["plan"]},
        {
            "key": "agent-role",
            "name": "Agent",
            "kind": "scene",
            "type": "actor",
            "icons": ["terminal", "agent", "person"],
            "aliases": ["the agent"],
        },
        {"key": "start", "name": "Start", "kind": "action", "icons": ["run"], "aliases": ["starts the job"]},
    ]
}


async def test_a_catalog_entity_takes_the_catalog_icon_and_key():
    # The model drew plan mode as a mode and Claude Code as a server in this question;
    # the catalog draws them as everywhere else, under the question's wording.
    picks = {
        "entities": {"e2": "rule", "e3": "mode", "e5": "server"},
        "actions": {"v2": "write"},
        "question": "workflow",
        "answers": ["write", "mode"],
    }
    d = _with_claude_code(decomposition_with_plan_mode(), "Claude Code CLI", "system")
    card = await _recomposed(d, picks, CATALOG)
    cast = {c.ref: c for c in card.cast}
    assert (cast["e3"].name, cast["e3"].icon, cast["e3"].entity) == ("plan mode", "plan", "plan-mode")
    # Matched by its name; its own aliases (written by the model) are not looked up.
    assert (cast["e5"].name, cast["e5"].icon, cast["e5"].entity) == (
        "Claude Code CLI",
        "terminal",
        "claude-code",
    )
    # A scene class gives way to the icon a Claude entity of the card holds.
    assert (cast["e1"].icon, cast["e1"].entity) == ("agent", "agent-role")
    # A scenario's own entities keep the stored pick and carry no key.
    assert (cast["e2"].icon, cast["e2"].entity) == ("rule", "")
    # An action class by its name; another event keeps its pick.
    assert [(a.icon, a.entity) for a in card.actions] == [("run", "start"), ("write", "")]
    # Answer B's most distinctive component is plan mode: its canonical icon.
    assert [t.icon for t in card.tools] == ["write", "plan"] and card.icon == "workflow"


async def test_a_link_names_what_the_name_alone_does_not_and_goes_stale_with_the_name():
    d = decomposition_with_plan_mode()
    links = [
        {"ref": "e2", "name": "Ambiguity", "key": "plan-mode"},
        {"ref": "e1", "name": "Old name", "key": "claude-code"},
    ]
    card = await _recomposed(d, None, CATALOG, links)
    cast = {c.ref: c for c in card.cast}
    assert (cast["e2"].icon, cast["e2"].entity) == ("plan", "plan-mode")
    # e1 is called "Agent" now: the link was for another name, so the name match decides.
    assert cast["e1"].entity == "agent-role"


async def test_a_question_without_icon_picks_composes():
    q, mongo, _ = await composed()
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    record.pop("icons", None)
    assert (
        compose.missing(q, *[db[c].docs[0] for c in ("question_objectives", "question_story")], record) == []
    )


def _report():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "pipeline_report.py"
    spec = importlib.util.spec_from_file_location("pipeline_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_the_job_the_dry_run_and_the_report_draw_the_same_card():
    # Compose reads the catalog, the question's links, its case and its explainer; every
    # caller has to pass them, or a card is called outdated (or current) when the job
    # would say otherwise, or is composed with other icons than the job's.
    from claude_exam.api.evaluation.preview import run_dry
    from claude_exam.api.pipeline.draft import Draft
    from fakes import matches

    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    db = mongo.get_default_database()
    await db["entity_catalog"].insert_one({"key": "claude", **CATALOG})
    links = [{"ref": "e2", "name": "Ambiguity", "key": "plan-mode"}]
    await db["question_findings"].insert_one({"question_id": str(q["_id"]), "entities": links})
    case, explainer = _explained(q)
    await db["question_case"].insert_one({"question_id": str(q["_id"]), **case})
    await db["question_explainer"].insert_one({"question_id": str(q["_id"]), **explainer})
    job = await run_job(
        mongo, ScriptedIca(decompose=[reply(decomposition_with_plan_mode())]), [q["_id"]], "full"
    )
    assert (job.failed, job.errors) == (0, [])
    stored = db["game_question"].docs[0]
    assert stored["key"]["explainer"]["rule"] == "MARKER-RULE"
    cast = {c["ref"]: c for c in stored["public"]["cast"]}
    assert (cast["e2"]["entity"], cast["e2"]["icon"]) == ("plan-mode", "plan")  # the job read both

    records = await Stores.from_db(db).records.load(str(q["_id"]))
    result = Draft.from_records(
        q,
        records.decomposition,
        None,
        records.entity_catalog,
        records.entity_links,
        case=records.case,
        explainer=records.explainer,
    )
    steps = [
        s
        async for s in run_dry(
            ScriptedIca(), q, result, records.story, ["compose"], "claude-sonnet-5-5", records.objectives
        )
    ]
    assert steps[0]["status"] == "ok"
    assert result.game == {k: stored[k] for k in ("public", "key")}

    class Sync:
        def __init__(self, coll):
            self.docs = coll.docs

        def find_one(self, query):
            return next((d for d in self.docs if matches(d, query)), None)

        def find(self, query):
            return [d for d in self.docs if matches(d, query)]

    report = _report()
    catalog, by_question = report.load_entity_inputs(
        {n: Sync(db[n]) for n in ("entity_catalog", "question_findings")}
    )
    given = (
        q,
        records.objectives,
        records.story,
        records.decomposition,
        stored,
        catalog,
        by_question[str(q["_id"])],
    )
    told = {"case": records.case, "explainer": records.explainer}
    assert report.stage_states(*given, **told)["compose"] == "current"
    assert report.stage_states(*given)["compose"] == "outdated"
    assert (
        report.stage_states(q, records.objectives, records.story, records.decomposition, stored)["compose"]
        == "outdated"
    )
