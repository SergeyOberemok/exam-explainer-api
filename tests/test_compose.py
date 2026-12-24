"""The game document (`compose.py`): put together by the last step of a "full" job from
the stored records, only when everything is there, with nothing of the answer key in
what is sent before answering; current exactly while composing again gives the same
document. Also the resolve gate on the per-answer consequence and impact."""

import copy
import json

import pytest
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    _edge,
    _node,
    ScriptedIca,
    decomposition_reply,
    decomposition_with_plan_mode,
    flow_reply,
    in_chapter,
    objectives_reply,
    reply,
    resolution_reply,
    run_job,
)

from claude_exam.api.errors import ApiError
from claude_exam.api.pipeline import batch, compose, flow, resolve
from claude_exam.api.pipeline.stages import is_current
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.schemas.decomposition import QuestionDecomposition
from claude_exam.api.schemas.game import GameCard, GameCardKey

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
    # 4. The key: an outcome per answer, from the resolution and the objectives.
    assert key.correct == 1
    assert [(o.verdict, o.impact) for o in key.outcomes] == [("incorrect", "failure"), ("correct", "success")]
    assert key.outcomes[1].consequence == "The review goes well."
    assert key.outcomes[0].misconception == "Auto-accepting edits keeps files unchanged."
    assert key.outcomes[1].misconception == ""
    assert key.outcomes[1].supported_requirements == ["No edit before review"]
    assert (key.outcomes[0].supported_requirements, key.outcomes[0].gaps) == ([], ["Edits before review"])
    assert (key.win, key.fail) == ("Reviews happen before edits.", "Edits land unreviewed.")
    assert any(n.added for n in key.resolution_flow.nodes)


async def test_nothing_of_the_key_is_in_what_is_sent_before_answering():
    q = in_chapter(section=TAGGABLE)
    q["prompt"]["explanation"] = "SENTINEL-EXPLANATION"
    q["prompt"]["feedbacks"] = ["SENTINEL-FEEDBACK-A", "SENTINEL-FEEDBACK-B"]
    tagged = objectives_reply()
    tagged["distractors"][0]["misconception"] = "SENTINEL-MISCONCEPTION"
    resolved = resolution_reply()
    for option in resolved["options"]:
        option["consequence"] = f"SENTINEL-CONSEQUENCE {option['index']}"
        option["reason"] = f"SENTINEL-REASON {option['index']}"
    resolved["rule"] = "SENTINEL-RULE"
    mongo = FakeMongo([q])
    ica = ScriptedIca(objectives=[reply(tagged)], resolve=[reply(resolved)])
    await run_job(mongo, ica, [q["_id"]], "full")
    doc = mongo.get_default_database()["game_question"].docs[0]
    public = json.dumps(doc["public"])
    assert "SENTINEL" not in public
    assert not {"correct", "verdict", "impact", "outcomes"} & set(doc["public"])
    # ... and all of it is in the key.
    key = json.dumps(doc["key"])
    for sentinel in ("EXPLANATION", "FEEDBACK-B", "MISCONCEPTION", "CONSEQUENCE 1", "REASON 0", "RULE"):
        assert f"SENTINEL-{sentinel}" in key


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

    # The resolution fails: no game document, and the job says what is missing.
    mongo = FakeMongo([q])
    ica = ScriptedIca(resolve=[ApiError("x")])
    job = await run_job(mongo, ica, [q["_id"]], "full")
    assert job.stages_failed == {"resolve": 1, "compose": 1}
    assert "resolution" in job.errors[-1].detail and job.errors[-1].status_code == 422
    assert mongo.get_default_database()["game_question"].docs == []


async def test_a_resolution_without_consequences_is_not_enough():
    # One stored before the resolve step wrote consequences (the defaults read it).
    q, mongo, _ = await composed()
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    for option in record["resolution"]["options"]:
        option.pop("consequence")
        option.pop("impact")
    assert compose.missing(
        q, *[db[c].docs[0] for c in ("question_objectives", "question_story")], record
    ) == ["resolution with a consequence per answer"]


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


# --- the resolve gate on consequences ----------------------------------------------------


def _resolution_errors(**option_changes):
    q = in_chapter(section=TAGGABLE)
    parsed = resolution_reply()
    for index, changes in option_changes.items():
        parsed["options"][int(index[1:])].update(changes)
    return resolve.resolution_errors(q, QuestionDecomposition.model_validate(decomposition_reply()), parsed)


def test_the_resolution_gives_each_option_a_consequence_and_an_impact():
    assert _resolution_errors() == []
    assert _resolution_errors(o0={"impact": "partial"}) == []
    assert any("impact" in e for e in _resolution_errors(o0={"impact": "success"}))
    assert any("impact" in e for e in _resolution_errors(o1={"impact": "partial"}))
    assert any("consequence" in e for e in _resolution_errors(o0={"consequence": " "}))
    long_line = " ".join(["word"] * (resolve.CONSEQUENCE_WORDS_ALLOWED + 1))
    assert any("at most" in e for e in _resolution_errors(o1={"consequence": long_line}))
    # The prompt asks for MAX_CONSEQUENCE_WORDS; a word or two past it still passes.
    near_line = " ".join(["word"] * (resolve.MAX_CONSEQUENCE_WORDS + 1))
    assert _resolution_errors(o1={"consequence": near_line}) == []


def test_supported_requirements_come_from_the_list_and_the_correct_option_has_them_all():
    assert any(
        "word for word" in e for e in _resolution_errors(o0={"supported_requirements": ["Something else"]})
    )
    assert any("supports every" in e for e in _resolution_errors(o1={"supported_requirements": []}))
    # A wrong option may support a listed requirement.
    assert _resolution_errors(o0={"supported_requirements": ["No edit before review"]}) == []


def test_an_iterative_resolution_may_loop_back_through_a_labelled_decision():
    q = in_chapter(section=TAGGABLE)
    parsed = resolution_reply()
    parsed["flow"]["nodes"][-1:] = [
        _node("n5", "process", "Edit the planned part", added=True),
        _node("n6", "decision", "Unplanned parts remain?", added=True),
        _node("n7", "end", "Reviewed changes", added=True),
    ]
    parsed["flow"]["edges"][-1:] = [
        _edge("n4", "n5", added=True),
        _edge("n5", "n6", added=True),
        _edge("n6", "n4", type="yes", label="plan the next part", added=True),
        _edge("n6", "n7", type="no", label="all parts done", added=True),
    ]
    d = QuestionDecomposition.model_validate(decomposition_reply())
    assert resolve.resolution_errors(q, d, parsed) == []
    # A loop with no way out is still refused.
    parsed["flow"]["edges"].pop()
    assert any(
        "no path to an end node" in e or "decision" in e for e in resolve.resolution_errors(q, d, parsed)
    )


def test_the_resolution_is_set_in_the_question_s_place_in_the_story():
    q = in_chapter(section=TAGGABLE)
    d = QuestionDecomposition.model_validate(decomposition_reply())
    drawn = flow.DecisionFlow.model_validate(copy.deepcopy(flow_reply()))
    _, user = resolve.resolve_messages(q, d, drawn, {"scenario": "pipeline", "stage": "build"})
    assert "Chapter" in user and "Stage" in user
    # Another place is another input: the stored resolution is outdated.
    assert resolve.resolve_input_key(q, d, drawn, {"scenario": "pipeline", "stage": "build"}) != (
        resolve.resolve_input_key(q, d, drawn, {"scenario": "pipeline", "stage": "scale"})
    )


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
    from fakes import matches

    from claude_exam.api.pipeline.preview import Result, run_dry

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
    result = Result.from_records(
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
