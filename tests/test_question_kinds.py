"""Kinds of question (`kinds.py`): the discriminator, the mapper that brings every
source file to the stored structure (`questions/mappers.py`), the story and game rules
of a developer question (no chapter, a stage only, the whole question as its stem), and
a variable number of answers (any count for the pipeline, as many served as the client
lays out, up to six)."""

import copy
import json
from datetime import UTC
from pathlib import Path

import pytest
from pydantic import ValidationError

from claude_exam.api.errors import ApiError
from claude_exam.api.game import domain
from claude_exam.api.game.card_repository import SERVED, served_query
from claude_exam.api.kinds import ARCHITECT, DEVELOPER, has_chapters, kind_of
from claude_exam.api.pipeline import batch, compose, story
from claude_exam.api.questions.errors import InvalidImport
from claude_exam.api.questions.import_plan import plan_import
from claude_exam.api.questions.mappers import (
    import_kind,
    kind_from_name,
    map_item,
    split_explanation,
    to_documents,
)
from claude_exam.api.questions.normalization import normalize_result
from claude_exam.api.scenario_catalog import scenario_of, stem_of, unknown_paragraph
from claude_exam.api.schemas.questions import (
    EXAM_QUESTION,
    ArchitectQuestion,
    DeveloperQuestion,
    QuestionCreate,
)
from fakes import matches
from test_jobs import TAGGABLE, FakeMongo, ScriptedIca, in_chapter, question, run_job

PUBLIC = Path(__file__).resolve().parent.parent / "public"

ANSWERS = [
    "Use a labeled set with a threshold. Reviewers would evaluate whether this works.",
    "Pick the strongest model. The design would use this reasoning.",
    "Approve outputs informally. The team would follow this approach.",
]


def developer_item(explanation=None, answers=ANSWERS, correct=("a",)):
    if explanation is None:
        explanation = (
            "<p>Correct option:<br><br><strong>" + answers[0] + "</strong><br><br>"
            "A labeled set makes quality measurable.<br><br>A threshold makes it a gate.</p>"
            '<p><img src="https://x/pic.png"></p><p>via - <a href="https://docs/a">https://docs/a</a>'
            "<br><br>Incorrect options:<br><br><strong>" + answers[1] + "</strong><br><br>"
            "A model is not a requirement.<br><br><strong>" + answers[2] + "</strong><br><br>"
            "Informal approval is not repeatable.<br><br>References:<br><br>"
            '<a href="https://docs/a">https://docs/a</a><br><br><a href="https://docs/b">https://docs/b</a></p>'
        )
    return {
        "_class": "assessment",
        "id": 1,
        "assessment_type": "multiple-choice",
        "prompt": {
            "question": "<p>A team says the extraction must be accurate. What makes it testable?</p>",
            "relatedLectureIds": [],
            "links": [],
            "feedbacks": ["" for _ in answers],
            "explanation": explanation,
            "answers": [f"<p>{a}</p>" for a in answers],
        },
        "correct_response": list(correct),
        "section": "Eval, Testing, and Debugging",
        "question_plain": "A team says ...",
        "related_lectures": [],
    }


def architect_item():
    return {
        "assessment_type": "multiple-choice",
        "prompt": {
            "question": "<p>SCENARIO: You are integrating Claude Code into your Continuous "
            "Integration pipeline. QUESTION: Which mode?</p>",
            "answers": ["acceptEdits mode", "plan mode"],
            "feedbacks": ["no", "yes"],
            "explanation": "Plan mode blocks edits.",
        },
        "correct_response": ["b"],
        "section": "Claude Code Configuration & Workflows",
        "related_lectures": [],
    }


# ---------- the discriminator ----------


def test_a_document_without_kind_is_an_architect_question():
    assert kind_of({}) == kind_of({"kind": ""}) == ARCHITECT
    assert kind_of({"kind": DEVELOPER}) == DEVELOPER
    assert has_chapters({}) and not has_chapters({"kind": DEVELOPER})
    stored = normalize_result(architect_item(), "x.json")
    assert "kind" not in stored
    assert isinstance(EXAM_QUESTION.validate_python(stored), ArchitectQuestion)
    developer = to_documents([developer_item()], "x.json", DEVELOPER)[0][0]
    assert isinstance(EXAM_QUESTION.validate_python(developer), DeveloperQuestion)


def test_an_unknown_kind_or_a_malformed_item_is_refused():
    with pytest.raises(ValidationError):
        EXAM_QUESTION.validate_python({**normalize_result(architect_item(), "x"), "kind": "student"})
    broken = architect_item()
    broken["prompt"]["answers"] = ["only one"]
    with pytest.raises(InvalidImport, match="item 0"):
        to_documents([broken], "x.json", ARCHITECT)


def test_kind_is_what_the_upload_says_never_the_shape():
    # The file name names the exam; the uploader's kind wins over it.
    assert kind_from_name("practice-exams-claude-certified-developer-foundations-6.json") == DEVELOPER
    assert kind_from_name("Claude-Certified-ARCHITECT-practice-1.json") == ARCHITECT
    assert kind_from_name("questions.json") is None
    assert kind_from_name("architect-vs-developer.json") is None
    assert import_kind("questions.json", DEVELOPER) == DEVELOPER
    assert import_kind("architect-1.json", DEVELOPER) == DEVELOPER
    assert import_kind("developer-1.json") == DEVELOPER
    with pytest.raises(InvalidImport, match="kind="):
        import_kind("questions.json")
    with pytest.raises(InvalidImport, match="unknown kind"):
        import_kind("developer-1.json", "student")
    # A developer question with a SCENARIO paragraph and its own feedbacks stays one,
    # and an architect question without a paragraph or Domain section stays architect.
    scenario = {**architect_item(), "section": "Claude Code"}
    mapped, clean = map_item(scenario, DEVELOPER)
    assert clean and mapped["kind"] == DEVELOPER
    assert mapped["prompt"]["feedbacks"] == scenario["prompt"]["feedbacks"]
    bare = architect_item()
    bare["prompt"]["question"] = "Which mode?"
    bare["section"] = "Claude Code"
    assert map_item(bare, ARCHITECT)[0]["kind"] == ARCHITECT
    # An item's own kind does not override the upload's.
    assert map_item({**architect_item(), "kind": DEVELOPER}, ARCHITECT)[0]["kind"] == ARCHITECT


# ---------- the mapper ----------


def test_a_developer_explanation_becomes_one_feedback_per_answer():
    doc = to_documents([developer_item()], "x.json", DEVELOPER)[0][0]
    prompt = doc["prompt"]
    assert doc["kind"] == DEVELOPER
    assert set(prompt) == {"question", "answers", "feedbacks", "explanation"}
    assert prompt["feedbacks"] == [
        "A labeled set makes quality measurable. A threshold makes it a gate.",
        "A model is not a requirement.",
        "Informal approval is not repeatable.",
    ]
    assert prompt["explanation"] == (
        "A labeled set makes quality measurable. A threshold makes it a gate. "
        "References: https://docs/a https://docs/b"
    )
    assert "via" not in json.dumps(prompt) and "img" not in json.dumps(prompt)
    # The question, its answers and section are as they came: the same hash.
    assert doc["text_hash"] == normalize_result(developer_item(), "x.json")["text_hash"]
    assert doc["section"] == "Eval, Testing, and Debugging"


def test_a_developer_section_spelled_differently_takes_the_catalogs_spelling():
    from claude_exam.api.objective_catalog import DEV_TOOLS, for_section
    from claude_exam.api.questions.mappers import map_item

    item = developer_item()
    item["section"] = "Tools and MCP"
    mapped, _ = map_item(item, DEVELOPER)
    assert mapped["section"] == DEV_TOOLS and for_section(mapped["section"])
    assert (
        normalize_result(mapped, "x.json")["text_hash"]
        == normalize_result(developer_item(), "x.json")["text_hash"]
    )


def test_every_correct_answer_of_a_multi_select_is_in_the_explanation():
    answers = [*ANSWERS, "Fix one layout. The design would use this.", "Skip the tests. The team would."]
    explanation, feedbacks = split_explanation(
        "Correct options:"
        + "".join(f"<strong>{a}</strong><br><br>why {i}<br><br>" for i, a in enumerate(answers)),
        answers,
        [0, 2],
    )
    assert feedbacks == [f"why {i}" for i in range(5)]
    assert explanation == "why 0\n\nwhy 2"


@pytest.mark.parametrize(
    "explanation",
    [
        "No per-answer reasoning here.",
        # An answer without its block.
        f"<strong>{ANSWERS[0]}</strong> a <strong>{ANSWERS[1]}</strong> b",
        # A bold phrase that is no answer.
        (
            f"<strong>{ANSWERS[0]}</strong> a <strong>{ANSWERS[1]}</strong> b "
            f"<strong>{ANSWERS[2]}</strong> c <strong>Note</strong> d"
        ),
        # The same answer twice.
        f"<strong>{ANSWERS[0]}</strong> a <strong>{ANSWERS[0]}</strong> b <strong>{ANSWERS[2]}</strong> c",
    ],
)
def test_an_explanation_that_does_not_split_is_kept_as_it_is(explanation):
    mapped, clean = map_item(developer_item(explanation=explanation), DEVELOPER)
    assert not clean
    assert mapped["prompt"]["explanation"] == explanation
    assert mapped["prompt"]["feedbacks"] == ["", "", ""]
    docs, unmapped = to_documents([developer_item(explanation=explanation)], "x.json", DEVELOPER)
    assert (unmapped, docs[0]["kind"]) == (1, DEVELOPER)


def test_developer_feedbacks_given_are_kept():
    item = developer_item()
    item["prompt"]["feedbacks"] = ["fa", "fb", "fc"]
    mapped, clean = map_item(item, DEVELOPER)
    assert clean and mapped["prompt"]["feedbacks"] == ["fa", "fb", "fc"]
    assert mapped["prompt"]["explanation"] == item["prompt"]["explanation"]


@pytest.mark.parametrize("path", sorted(PUBLIC.rglob("*.json")), ids=lambda p: p.name)
def test_every_source_file_maps_and_architect_files_store_as_before(path):
    """A re-upload of a file already in the bank is never refused, and an architect
    question is stored exactly as before the mapper (plus `kind`), with the same hash."""
    items = json.loads(path.read_text(encoding="utf-8"))["results"]
    expected = import_kind(path.name)
    docs, unmapped = to_documents(copy.deepcopy(items), path.name, expected)
    assert unmapped == 0
    assert {d["kind"] for d in docs} == {expected}
    for doc, item in zip(docs, items):
        before = normalize_result(item, path.name)
        assert doc["text_hash"] == before["text_hash"]
        if expected == ARCHITECT:
            assert {k: v for k, v in doc.items() if k != "kind"} == before
        else:
            assert len(doc["prompt"]["feedbacks"]) == len(doc["prompt"]["answers"])
            assert all(doc["prompt"]["feedbacks"])


def test_the_import_report_counts_kinds_and_keeps_developer_questions_out_of_without_scenario():
    docs = (
        to_documents([architect_item()], "x.json", ARCHITECT)[0]
        + to_documents([developer_item()], "x.json", DEVELOPER)[0]
    )
    _, report = plan_import(docs, set())
    assert {c.name: c.count for c in report["kinds"]} == {ARCHITECT: 1, DEVELOPER: 1}
    assert report["without_scenario"] == 0
    assert [c.name for c in report["chapters"]] == ["pipeline"]


def test_a_created_question_carries_its_kind():
    body = QuestionCreate(
        section="Claude Code",
        kind=DEVELOPER,
        question="Which mode?",
        answers=["a", "b"],
        feedbacks=["x", "y"],
        correct_response=["a"],
    )
    doc = to_documents([body.as_item()], "api", body.kind)[0][0]
    assert doc["kind"] == DEVELOPER and doc["prompt"]["feedbacks"] == ["x", "y"]


# ---------- the story and the game of a developer question ----------


def developer(**kw):
    return {**question(**kw), "kind": DEVELOPER}


def test_a_developer_question_has_no_chapter_and_is_all_stem():
    q = developer()
    assert scenario_of(q) is None and unknown_paragraph(q) == ""
    assert stem_of(q) == "Which mode?"
    # An architect question without a paragraph keeps its old rules.
    assert stem_of(question()) == ""
    assert story.needs_chapter_pick(question()) and not story.needs_chapter_pick(q)


def test_the_story_of_a_developer_question_asks_for_a_stage_only():
    system, user = story.messages(developer())
    assert "no chapter" in system and "CHAPTERS" not in system and '"scenario"' not in system
    assert "QUESTION:\nWhich mode?" in user
    fields = story.parse_story(
        {"stage": "build", "win": "It works.", "fail": "It breaks."}, ["a", "b"], correct=[1]
    )
    record = story.record_fields(developer(), fields, "ica", 1001)
    assert (record["scenario"], record["scenario_origin"], record["stage"]) == ("", "none", "build")


def test_architect_story_messages_are_unchanged_by_kinds():
    """The input keys of the stored stories must not move: an architect question's
    messages do not depend on the field being stored."""
    q = in_chapter()
    assert story.messages(q) == story.messages({**q, "kind": ARCHITECT})
    assert story.messages(question()) == story.messages({**question(), "kind": ARCHITECT})


def test_a_developer_question_is_placed_by_its_stage():
    q = developer()
    record = {
        "stage": "build",
        "beat": "A beat.",
        "win": "w",
        "fail": "f",
        "scenario": "",
        "text_hash": normalize_result(q, "x")["text_hash"],
    }
    assert domain.chapter_of(q, record) == ""
    assert domain.story_of(q, record) == {
        "scenario": "",
        "stem": "Which mode?",
        "stage": "build",
        "beat": "A beat.",
    }
    assert domain.outcomes_of(q, record) == {"win": "w", "fail": "f"}
    # The same record means nothing for an architect question without a chapter.
    assert (
        domain.story_of(question(), {**record, "text_hash": normalize_result(question(), "x")["text_hash"]})[
            "stage"
        ]
        == ""
    )


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


@pytest.mark.anyio
async def test_a_full_job_composes_a_developer_question_in_no_hub(no_backoff):
    # No hub places it: the frame step picks one of the chapters placed by domain.
    q = developer(section=TAGGABLE)
    mongo = FakeMongo([q])
    job = await run_job(mongo, ScriptedIca(), [q["_id"]], "full")
    assert (job.failed, job.errors) == (0, [])
    db = mongo.get_default_database()
    record = await db["question_story"].find_one({"question_id": str(q["_id"])})
    assert (record["scenario"], record["scenario_origin"]) == ("dev-api", "model")
    doc = db["game_question"].docs[0]
    assert (doc["scenario"], doc["stage"], doc["held"]) == ("dev-api", "build", False)
    assert doc["public"]["stem"] == "Which mode?"


# ---------- a variable number of answers ----------


def five_answers(**kw):
    q = question(**kw)
    q["assessment_type"] = "multi-select"
    q["prompt"]["answers"] = ["a1", "a2", "a3", "a4", "a5"]
    q["prompt"]["feedbacks"] = ["f"] * 5
    q["correct_response"] = ["a", "b"]
    return q


def test_the_pipeline_takes_any_number_of_answers_the_game_serves_up_to_six():
    q = five_answers()
    assert domain.has_valid_key(q)
    assert domain.fits_game(q) and domain.has_playable_key(q) and domain.is_playable(q)
    assert not domain.fits_game(q, 4)
    seven = {**q, "prompt": {**q["prompt"], "answers": [f"a{i}" for i in range(7)]}}
    assert domain.has_valid_key(seven) and not domain.fits_game(seven)
    assert not any("playable" in m for m in compose.missing(q, None, None, None))
    too_many = {**q, "prompt": {**q["prompt"], "answers": [f"a{i}" for i in range(11)]}}
    assert not domain.has_valid_key(too_many)


def test_a_composed_question_with_more_answers_than_the_client_lays_out_is_not_served():
    composed = {"held": False, "count": 5, "assessment_type": "multi-select"}
    assert not matches(composed, served_query("any"))
    assert matches({**composed, "count": 4}, served_query("any"))
    assert matches(composed, served_query("any", max_answers=6))
    assert not matches({**composed, "count": 7}, served_query("any", max_answers=6))
    # Out of range: clamped, never more than the game's limit.
    assert not matches({**composed, "count": 7}, served_query("any", max_answers=50))
    assert not matches({**composed, "held": True}, {**SERVED})


def test_kind_keeps_one_exam_and_a_missing_kind_is_architect():
    developer = {"held": False, "count": 4, "assessment_type": "x", "kind": DEVELOPER}
    architect = {"held": False, "count": 4, "assessment_type": "x", "kind": ARCHITECT}
    older = {"held": False, "count": 4, "assessment_type": "x"}
    for doc in (developer, architect, older):
        assert matches(doc, served_query("any"))
        assert matches(doc, served_query("any", "unknown-exam"))
    assert matches(developer, served_query("any", DEVELOPER))
    assert not matches(architect, served_query("any", DEVELOPER))
    assert not matches(older, served_query("any", DEVELOPER))
    assert matches(architect, served_query("any", ARCHITECT))
    assert matches(older, served_query("any", ARCHITECT))
    assert not matches(developer, served_query("any", ARCHITECT))


def test_architect_questions_are_tagged_from_the_architect_objectives_only():
    """The tagging prompt lists every other section's objectives: the developer ones
    must not reach an architect question's prompt, or every stored tag would be
    outdated. A developer question reads both exams' objectives."""
    from claude_exam.api.pipeline import objectives

    arch_system, _ = objectives.messages(question(section=TAGGABLE))
    assert "dev-apps-messages" not in arch_system and "agents-hooks" in arch_system
    dev_system, _ = objectives.messages(developer(section="Applications and Integration"))
    assert "dev-apps-messages" in dev_system and "agents-hooks" in dev_system
    arch_keys = objectives.reply_schema(question(section=TAGGABLE)).model_json_schema()
    assert "dev-apps-messages" not in json.dumps(arch_keys)


# --- chapters placed by domain (developer questions) ---------------------------------

from claude_exam.api.kinds import has_domain_chapters  # noqa: E402
from claude_exam.api.scenario_catalog import (  # noqa: E402
    BY_KEY,
    DOMAIN_SCENARIOS,
    PARAGRAPH_SCENARIOS,
    SKIN,
    domain_chapter,
    domain_of,
)

MAP = {
    "domains": [
        {"key": "tools", "order": 1, "capabilities": [{"title": "t", "problem_keys": ["h-tools", "h-both"]}]},
        {"key": "api", "order": 0, "capabilities": [{"title": "a", "problem_keys": ["h-api", "h-both"]}]},
        {"key": "nowhere", "order": 2, "capabilities": [{"title": "n", "problem_keys": ["h-lost"]}]},
    ]
}


def test_structure_and_skin_are_kept_apart():
    assert set(SKIN) == set(BY_KEY)
    assert all(s.marker and not s.domains for s in PARAGRAPH_SCENARIOS)
    assert all(s.domains and not s.marker for s in DOMAIN_SCENARIOS)
    assert all(s.key.startswith("dev-") for s in DOMAIN_SCENARIOS)


def test_a_hub_sits_under_the_first_domain_in_map_order():
    assert domain_of("h-both", MAP) == "api"  # order 0 comes first, not list order
    assert domain_of("h-tools", MAP) == "tools"
    assert domain_of("h-missing", MAP) == "" and domain_of("h-api", None) == ""


def test_the_first_hub_whose_domain_a_chapter_holds_decides():
    api_chapter = next(s.key for s in DOMAIN_SCENARIOS if "api" in s.domains)
    tools_chapter = next(s.key for s in DOMAIN_SCENARIOS if "tools" in s.domains)
    assert domain_chapter([{"key": "h-tools"}, {"key": "h-api"}], MAP) == tools_chapter
    assert domain_chapter([{"key": "h-lost"}, {"key": "h-api"}], MAP) == api_chapter
    assert domain_chapter([{"key": "h-lost"}], MAP) == "" and domain_chapter(None, MAP) == ""


def test_a_developer_story_is_written_in_its_domain_chapter():
    q = developer()
    chapter = DOMAIN_SCENARIOS[0]
    assert has_domain_chapters(q) and not has_domain_chapters(question())
    system, _ = story.messages(q, chapter.key)
    assert f'THIS QUESTION\'S CHAPTER - "{chapter.title}"' in system and chapter.intro in system
    assert '"scenario"' not in system and "CHAPTERS" not in system
    # Without a chapter, and for a chapter that claims a paragraph, nothing changes.
    assert story.messages(q, "") == story.messages(q)
    assert story.messages(q, PARAGRAPH_SCENARIOS[0].key) == story.messages(q)
    assert story.input_key(q, chapter.key) != story.input_key(q)
    fields = story.parse_story(
        {"stage": "build", "win": "It works.", "fail": "It breaks."}, ["a", "b"], correct=[1]
    )
    record = story.record_fields(q, fields, "ica", 1001, chapter.key)
    assert (record["scenario"], record["scenario_origin"]) == (chapter.key, "map")
    # The stored record reads back (the job validates it after writing).
    from datetime import datetime

    from claude_exam.api.schemas.records import QuestionStory

    now = datetime.now(UTC)
    QuestionStory(**record, question_id="q", created_at=now, updated_at=now)
    assert domain.chapter_of(q, record) == chapter.key
    assert domain.story_of(q, record)["scenario"] == chapter.key


def test_an_architect_question_ignores_a_domain_chapter():
    q = in_chapter()
    assert story.messages(q, DOMAIN_SCENARIOS[0].key) == story.messages(q)
    assert story.messages(question(), DOMAIN_SCENARIOS[0].key) == story.messages(question())


def test_the_model_never_picks_a_domain_chapter():
    with pytest.raises(ApiError):
        story.parse_story(
            {"stage": "build", "win": "w", "fail": "f", "scenario": DOMAIN_SCENARIOS[0].key},
            ["a", "b"],
            correct=[1],
            pick_chapter=True,
        )
