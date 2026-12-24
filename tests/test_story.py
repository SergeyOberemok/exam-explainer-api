"""The story step: the scenario catalog, the prompt, parsing, and the seed file."""

import importlib.util
import json
from pathlib import Path

import pytest
from bson import ObjectId
from test_entities import FakeIca, reply

from claude_exam.api.errors import ApiError
from claude_exam.api.pipeline.story import (
    MAX_LINE_WORDS,
    SEED_LINE_WORDS,
    _build_system_message,
    _build_user_message,
    parse_story,
    record_fields,
    write_story,
)
from claude_exam.api.scenario_catalog import (
    BY_KEY,
    SCENARIOS,
    STAGE_KEYS,
    scenario_of,
    split_scenario,
    stem_of,
    text_hash,
)

pytestmark = pytest.mark.anyio
ROOT = Path(__file__).resolve().parents[1]

PARAGRAPH = "You are building a customer support resolution agent using the Claude Agent SDK."
DOC = {
    "_id": ObjectId("6ae4891ec11925a6a80c076b"),
    "correct_response": ["b"],
    "prompt": {
        "question": f"SCENARIO: {PARAGRAPH}\n\nQUESTION: The agent escalates too often.\nWhat should change?",
        "answers": [
            "Add more tools to the agent",
            "Write explicit escalation criteria",
            "Lower the temperature",
        ],
    },
}
GOOD = {
    "stage": "incident",
    "win": "Escalations follow the case.",
    "fail": "Easy cases keep landing on the wrong desk.",
}
# A seed item also carries its hand-written beat.
SEED = {**GOOD, "beat": "Support leads complain that easy cases keep landing on their desks."}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def with_question(text):
    return {**DOC, "prompt": {**DOC["prompt"], "question": text}}


def test_catalog_is_consistent():
    assert len(BY_KEY) == len(SCENARIOS) >= 4 and len(STAGE_KEYS) == 5
    assert all(s.title and s.district and s.intro and s.outro for s in SCENARIOS)
    assert all(s.marker == s.marker.lower() for s in SCENARIOS)


def test_split_takes_the_scenario_paragraph_off_the_question():
    assert split_scenario(DOC["prompt"]["question"]) == (
        PARAGRAPH,
        "The agent escalates too often.\nWhat should change?",
    )
    assert split_scenario("  Just a question?  ") == ("", "Just a question?")
    assert split_scenario(None) == ("", "")


def test_chapter_comes_from_the_paragraph():
    assert scenario_of(DOC).key == "support"
    assert stem_of(DOC) == "The agent escalates too often.\nWhat should change?"
    # Line breaks and case in the source do not matter.
    assert (
        scenario_of(with_question("SCENARIO: a Customer  Support\nResolution Agent. QUESTION: q")).key
        == "support"
    )
    for text in ("no markers", "SCENARIO: You run a bakery. QUESTION: q"):
        unknown = with_question(text)
        assert scenario_of(unknown) is None and stem_of(unknown) == ""


def test_text_hash_follows_the_text_not_the_id_or_the_spacing():
    spaced = with_question(DOC["prompt"]["question"].replace("\n", "  ").upper())
    assert text_hash({**spaced, "_id": ObjectId()}) == text_hash(DOC) and len(text_hash(DOC)) == 16
    assert text_hash(with_question("another")) != text_hash(DOC)
    other_answers = {**DOC, "prompt": {**DOC["prompt"], "answers": ["x", "y", "z"]}}
    assert text_hash(other_answers) != text_hash(DOC)


def test_parse_returns_the_fields_to_store():
    answers = DOC["prompt"]["answers"]
    # The model writes no beat (`beat.py` does, key-free); a beat in a reply is ignored.
    assert parse_story({**GOOD, "beat": "x", "extra": 1}, answers) == GOOD
    # A seed item carries its hand-written beat.
    assert parse_story({**GOOD, "beat": "  two   spaces  "}, answers, with_beat=True) == {
        **GOOD,
        "beat": "two spaces",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"stage": "finale"},
        {"stage": None},
        {"win": None},
        {"fail": 5},
        {"fail": " ".join(["word"] * (MAX_LINE_WORDS + 1))},
        {"win": "x" * 300},
    ],
)
def test_parse_rejects_what_would_break_the_story(changes):
    with pytest.raises(ApiError) as exc:
        parse_story({**GOOD, **changes}, DOC["prompt"]["answers"], correct=[1])
    assert exc.value.status_code == 502


@pytest.mark.parametrize(
    "beat",
    [
        "",
        # A seed beat must not give an answer away.
        "Someone suggests: write explicit  ESCALATION criteria.",
        "Someone suggests to lower the temperature.",
    ],
)
def test_parse_rejects_a_seed_beat_that_is_empty_or_names_an_answer(beat):
    with pytest.raises(ApiError) as exc:
        parse_story({**GOOD, "beat": beat}, DOC["prompt"]["answers"], correct=[1], with_beat=True)
    assert exc.value.status_code == 502


def test_lines_after_the_answer_may_name_a_wrong_answer_but_not_the_correct_one():
    answers = DOC["prompt"]["answers"]
    wrong = {**GOOD, "fail": "Someone decided to lower the temperature, and nothing changed."}
    assert parse_story(wrong, answers, correct=[1])["fail"] == wrong["fail"]
    for name in ("win", "fail"):
        with pytest.raises(ApiError):
            parse_story({**GOOD, name: "They write explicit escalation criteria."}, answers, correct=[1])
    # Hand-written seed lines may be longer than the model's.
    long = {**GOOD, "win": " ".join(["word"] * (MAX_LINE_WORDS + 1))}
    assert parse_story(long, answers, max_words=SEED_LINE_WORDS)["win"] == long["win"]


def test_messages_carry_the_chapter_and_the_stem_only():
    system = _build_system_message(DOC)
    assert "{{" not in system and BY_KEY["support"].title in system and BY_KEY["support"].intro in system
    assert all(f"- {key}: " in system for key in STAGE_KEYS)
    user = _build_user_message(DOC, [1])
    assert "The agent escalates too often." in user and PARAGRAPH not in user
    assert "CORRECT ANSWER: B" in user and "  C. Lower the temperature" in user


def test_without_a_cast_the_prompts_name_no_person():
    from claude_exam.api.pipeline import beat
    from claude_exam.api.pipeline.question_view import key_free

    assert not any(s.cast for s in SCENARIOS)
    no_paragraph = with_question("The agent escalates too often. What should change?")
    beat_system, _ = beat.messages(key_free(DOC), {"scenario": "support", "stage": "incident"})
    for system in (_build_system_message(DOC), _build_system_message(no_paragraph), beat_system):
        assert "People" not in system and "{{" not in system
        assert "Name no person." in system


def test_record_fields_identify_the_question():
    fields = record_fields(DOC, SEED, "seed", 3)
    assert (fields["scenario"], fields["order"], fields["origin"]) == ("support", 3, "seed")
    assert fields["text_hash"] == text_hash(DOC) and fields["scenario_origin"] == "text"
    assert fields["beat"] == SEED["beat"]


async def test_write_story_returns_fields_and_meta():
    ica = FakeIca(reply(GOOD))
    fields, meta = await write_story(ica, DOC, "claude-sonnet-5-5")
    assert fields == GOOD and meta.total_tokens == 42
    assert "story of a quiz game" in ica.calls[0]["system"]


async def test_write_story_sends_a_refused_reply_back_with_the_reason():
    long_win = {**GOOD, "win": " ".join(["word"] * 25)}
    ica = FakeIca(reply(long_win), reply(GOOD))
    fields, meta = await write_story(ica, DOC, "claude-sonnet-5-5")
    assert fields == GOOD and meta.attempts == 2
    assert "'win' is longer than 20 words" in ica.calls[1]["prompt"]
    assert ica.calls[0]["prompt"] in ica.calls[1]["prompt"]


async def test_write_story_rejects_a_truncated_reply():
    with pytest.raises(ApiError) as exc:
        await write_story(FakeIca(reply(GOOD, finish_reason="length")), DOC, "claude-sonnet-5-5")
    assert exc.value.status_code == 502


@pytest.mark.parametrize(
    "doc",
    [with_question("SCENARIO: You run a bakery. QUESTION: q"), {**DOC, "correct_response": []}],
)
async def test_question_of_an_unknown_scenario_or_without_a_key_is_refused_without_calling_the_model(doc):
    ica = FakeIca(reply(GOOD))
    with pytest.raises(ApiError) as exc:
        await write_story(ica, doc, "claude-sonnet-5-5")
    assert exc.value.status_code == 422 and ica.calls == []


# --- the seed file -----------------------------------------------------------------


def loader():
    spec = importlib.util.spec_from_file_location("load_story_seed", ROOT / "scripts" / "load_story_seed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_file_is_well_formed():
    items = json.loads((ROOT / "data" / "story_seed.json").read_text(encoding="utf-8"))["items"]
    assert len({i["hash"] for i in items}) == len(items) > 0
    for item in items:
        assert item["scenario"] in BY_KEY, item["hash"]
        assert parse_story(item, [], max_words=SEED_LINE_WORDS)["stage"] in STAGE_KEYS


def test_seed_updates_order_items_inside_a_stage_and_report_problems():
    first, second = DOC, with_question(f"SCENARIO: {PARAGRAPH} QUESTION: Another one?")
    second = {**second, "_id": ObjectId()}
    items = [
        {**SEED, "hash": text_hash(second), "scenario": "support"},
        {**SEED, "hash": text_hash(first), "scenario": "support"},
        {**SEED, "hash": text_hash(first), "scenario": "support"},
        {**SEED, "hash": "nobody", "scenario": "support"},
    ]
    updates, problems = loader().seed_updates(items, [first, second])
    assert [(qid, f["order"], f["origin"]) for qid, f in updates] == [
        (str(second["_id"]), 1, "seed"),
        (str(first["_id"]), 2, "seed"),
    ]
    assert len(problems) == 2 and "listed twice" in problems[0] and "no question" in problems[1]

    wrong_chapter = [{**SEED, "hash": text_hash(first), "scenario": "research"}]
    bad_line = [{**SEED, "hash": text_hash(first), "scenario": "support", "beat": ""}]
    for seed in (wrong_chapter, bad_line):
        updates, problems = loader().seed_updates(seed, [first])
        assert updates == [] and len(problems) == 1


def _stores(docs, stories=()):
    from fakes import FakeStore

    from claude_exam.api import collections
    from claude_exam.api.pipeline.stores import Stores

    db = {
        collections.EXAMINATION: FakeStore(docs),
        collections.OBJECTIVES: FakeStore(),
        collections.STORY: FakeStore(stories),
        collections.DECOMPOSITION: FakeStore(),
        collections.GAME_QUESTION: FakeStore(),
        collections.EXPLAINER: FakeStore(),
        collections.QUESTION_FINDINGS: FakeStore(),
        collections.ENTITY_CATALOG: FakeStore(),
        collections.PROBLEMS: FakeStore(),
        collections.CAPABILITY_MAP: FakeStore(),
        collections.CASE: FakeStore(),
    }
    return Stores.from_db(db), db[collections.STORY]


async def test_loading_the_seed_keeps_an_existing_record_unless_forced():
    second = {**with_question(f"SCENARIO: {PARAGRAPH} QUESTION: Another one?"), "_id": ObjectId()}
    live = {
        "question_id": str(DOC["_id"]),
        "origin": "ica",
        "beat": "Live beat.",
        "win": "Live win.",
        "fail": "Live fail.",
    }
    items = [{**SEED, "hash": text_hash(d), "scenario": "support"} for d in (DOC, second)]

    stores, story = _stores([DOC, second], [live])
    assert await loader().load(stores, items, dry_run=False) == 0
    kept = await story.find_one({"question_id": str(DOC["_id"])})
    assert kept["origin"] == "ica" and kept["beat"] == "Live beat."
    assert (await story.find_one({"question_id": str(second["_id"])}))["origin"] == "seed"

    assert await loader().load(stores, items, dry_run=False, force=True) == 0
    assert (await story.find_one({"question_id": str(DOC["_id"])}))["beat"] == SEED["beat"]


def sync_module():
    spec = importlib.util.spec_from_file_location("sync_story_seed", ROOT / "scripts" / "sync_story_seed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_seed_file_renders_as_it_is_laid_out():
    path = ROOT / "data" / "story_seed.json"
    text = path.read_text(encoding="utf-8")
    seed = json.loads(text)
    assert sync_module().render(seed["about"], seed["items"]) == text


def test_syncing_the_seed_takes_the_live_lines_and_order():
    second = {**with_question(f"SCENARIO: {PARAGRAPH} QUESTION: Another one?"), "_id": ObjectId()}
    third = {**with_question(f"SCENARIO: {PARAGRAPH} QUESTION: A third one?"), "_id": ObjectId()}
    items = [{**SEED, "hash": text_hash(d), "scenario": "support"} for d in (DOC, second, third)]
    live = {
        str(DOC["_id"]): {"stage": "incident", "beat": "B1.", "win": "W1.", "fail": "F1.", "order": 1002},
        str(second["_id"]): {"stage": "design", "beat": "B2.", "win": "W2.", "fail": "F2.", "order": 1001},
        str(third["_id"]): {"stage": "incident", "beat": "", "win": "W3.", "fail": "F3.", "order": 1000},
    }
    synced, changes = sync_module().synced_items(items, [DOC, second, third], live)
    # design before incident; the third has no live beat and keeps its seed lines.
    assert [(i["hash"], i["stage"], i["beat"]) for i in synced] == [
        (text_hash(second), "design", "B2."),
        (text_hash(DOC), "incident", "B1."),
        (text_hash(third), "incident", SEED["beat"]),
    ]
    assert len(changes) == 3 and "kept" in changes[2]
    assert sync_module().render("about", synced).count("\n\n") == 1
