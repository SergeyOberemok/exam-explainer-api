"""The icon step: the catalog, parsing the model's picks and their fallbacks."""

import pytest
from test_entities import DOC, GOOD_ICONS, FakeIca, reply

from claude_exam.api.errors import ApiError
from claude_exam.api.icon_catalog import ICON_KEYS, ICONS, KIND_FALLBACK, PICKABLE, known
from claude_exam.api.pipeline.icons import (
    _build_system_message,
    _build_user_message,
    parse_picks,
    pick_icons,
)
from claude_exam.api.schemas.decomposition import PromptEntities

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


CODE = {"name": "Claude Code", "kind": "actor", "aliases": ["the CLI"]}
EDITS = {"name": "acceptEdits", "kind": "object", "aliases": []}
PLAN = {"name": "plan mode", "kind": "object", "aliases": []}


def entities(question=(CODE,), answers=((EDITS,), (PLAN,))):
    """Visual entities, as `entities.derive_entities` builds them; the picks' fallbacks
    read them."""
    return PromptEntities.model_validate(
        {"question": list(question), "answers": [{"entities": list(a)} for a in answers]}
    )


def test_catalog_is_consistent():
    assert len(ICON_KEYS) == len(ICONS) > 100
    assert all(icon.meaning and icon.lucide for icon in ICONS)
    assert set(KIND_FALLBACK) == {"actor", "object", "action"}
    assert known("subagent") == "subagent"
    assert known("nope") is None and known(None) is None and known(3) is None


def test_parse_keeps_the_picked_keys():
    picked = parse_picks(GOOD_ICONS, entities(), 2)
    assert (picked.question, picked.answers) == ("mode", ["write", "plan"])


def test_the_fallbacks_match_entity_names_ignoring_case_and_leave_the_input_untouched():
    source = entities()
    # The question's own pick names an answer card's key, so it takes its first entity's.
    reply_ = {**GOOD_ICONS, "entities": {"claude code": "terminal"}, "question": "plan"}
    assert parse_picks(reply_, source, 2).question == "terminal"
    assert source.question[0].icon is None and source.answers[0].icon is None


def test_unknown_or_missing_entity_picks_fall_back_to_the_kind():
    reply_ = {"entities": {"Claude Code": "not-a-key", "plan mode": 7}, "question": "nope", "answers": ["nope", "nope"]}
    picked = parse_picks(reply_, entities(), 2)
    assert picked.question == "actor"
    assert picked.answers == ["object", "object"]


def test_bad_answer_pick_falls_back_to_the_least_shared_entity():
    shared = entities(answers=((CODE, EDITS), (CODE, PLAN), ()))
    reply_ = {**GOOD_ICONS, "question": "nope", "answers": ["nope", None, "nope"]}
    picked = parse_picks(reply_, shared, 3)
    # Claude Code is on two answers, so the other entity tells each apart.
    assert picked.answers == ["write", "plan", None]
    assert picked.question == "terminal"  # the question's first entity


def test_a_reply_without_answer_or_question_picks_falls_back_for_each():
    shared = entities(answers=((CODE, EDITS), (CODE, PLAN)))
    picked = parse_picks({"entities": GOOD_ICONS["entities"]}, shared, 2)
    assert picked.answers == ["write", "plan"]
    assert picked.question == "terminal"


def test_an_empty_answer_list_falls_back_like_a_missing_one():
    # Sonnet replied `"answers": []` on one question every time: no shape to reject.
    shared = entities(answers=((CODE, EDITS), (CODE, PLAN)))
    picked = parse_picks({**GOOD_ICONS, "answers": []}, shared, 2)
    assert picked.answers == ["write", "plan"]


def test_question_without_entities_still_gets_icons():
    picked = parse_picks({"entities": {}, "question": "mode", "answers": ["write", "plan"]}, PromptEntities(), 2)
    assert (picked.question, picked.answers) == ("mode", ["write", "plan"])


@pytest.mark.parametrize(
    "reply_",
    [
        {**GOOD_ICONS, "entities": ["terminal"]},
        {**GOOD_ICONS, "answers": ["write"]},
        {**GOOD_ICONS, "answers": "write"},
        {"question": "mode"},
    ],
)
def test_parse_rejects_bad_structure(reply_):
    with pytest.raises(ApiError) as exc:
        parse_picks(reply_, entities(), 2)
    assert exc.value.status_code == 502


def test_system_message_lists_the_catalog_and_the_answer_count():
    message = _build_system_message(3)
    assert "{{" not in message
    assert all(f"- {icon.key}: {icon.meaning}" in message for icon in PICKABLE)
    # Keys only the entity registry gives are never offered, so adding one keeps the
    # icon step's input key.
    unpicked = [icon for icon in ICONS if not icon.pick]
    assert unpicked and not any(f"- {icon.key}:" in message for icon in unpicked)
    assert '"<key for C>"' in message and '"<key for D>"' not in message
    assert "exactly 3 keys" in message


async def test_pick_icons_returns_the_picks_by_id_and_meta():
    q, d = _decomposed()
    ica = FakeIca(reply({"entities": {"e3": "plan"}, "question": "mode", "answers": ["write", "plan"]}))
    picked, meta = await pick_icons(ica, q, d, "claude-sonnet-5-5")
    assert picked.answers == ["write", "plan"] and picked.question == "mode"
    assert picked.entities["e3"] == "plan" and meta.total_tokens == 42
    assert "icon catalog" in ica.calls[0]["system"]


async def test_pick_icons_rejects_a_truncated_reply():
    q, d = _decomposed()
    ica = FakeIca(reply(GOOD_ICONS, finish_reason="length"))
    with pytest.raises(ApiError) as exc:
        await pick_icons(ica, q, d, "claude-sonnet-5-5")
    assert exc.value.status_code == 502


def test_icons_are_not_picked_for_a_decomposition_of_an_earlier_text():
    import asyncio

    from claude_exam.api.pipeline.icons import assign_and_store
    from claude_exam.api.pipeline.records import DecompositionRepository

    class Collection:
        async def find_one(self, query):
            return {"question_id": query["question_id"], "text_hash": "old", "entities": {}}

    class Ica:
        calls = 0

    doc = {"_id": "q1", "prompt": {"question": "Which mode?", "answers": ["a", "b"]}}
    try:
        asyncio.run(assign_and_store(Ica(), DecompositionRepository(Collection()), doc, "claude-sonnet-5-5"))
    except ApiError as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError("expected 404")


def test_the_question_icon_may_not_point_at_an_answer():
    from claude_exam.api.pipeline.question_view import key_free

    # The same key as an answer card: the question's picture would favour that answer.
    assert parse_picks({**GOOD_ICONS, "question": "plan"}, entities(), 2).question == "terminal"
    # A key only an answer talks about ("plan" for "plan mode"; the stem says "mode").
    reply_ = {**GOOD_ICONS, "question": "plan", "answers": ["write", "checklist"]}
    assert parse_picks(reply_, entities(), 2).question == "plan"
    assert parse_picks(reply_, entities(), 2, key_free(DOC)).question == "terminal"
    # A key the stem itself names stays.
    assert parse_picks(GOOD_ICONS, entities(), 2, key_free(DOC)).question == "mode"


# --- picking by decomposition id: every entity (concepts too) and every action ---------


def _decomposed():
    from test_jobs import TAGGABLE, decomposition_with_plan_mode, in_chapter

    from claude_exam.api.pipeline.question_view import key_free
    from claude_exam.api.schemas.decomposition import QuestionDecomposition

    d = decomposition_with_plan_mode()
    d["entities"].append(
        {"id": "e4", "name": "Review Gate", "type": "system", "aliases": [], "description": "Holds edits",
         "source_status": "inferred", "evidence": ""}
    )
    # The one entity the scenario paragraph names.
    d["entities"].append(
        {"id": "e5", "name": "Claude Code", "type": "actor", "aliases": [], "description": "Runs in CI",
         "source_status": "inferred", "evidence": ""}
    )

    def event(id, name, sequence, actor=None, target=None):
        return {"id": id, "name": name, "actor_id": actor, "target_id": target, "input_ids": [],
                "output_ids": [], "sequence": sequence, "source_status": "inferred", "evidence": ""}

    d["events"] = [
        event("v2", "applies the edits", 2, actor="e5", target="e3"),
        event("v1", "opens the pull request", 1, actor="e5"),
        event("v3", "reviews before editing", None, actor="e4"),
    ]
    return key_free(in_chapter(section=TAGGABLE)), QuestionDecomposition.model_validate(d)


def test_the_prompt_lists_every_entity_and_the_actions_that_happened_by_id():
    from claude_exam.api.pipeline.icons import listed_actions

    q, d = _decomposed()
    message = _build_user_message(q, d)
    assert "Section: " in message and "[CORRECT]" not in message
    assert "- e2: Ambiguity (concept)" in message and "- e3: plan mode (object)" in message
    # In order; the one without a sequence (what should happen) is left out, and a
    # reference to an entity only an answer names is gone (plan mode is answer B's).
    assert "- v1: opens the pull request (by Claude Code)\n- v2: applies the edits (by Claude Code)" in message
    assert "v3" not in message
    assert [e.id for e in listed_actions(d, q)] == ["v1", "v2"]


def test_concepts_and_actions_get_the_picked_keys_or_fall_back_by_type():
    q, d = _decomposed()
    reply_ = {
        "entities": {"e1": "agent", "e2": "rule", "e3": "plan", "e4": "nope"},
        "actions": {"v1": "pull-request", "v2": 5},
        "question": "mode",
        "answers": ["write", "plan"],
    }
    derived = PromptEntities.model_validate(
        {"question": [{"name": "Agent", "kind": "actor", "ref": "e1"}],
         "answers": [{"entities": []}, {"entities": [{"name": "plan mode", "kind": "object", "ref": "e3"}]}]}
    )
    picked = parse_picks(reply_, derived, 2, q, d)
    # The concept gets the model's pick, the system with an unknown one its type's.
    assert picked.entities == {"e1": "agent", "e2": "rule", "e3": "plan", "e4": "server", "e5": "actor"}
    assert picked.actions == {"v1": "pull-request", "v2": "action"}
    # Without a pick at all a concept is drawn as an idea.
    bare = parse_picks({"entities": {}, "question": "mode", "answers": ["write", "plan"]}, derived, 2, q, d)
    assert bare.entities["e2"] == "idea" and bare.actions == {"v1": "action", "v2": "action"}


def test_actions_must_be_an_object():
    q, d = _decomposed()
    with pytest.raises(ApiError) as exc:
        parse_picks({**GOOD_ICONS, "actions": ["run"]}, entities(), 2, q, d)
    assert exc.value.status_code == 502
