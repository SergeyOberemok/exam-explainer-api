"""Drawing a question's icons from the vault's entity catalog (`content/entity_catalog.py`), and
the rules a pushed catalog and its links follow (`findings.rules`)."""

from types import SimpleNamespace

from claude_exam.api.content import entity_catalog as ec
from claude_exam.api.content.entity_models import EntityCatalog, EntityLink
from claude_exam.api.content.schemas import FlowNode, QuestionIcons
from claude_exam.api.findings import rules
from claude_exam.api.findings.schemas import PushedLinkedQuestion


def entity(id, name, type="system"):
    return SimpleNamespace(id=id, name=name, type=type)


CATALOG = {
    "entities": [
        {
            "key": "coordinator",
            "name": "Coordinator",
            "kind": "claude",
            "type": "actor",
            "icons": ["coordinator"],
            "aliases": ["coordinator agent"],
        },
        {"key": "subagent", "name": "Subagent", "kind": "claude", "type": "actor", "icons": ["subagent"]},
        {
            "key": "hook-pre-tool-use",
            "name": "PreToolUse hook",
            "kind": "claude",
            "type": "system",
            "icons": ["before-tool"],
        },
        {
            "key": "hook-post-tool-use",
            "name": "PostToolUse hook",
            "kind": "claude",
            "type": "system",
            "icons": ["after-tool"],
        },
        {
            "key": "agent-tool",
            "name": "Agent tool",
            "kind": "claude",
            "type": "system",
            "icons": ["delegate"],
        },
        {
            "key": "claude-md-project",
            "name": "Project CLAUDE.md",
            "kind": "claude",
            "type": "artifact",
            "icons": ["file"],
            "aliases": ["root claude.md"],
        },
        {
            "key": "template-file",
            "name": "Template file",
            "kind": "scene",
            "type": "artifact",
            "icons": ["file", "note", "copy"],
            "aliases": ["prompt template files"],
        },
        {
            "key": "delegate",
            "name": "Delegate",
            "kind": "action",
            "icons": ["delegate"],
            "aliases": ["spawn a subagent"],
        },
    ]
}

# From 6b0da10b0812eafe54e025c7: the cast with the icons the old icon step picked.
CAST = [
    entity("e1", "Coordinator Agent", "actor"),
    entity("e2", "Synthesis Subagent", "actor"),
    entity("e3", "Report-Generation Subagent", "actor"),
    entity("e6", "PreToolUse Hook"),
    entity("e7", "PostToolUse Hook"),
    entity("e8", "Agent Tool"),
    entity("e10", "Research Report", "artifact"),
]
PICKS = QuestionIcons(
    question="idea",
    answers=["system-prompt", "example", "stop", "bug"],
    entities={
        "e1": "coordinator",
        "e2": "subagent",
        "e3": "agent",
        "e6": "hook",
        "e7": "hook",
        "e8": "tool",
        "e10": "report",
    },
    actions={"ev1": "delegate"},
)


def drawn(links=()):
    catalog = ec.catalog_of(CATALOG)
    resolved = ec.resolve(catalog, [EntityLink(**link) for link in links], CAST)
    return resolved, ec.cast_icons(CAST, resolved, PICKS)


def node(id, label, icon, *refs):
    return FlowNode(
        id=id,
        type="process",
        label=label,
        entity_ids=list(refs),
        icon=icon,
        condition_id="",
        source_status="explicit",
        is_question=False,
        added=False,
    )


def test_matching_is_by_whole_name_after_normalizing_and_by_side():
    catalog = ec.catalog_of(CATALOG)
    assert catalog.match("  PreToolUse Hook ").key == "hook-pre-tool-use"
    assert catalog.match("Coordinator Agent").key == "coordinator"
    # No substring guessing: a role that mentions a feature is not that feature.
    assert catalog.match("Synthesis Subagent") is None
    # Events match actions only, cast members never do.
    assert catalog.match("spawn a subagent") is None
    assert catalog.match("Spawn a subagent", action=True).key == "delegate"
    assert ec.catalog_of(None) is ec.EMPTY and ec.catalog_of({"entities": [{"key": 1}]}) is ec.EMPTY


def test_a_link_counts_while_the_member_keeps_its_name():
    resolved, icons = drawn(
        [
            {"ref": "e3", "name": "Report-Generation Subagent", "key": "subagent"},
            {"ref": "e2", "name": "Another name", "key": "subagent"},
        ]
    )
    assert resolved["e3"].key == "subagent" and icons["e3"] == "subagent"
    # The decomposition renamed e2 since it was linked: the link no longer counts, and
    # unlinked it gives way to the icon the linked subagent holds (link it to fix that).
    assert "e2" not in resolved and icons["e2"] == "actor"
    # A link to an action is never a cast member's.
    resolved, _ = drawn([{"ref": "e10", "name": "Research Report", "key": "delegate"}])
    assert "e10" not in resolved


def test_claude_entities_take_their_icon_the_rest_keep_the_stored_pick():
    resolved, icons = drawn()
    assert {r: e.key for r, e in resolved.items()} == {
        "e1": "coordinator",
        "e6": "hook-pre-tool-use",
        "e7": "hook-post-tool-use",
        "e8": "agent-tool",
    }
    assert (icons["e6"], icons["e7"], icons["e8"]) == ("before-tool", "after-tool", "delegate")
    assert (icons["e3"], icons["e10"]) == ("agent", "report")


def test_a_scene_class_or_an_unlinked_member_gives_way_to_a_claude_entity_s_icon():
    cast = [
        entity("e1", "Root CLAUDE.md", "artifact"),
        entity("e2", "Prompt Template Files", "artifact"),
        entity("e3", "Draft", "artifact"),
        entity("e4", "Notes", "artifact"),
    ]
    picks = QuestionIcons(entities={"e3": "file", "e4": "note"})
    catalog = ec.catalog_of(CATALOG)
    resolved = ec.resolve(catalog, [], cast)
    icons = ec.cast_icons(cast, resolved, picks)
    assert icons["e1"] == "file"
    # The scene class's next icon; an unlinked member's next type alternate that no
    # catalog key holds (it may share one with another unlinked member, as before).
    assert icons["e2"] == "note" and resolved["e2"].key == "template-file"
    assert icons["e3"] == "report" and icons["e4"] == "report"


def test_a_node_drawing_a_member_takes_its_icon_a_verb_node_keeps_its_own():
    _, icons = drawn()
    before = {e.id: ec.old_icon(e, PICKS) for e in CAST}
    nodes = ec.node_icons(
        [
            node("n2", "PreToolUse hook runs before the spawn", "hook", "e6", "e8"),
            node("m2", "Coordinator delegates to search and document subagents", "delegate", "e1"),
            node("s1", "Coordinator calls Agent tool to spawn", "tool", "e1", "e8"),
            node("n3", "Report-generation spawn without findings artifact?", "validate", "e3"),
        ],
        icons,
        before,
    )
    # The node drew the hook with the hook's old pick: it shows the catalog's icon now.
    assert [n.icon for n in nodes] == ["before-tool", "delegate", "delegate", "validate"]
    # Never the subject of the label: the coordinator's node keeps its verb.
    assert nodes[1].icon != "coordinator" and nodes[2].icon != "coordinator"


def test_an_answer_keeps_its_pick_unless_the_pick_drew_a_member_whose_icon_changed():
    resolved, icons = drawn()
    before = {e.id: ec.old_icon(e, PICKS) for e in CAST}
    components = [["e1", "e2", "e3"], ["e1"], ["e6", "e8", "e3"], ["e7", "e8", "e1"]]
    picks = PICKS.model_copy(update={"answers": ["system-prompt", "coordinator", "hook", "stop"]})
    answers = ec.answer_icons(components, resolved, icons, picks, before)
    # A: what it proposes, kept. B: the coordinator still shows its pick, kept. C: the
    # pick drew the PreToolUse hook (its old pick): the hook's icon now. D: "stop" drew
    # no member, kept, though PostToolUse is a catalog entity only D names.
    assert answers == ["system-prompt", "coordinator", "before-tool", "stop"]
    # Without a pick (a question decomposed after the icon step went), a catalog
    # component only this answer names tells the card apart.
    none = PICKS.model_copy(update={"answers": []})
    assert ec.answer_icons(components, resolved, icons, none, before)[3] == "after-tool"
    # Never another answer's icon while there is a way out.
    same = QuestionIcons(answers=["plan", "plan"])
    assert ec.answer_icons([["e9"], ["e8"]], {}, {"e9": "x", "e8": "y"}, same) == ["plan", "y"]


def test_a_member_still_showing_the_icon_keeps_the_node_or_answer_as_it_is():
    icons, before = {"e1": "plan", "e2": "file"}, {"e1": "plan", "e2": "plan"}
    # e2 moved off "plan" (plan mode, e1, holds it) but e1 still shows it.
    assert ec.redrawn("plan", ["e1", "e2"], icons, before) is None
    assert ec.redrawn("plan", ["e2"], icons, before) == "file"
    question = node("q", "Which workflow?", "plan", "e2").model_copy(update={"is_question": True})
    assert ec.node_icons([question], icons, before)[0].icon == "plan"


def test_the_question_icon_is_never_an_answer_card_s():
    resolved, icons = drawn()
    assert ec.question_icon(PICKS, ["e1", "e10"], resolved, icons, ["system-prompt"]) == "idea"
    clash = QuestionIcons(question="stop")
    assert ec.question_icon(clash, ["e1", "e10"], resolved, icons, ["stop"]) == "coordinator"
    assert ec.question_icon(clash, ["e1"], resolved, icons, ["stop", "coordinator"]) == "stop"
    assert ec.question_icon(QuestionIcons(), [], {}, {}, []) == "idea"


def test_actions_take_their_class_icon_else_the_stored_pick():
    event = SimpleNamespace(id="ev1", name="Spawn report generation before synthesis returns")
    assert ec.action_icon(event, {}, PICKS) == "delegate"
    assert ec.action_icon(SimpleNamespace(id="ev9", name="x"), {}, PICKS) == "action"
    linked = ec.resolve(
        ec.catalog_of(CATALOG), [EntityLink(ref="ev1", name=event.name, key="delegate")], [event], action=True
    )
    assert linked["ev1"].key == "delegate"


# --- the push rules ----------------------------------------------------------------


def catalog(*entities):
    return EntityCatalog.model_validate({"entities": list(entities)})


def test_a_well_formed_catalog_has_no_faults():
    assert rules.entity_catalog_faults(EntityCatalog.model_validate(CATALOG)) == []


def test_catalog_faults():
    faults = rules.entity_catalog_faults(
        catalog(
            {"key": "Bad Key", "name": "x", "kind": "scene", "icons": ["nope"]},
            {"key": "a", "name": "Hook", "kind": "claude", "icons": ["hook", "tool"]},
            {"key": "a", "name": "Other", "kind": "scene", "icons": ["file", "file"]},
            {"key": "d", "name": "hook", "kind": "scene", "icons": ["file"]},
            # The same spelling for an action is fine: events match apart from the cast.
            {"key": "b", "name": "Hook", "kind": "action", "icons": ["hook"]},
            {"key": "c", "name": "c", "kind": "scene", "icons": []},
        )
    )
    text = "\n".join(faults)
    for expected in (
        "not a kebab-case slug",
        "'nope' is not in the icon catalog",
        "has one icon",
        "key used twice",
        "'hook' also names 'a'",
        "listed twice",
        "no icon",
    ):
        assert expected in text, expected
    assert "'b'" not in text


def test_link_faults():
    known = {"q1", "q2"}
    links = [
        PushedLinkedQuestion(
            question_id="q1",
            entities=[
                EntityLink(ref="e1", name="PreToolUse Hook", key="hook-pre-tool-use"),
                EntityLink(ref="e1", name="PreToolUse Hook", key="hook-pre-tool-use"),
                EntityLink(ref="e2", name="Spawn", key="delegate"),
                EntityLink(ref="ev1", name="x", key="subagent"),
                EntityLink(ref="e3", name="y", key="nope"),
            ],
        ),
        PushedLinkedQuestion(question_id="q9", entities=[]),
    ]
    text = "\n".join(rules.entity_link_faults(links, EntityCatalog.model_validate(CATALOG), known))
    for expected in (
        "e1 is linked twice",
        "e2 ('Spawn') cannot be a action",
        "ev1 ('x') cannot be a claude",
        "links to 'nope'",
        "q9: the bank has no such question",
    ):
        assert expected in text, expected


def test_two_claude_entities_linked_in_one_card_may_not_share_an_icon():
    shared = EntityCatalog.model_validate(
        {
            "entities": [
                {"key": "hook", "name": "Hook", "kind": "claude", "icons": ["hook"]},
                {"key": "hook-stop", "name": "Stop hook", "kind": "claude", "icons": ["hook"]},
            ]
        }
    )
    links = [
        PushedLinkedQuestion(
            question_id="q1",
            entities=[
                EntityLink(ref="e1", name="Hook", key="hook"),
                EntityLink(ref="e2", name="Stop hook", key="hook-stop"),
            ],
        )
    ]
    assert "share the icon 'hook'" in "\n".join(rules.entity_link_faults(links, shared, {"q1"}))
