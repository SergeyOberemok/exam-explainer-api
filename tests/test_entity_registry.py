"""The canonical Claude entities (`entity_registry.py`)."""

from claude_exam.api.entity_registry import ENTITIES, match
from claude_exam.api.icon_catalog import ICON_KEYS, KEY_PATTERN, PICKABLE
from claude_exam.api.text import normalize


def test_entries_are_well_formed():
    keys = [e.key for e in ENTITIES]
    assert len(keys) == len(set(keys)) > 50
    assert all(KEY_PATTERN.match(k) for k in keys)
    assert all(e.icon in ICON_KEYS and e.name and e.type for e in ENTITIES)


def test_a_spelling_names_one_entity_only():
    seen: dict[str, str] = {}
    for e in ENTITIES:
        for spelling in (e.name, *e.aliases):
            assert seen.setdefault(normalize(spelling), e.key) == e.key, spelling


def test_matching_is_by_whole_name_after_normalizing():
    assert match("Root CLAUDE.md").key == "claude-md-project"
    assert match("  `max_tokens` ").key == "max-tokens"
    assert match("PreToolUse Hook").key == "hook-pre-tool-use"
    # No substring guessing: a role that mentions a feature is not that feature.
    assert match("Support Agent") is None
    assert match("Web Search Subagent") is None
    assert match("CLAUDE.md conventions") is None


def test_things_a_question_sets_side_by_side_have_different_icons():
    def icon(name):
        return match(name).icon

    pairs = [
        ("project claude.md", "user claude.md"), ("project claude.md", "claude.local.md"),
        ("user claude.md", "claude.local.md"), ("root claude.md", "directory claude.md"),
        ("root claude.md", "path-scoped rule file"), ("pretooluse hook", "posttooluse hook"),
        ("plan mode", "acceptedits mode"), ("acceptedits mode", "dontask mode"),
        ("bypasspermissions mode", "default mode"), ("/compact", "/clear"),
        ("edit tool", "write tool"), ("read", "grep"), ("glob", "grep"), ("bash", "claude code"),
        ("claude opus 5.5", "claude sonnet 5.5"), ("claude haiku 5.5", "claude sonnet 5.5"),
        ("claude sonnet 4.5", "claude sonnet 5.5"), ("project settings", "user settings"),
        ("local settings", "managed settings"), ("max_tokens", "stop_reason"),
        ("adaptive thinking", "extended thinking"), ("effort setting", "temperature"),
        ("prompt caching", "cache breakpoint"), ("structured outputs", "json schema"),
        ("claude --continue", "claude --resume"), ("claude --resume", "fork_session"),
        ("allowedtools", "disallowedtools"), ("messages api", "files api"),
        ("project skill", "personal skill"), ("cache breakpoint", "top-level cache_control"),
        ("local stdio mcp server", "remote mcp server"), ("message batch", "message batches api"),
        ("python sdk", "claude agent sdk"), ("userpromptsubmit hook", "hook"), ("agentdefinition", ".mcp.json"),
    ]
    assert [p for p in pairs if icon(p[0]) == icon(p[1])] == []


def test_the_registry_only_icons_are_used():
    unpicked = ICON_KEYS - {i.key for i in PICKABLE}
    assert unpicked <= {e.icon for e in ENTITIES}
