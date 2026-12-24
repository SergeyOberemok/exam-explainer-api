"""`scripts/link_entities.py`: links kept, matched, proposed or stale, and what the cards
draw (COLLISION, CLASH, SPLIT)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def script():
    spec = importlib.util.spec_from_file_location("link_entities", ROOT / "scripts" / "link_entities.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CATALOG = {
    "entities": [
        {
            "key": "hook-pre-tool-use",
            "name": "PreToolUse hook",
            "kind": "claude",
            "type": "system",
            "icons": ["before-tool"],
            "aliases": [],
            "summary": "",
        },
        {
            "key": "claude-md-project",
            "name": "Project CLAUDE.md",
            "kind": "claude",
            "type": "artifact",
            "icons": ["file"],
            "aliases": ["root claude.md"],
            "summary": "",
        },
        {
            "key": "template-file",
            "name": "Template file",
            "kind": "scene",
            "type": "artifact",
            "icons": ["file", "note"],
            "aliases": [],
            "summary": "",
        },
        {
            "key": "delegate",
            "name": "Delegate",
            "kind": "action",
            "type": "",
            "icons": ["delegate"],
            "aliases": ["spawns a subagent"],
            "summary": "",
        },
    ]
}


def m(ref, name, icon, entity="", aliases=()):
    return {
        "ref": ref,
        "name": name,
        "type": "artifact",
        "aliases": list(aliases),
        "description": "",
        "scene": True,
        "icon": icon,
        "entity": entity,
    }


def vault(tmp_path, links):
    v = tmp_path / "vault"
    (v / "raw").mkdir(parents=True)
    (v / "Questions").mkdir()
    (v / "Wiki").mkdir()
    (v / "Wiki" / "entities.json").write_text(json.dumps(CATALOG), encoding="utf-8")
    (v / "Wiki" / "entity_links.json").write_text(json.dumps({"questions": links}), encoding="utf-8")
    game = {
        "cast": [
            m("e1", "Root CLAUDE.md", "file", "claude-md-project"),
            m("e2", "Prompt Template Files", "file"),  # the collision
            m("e3", "PreToolUse Hook", "before-tool", "hook-pre-tool-use"),
            m("e4", "Style guide", "note", aliases=["Template file"]),
            m("e5", "Renamed thing", "object"),
        ],
        "actions": [{"ref": "ev1", "name": "Spawns a subagent", "icon": "delegate", "entity": "delegate"}],
    }
    (v / "raw" / "q1.json").write_text(json.dumps({"id": "q1", "game": game}), encoding="utf-8")
    (v / "raw" / "_entities.json").write_text("{}", encoding="utf-8")  # not a question
    return v


def test_statuses_reports_and_write(tmp_path, capsys):
    links = {
        "q1": [
            {"ref": "e2", "name": "Prompt Template Files", "key": "template-file"},
            {"ref": "e5", "name": "Old name", "key": "template-file"},
        ]
    }
    v = vault(tmp_path, links)
    mod = script()
    assert mod.main([str(v), "--no-vectors", "--check"]) == 1
    out = capsys.readouterr().out
    assert "STALE    q1 e5 link for 'Old name' -> template-file (now 'Renamed thing')" in out
    # A member's own alias is not what compose reads: proposed as a link.
    assert "PROPOSE  q1 e4 'Style guide' -> template-file" in out
    assert "UNLINKED    1 entity renamed thing" in out
    assert "COLLISION q1 'file': Root CLAUDE.md / Prompt Template Files" in out
    assert "linked=1 matched=3 proposed=1 unlinked=1 stale=1 collision=1" in out

    assert mod.main([str(v), "--no-vectors", "--write"]) == 0
    written = json.loads((v / "Wiki" / "entity_links.json").read_text(encoding="utf-8"))
    assert written["questions"]["q1"] == [
        {"ref": "e2", "name": "Prompt Template Files", "key": "template-file"},
        {"ref": "e4", "name": "Style guide", "key": "template-file"},
    ]
    capsys.readouterr()
    assert mod.main([str(v), "--no-vectors", "--write"]) == 0
    assert "UNCHANGED" in capsys.readouterr().out


def test_clash_and_split_are_reported():
    mod = script()
    raw = {
        "q": {
            "cast": [
                m("e1", "Root CLAUDE.md", "file", "claude-md-project"),
                m("e2", "Prompt Template", "file", "template-file"),
                m("e3", "Other Template", "note", "template-file"),
            ],
            "actions": [],
        }
    }
    drawn = mod.drawn_report(raw, CATALOG)
    assert drawn["clash"] == [("q", "file", ["claude-md-project", "template-file"])]
    assert drawn["split"] == [("q", "template-file", ["Other Template", "Prompt Template"])]
    # A scene class drawn with a Claude entity's icon is a collision too (compose moves
    # it to an alternate, so it shows only when the alternates ran out).
    assert drawn["collision"] == [("q", "file", "Root CLAUDE.md", "Prompt Template")]
