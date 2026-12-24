"""The stdlib vault scripts (scripts/qlib and the scripts on it), on a temporary vault."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from qlib import vault as vault_files
from qlib.capability_map import load_capability_map
from qlib.notes import default_tags, parse_old, render_template, validate
from qlib.pages import replace_generated
from qlib.text import md
from qlib.vault import DEFAULT_VAULT, REPO_ROOT, default_vault

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TEMPLATE = SCRIPTS / "vault_skeleton" / "Templates" / "Question_Template.md"


def run(script, *args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / script), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


CATALOG = {
    "company": "Copperline",
    "company_intro": "A shop.",
    "stages": [
        {"key": "design", "title": "Design", "description": "choosing"},
        {"key": "incident", "title": "Incident", "description": "fixing"},
    ],
    "scenarios": [
        {
            "key": "support",
            "title": "The Front Desk",
            "district": "Desk",
            "intro": "Support wants an agent. More.",
            "outro": "Done.",
        }
    ],
    "objectives": [
        {
            "key": "review",
            "section": "Prompts",
            "title": "Independent review",
            "statement": "Use a fresh reviewer.",
        },
        {"key": "human", "section": "Prompts", "title": "Human review", "statement": "Escalate."},
    ],
}


def record(qid="6b0da10b0812eafe54e025c0", minimal=False):
    d = {
        "id": qid,
        "source": "practice-1.json",
        "section": "Domain 4: Prompt Engineering",
        "assessment_type": "multiple-choice",
        "folder": "Prompt and Context Engineering",
        "scenario": {"key": "support", "title": "The Front Desk", "paragraph": "You build an agent."},
        "stem": "The agent approves its own refunds. Which change catches flawed decisions?",
        "question": "...",
        "answers": [
            {"letter": "a", "text": "Confidence score", "feedback": "Miscalibrated.", "correct": False},
            {"letter": "b", "text": "Separate reviewer", "feedback": "Fresh context.", "correct": True},
        ],
        "correct_response": ["b"],
        "explanation": "Self-review is anchored.",
        "related_lectures": [],
        "objectives": {
            "keys": [{"key": "review", "title": "Independent review"}],
            "level": "analyze",
            "difficulty": 3,
            "tempting": [],
            "distractors": [
                {
                    "answer": "a",
                    "misconception": "Confidence is reliable.",
                    "confused_with": "human",
                    "confused_with_title": "Human review",
                }
            ],
        },
        "story": {
            "scenario": "support",
            "stage": "incident",
            "order": 1003,
            "beat": "Audits find bad refunds.",
            "win": "Refunds are caught.",
            "fail": "Bad refunds go out.",
        },
        "game": {
            "briefing": [{"role": "current_state", "text": "Agent re-checks itself."}],
            "ask": "Which change catches flawed decisions?",
            "map_mermaid": 'flowchart TD\n  n1(["Start"])\n  n1 --> n2{"Which?"}',
            "rule": "Review needs independence.",
            "answer_requirements": ["Reviewer without the conversation"],
            "resolution_mermaid": "",
            "outcomes": [
                {
                    "answer": "a",
                    "label": "Confidence gate",
                    "verdict": "wrong",
                    "impact": "failure",
                    "consequence": "Bad refunds pass.",
                    "reason": "",
                    "gaps": ["self-assessed"],
                    "beats": [{"kind": "action", "text": "Add a score."}],
                    "finding": "Miscalibrated.",
                    "next_move": "Look.",
                    "steps_mermaid": 'flowchart TD\n  n1(["Score"])\n  n1 --> n2(["Gate"])',
                },
                {
                    "answer": "b",
                    "label": "Fresh reviewer",
                    "verdict": "correct",
                    "impact": "success",
                    "consequence": "Caught.",
                    "reason": "",
                    "gaps": [],
                    "beats": [],
                    "finding": "",
                    "next_move": "",
                },
            ],
        },
    }
    if minimal:
        d.update(
            objectives=None,
            game=None,
            story=None,
            scenario={"key": None, "title": None, "paragraph": "Unknown."},
        )
    return d


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    assert run("init_vault.py", v).returncode == 0
    (v / "raw" / "_catalog.json").write_text(json.dumps(CATALOG), encoding="utf-8")
    return v


def write_raw(vault, *records):
    for d in records:
        (vault / "raw" / f"{d['id']}.json").write_text(json.dumps(d), encoding="utf-8")


def test_vault_path_comes_from_the_environment_then_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("VAULT_PATH", raising=False)
    monkeypatch.setattr(vault_files, "ENV_FILE", str(tmp_path / ".env"))
    assert default_vault() == DEFAULT_VAULT  # no .env

    env = tmp_path / ".env"
    env.write_text("DATABASE_URL=x\nVAULT_PATH=\n", encoding="utf-8-sig")
    assert default_vault() == DEFAULT_VAULT  # empty counts as unset

    spaced = tmp_path / "my vault #1"
    env.write_text(f'VAULT_PATH="{spaced}"  # mine\n', encoding="utf-8")
    assert default_vault() == str(spaced)

    env.write_text("# VAULT_PATH=no\nVAULT_PATH=../elsewhere # note\n", encoding="utf-8")
    assert default_vault() == str(Path(REPO_ROOT).parent / "elsewhere")

    monkeypatch.setenv("VAULT_PATH", str(tmp_path / "from-env"))
    assert default_vault() == str(tmp_path / "from-env")


def test_scripts_use_vault_path_without_an_argument(tmp_path, monkeypatch):
    v = tmp_path / "vault"
    monkeypatch.setenv("VAULT_PATH", str(v))
    assert run("init_vault.py").returncode == 0  # -I keeps ordinary environment variables
    write_raw(v, record())
    created = run("new_from_raw.py")
    assert created.returncode == 0 and "created=1" in created.stdout, created.stdout + created.stderr


@pytest.mark.parametrize("minimal", [False, True])
def test_template_renders_without_leftover_placeholders(minimal):
    d = record(minimal=minimal)
    assert validate(d) is None
    out = render_template(TEMPLATE.read_text(encoding="utf-8"), d, "Title", default_tags(d), None)
    assert "{{" not in out and "<!--" not in out
    if minimal:
        assert "## Play-through" not in out and 'chapter: ""' in out
    else:
        assert 'chapter: "[[The Front Desk]]"' in out and '  - "[[Independent review]]"' in out
        assert "```mermaid\nflowchart TD" in out and "> [!failure]- a. Confidence gate (failure)" in out
        assert "confused with [[Human review]]" in out
        # Each answer's steps open its strategy callout; an answer without steps has none.
        a = out.index("> [!failure]- a. Confidence gate (failure)\n")
        assert (
            out[a:]
            .split("\n", 1)[1]
            .startswith(
                '> **What this option claims to do:**\n> ```mermaid\n> flowchart TD\n>   n1(["Score"])\n>   n1 --> n2(["Gate"])\n> ```\n>\n> - *action*: Add a score.'
            )
        )
        assert out.count("```mermaid") == 2  # the map and a's steps; b has none
    assert "oadmap" not in out


def test_parse_old_reads_tags_and_rating():
    text = (
        "---\ntags:\n  - x\nrating: 70\n---\n# T\nSee [[Elsewhere]]\n##### References\n"
        "https://docs\n\n##### Notes\n- **2026-12-01**: compare with [[Other card]]\n"
    )
    assert parse_old(text) == (["x"], 70)
    assert parse_old("# no frontmatter\n") == ([], None)


def test_replace_generated_keeps_text_around_the_region():
    page = replace_generated("# T\n\nintro\n", "v1")
    page = page + "\n## Synthesis\nmine\n"
    again = replace_generated(page, "v2")
    assert "v2" in again and "v1" not in again and again.endswith("## Synthesis\nmine\n") and "intro" in again


def test_unknown_flag_is_refused(vault):
    for script in (
        "new_from_raw.py",
        "import_raw.py",
        "backfill_props.py",
        "normalize_tags.py",
        "build_wiki.py",
    ):
        result = run(script, vault, "--dryrun")
        assert result.returncode != 0 and "unknown option --dryrun" in result.stderr, script


def test_new_notes_then_wiki_is_idempotent_and_keeps_synthesis(vault):
    write_raw(vault, record(), record("6b0da10b0812eafe54e025c1", minimal=True))
    created = run("new_from_raw.py", vault)
    assert created.returncode == 0, created.stdout + created.stderr
    assert "created=2" in created.stdout
    assert run("new_from_raw.py", vault, "--only", "nope").returncode != 0

    first = run("build_wiki.py", vault)
    assert first.returncode == 0, first.stdout + first.stderr
    chapter = vault / "Wiki" / "Chapters" / "The Front Desk.md"
    objective = (vault / "Wiki" / "Objectives" / "Independent review.md").read_text(encoding="utf-8")
    assert "### Incident" in chapter.read_text(encoding="utf-8")
    assert "Confidence is reliable." in objective
    assert "Mistaken for this objective" in (vault / "Wiki" / "Objectives" / "Human review.md").read_text(
        encoding="utf-8"
    )
    log = (vault / "log.md").read_text(encoding="utf-8")

    chapter.write_text(chapter.read_text(encoding="utf-8") + "\nClaude's own note.\n", encoding="utf-8")
    second = run("build_wiki.py", vault)
    assert "changed=0" in second.stdout
    assert (vault / "log.md").read_text(encoding="utf-8") == log  # nothing changed, nothing logged
    assert "Claude's own note." in chapter.read_text(encoding="utf-8")

    rerender = run("import_raw.py", vault, "--dry-run")
    assert rerender.returncode == 0 and "matched=2" in rerender.stdout, rerender.stdout + rerender.stderr


def test_import_raw_only_rerenders_the_named_notes(vault):
    first, second = record(), record("6b0da10b0812eafe54e025c1", minimal=True)
    write_raw(vault, first, second)
    assert run("new_from_raw.py", vault).returncode == 0
    notes = sorted((vault / "Questions").rglob("*.md"))
    for note in notes:  # hand markup a full re-render would drop
        note.write_text(note.read_text(encoding="utf-8") + "\nhand-made line\n", encoding="utf-8")

    result = run("import_raw.py", vault, "--only", first["id"])
    assert result.returncode == 0 and "matched=1" in result.stdout, result.stdout + result.stderr
    kept = [n for n in notes if "hand-made line" in n.read_text(encoding="utf-8")]
    assert len(kept) == 1  # only the other note was left alone

    missing = run("import_raw.py", vault, "--only", f"{first['id']},6b0da10b0812eafe54e02599")
    assert missing.returncode != 0 and "no raw file for" in missing.stderr


def test_a_note_shows_the_analogy_payoff_under_the_rule_only_when_there_is_one(vault):
    with_payoff, without = record(), record("6b0da10b0812eafe54e025c1")
    with_payoff["game"]["analogy"] = "So the second cook gets the recipe card too: a fresh reviewer."
    write_raw(vault, with_payoff, without)
    assert run("new_from_raw.py", vault).returncode == 0
    texts = [n.read_text(encoding="utf-8") for n in sorted((vault / "Questions").rglob("*.md"))]
    shown = [t for t in texts if "**Analogy:** So the second cook gets the recipe card too" in t]
    assert len(shown) == 1 and "**Rule:** Review needs independence." in shown[0]
    assert sum("**Analogy:**" in t for t in texts) == 1


def test_build_wiki_refreshes_the_counts_in_an_existing_pages_frontmatter(vault):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault).returncode == 0
    assert run("build_wiki.py", vault).returncode == 0
    chapter = vault / "Wiki" / "Chapters" / "The Front Desk.md"
    assert "questions: 1\n" in chapter.read_text(encoding="utf-8")
    chapter.write_text(
        chapter.read_text(encoding="utf-8").replace("---\n\n#", "mine: kept\n---\n\n#", 1), encoding="utf-8"
    )

    second = record(SECOND)
    second["question"] += " Another one."  # a distinct question in the same chapter
    write_raw(vault, second)
    assert run("new_from_raw.py", vault).returncode == 0
    assert run("build_wiki.py", vault).returncode == 0
    text = chapter.read_text(encoding="utf-8")
    assert "questions: 2\n" in text and "questions: 1\n" not in text
    assert "mine: kept\n" in text
    assert "changed=0" in run("build_wiki.py", vault).stdout


def test_build_wiki_refuses_a_note_named_like_a_page(vault):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault, "--title", f"{record()['id']}=Human review").returncode == 0
    # new_from_raw sees the clash and adds the id's tail, so no note is named "Human review".
    assert not (vault / "Questions" / "Prompt and Context Engineering" / "Human review.md").exists()
    note = next((vault / "Questions").rglob("*.md"))
    note.rename(note.with_name("Human review.md"))
    result = run("build_wiki.py", vault)
    assert result.returncode != 0 and "Human review" in result.stdout


SECOND = "6b0da10b0812eafe54e025c1"


def write_problems(vault, problems):
    (vault / "Wiki" / "problems.json").write_text(json.dumps({"problems": problems}), encoding="utf-8")


def note_of(vault, qid):
    return next(p.stem for p in (vault / "Questions").rglob("*.md") if qid in p.read_text(encoding="utf-8"))


def test_problem_hubs_link_their_questions_and_are_idempotent(vault):
    write_raw(vault, record(), record(SECOND, minimal=True))
    assert run("new_from_raw.py", vault).returncode == 0
    write_problems(
        vault,
        [
            {
                "title": "Self-review misses its own mistakes",
                "summary": "A model judging itself.",
                "questions": [record()["id"]],
                "see": ["Independent review"],
            }
        ],
    )
    first = run("build_wiki.py", vault)
    assert first.returncode == 0, first.stdout + first.stderr
    hub = (vault / "Wiki" / "Problems" / "Self-review misses its own mistakes.md").read_text(encoding="utf-8")
    note, other = note_of(vault, record()["id"]), note_of(vault, SECOND)
    assert 'type: "problem"' in hub and "questions: 1" in hub and "A model judging itself." in hub
    assert f"- [[{note}]] · hard · The Front Desk: " in hub and f"[[{other}]]" not in hub
    assert "## Objectives involved\n- Independent review: 1" in hub
    assert "## Chapters\n- The Front Desk: 1" in hub and "See also: Independent review" in hub
    assert "## Synthesis" in hub
    generated = hub.split("<!-- generated:start", 1)[1].split("<!-- generated:end", 1)[0]
    assert re.findall(r"\[\[([^\]]+)\]\]", generated) == [note]  # a hub links only its questions
    index = (vault / "index.md").read_text(encoding="utf-8")
    assert "- [[Self-review misses its own mistakes]] (1 questions): A model judging itself." in index
    assert [ln for ln in first.stdout.splitlines() if ln.startswith("UNGROUPED")] == [f"UNGROUPED  {other}"]

    assert "changed=0" in run("build_wiki.py", vault).stdout

    write_problems(vault, [{"title": "Renamed problem", "questions": [record()["id"], SECOND]}])
    third = run("build_wiki.py", vault)
    assert third.returncode == 0, third.stdout + third.stderr
    assert "STALE  Wiki/Problems/Self-review misses its own mistakes.md" in third.stdout
    assert "UNGROUPED" not in third.stdout
    assert (vault / "Wiki" / "Problems" / "Self-review misses its own mistakes.md").exists()  # never deleted


def test_init_vault_sets_up_the_graph_view(vault):
    graph = json.loads((vault / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
    queries = [g["query"] for g in graph["colorGroups"]]
    assert queries[0] == "path:Wiki/Problems/" and 'path:"Questions/Agents and Workflows/"' in queries
    assert "index|log|CLAUDE|Wiki\\/Misconceptions" in graph["search"]
    assert "path:Wiki/Entities/" in queries and "-path:Wiki/Entities/" in graph["search"]


def test_no_problems_file_means_no_hubs(vault):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault).returncode == 0
    result = run("build_wiki.py", vault)
    assert result.returncode == 0 and "UNGROUPED" not in result.stdout
    assert not (vault / "Wiki" / "Problems").exists()
    assert "## Problems" not in (vault / "index.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "problems, message",
    [
        (
            [{"title": "Ghost", "questions": ["6b0da10b0812eafe54e025ff"]}],
            "no raw question 6b0da10b0812eafe54e025ff",
        ),
        ([{"title": "Bad: title?", "questions": ["6b0da10b0812eafe54e025c0"]}], "a title may not hold"),
        (
            [
                {"title": "Twice", "questions": ["6b0da10b0812eafe54e025c0"]},
                {"title": "twice", "questions": ["6b0da10b0812eafe54e025c0"]},
            ],
            "title used twice",
        ),
        ([{"title": "Empty", "questions": []}], "non-empty list"),
    ],
)
def test_bad_problems_file_writes_nothing(vault, problems, message):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault).returncode == 0
    write_problems(vault, problems)
    result = run("build_wiki.py", vault)
    assert result.returncode != 0 and message in result.stdout, result.stdout + result.stderr
    assert not (vault / "index.md").exists() and not (vault / "Wiki" / "Problems").exists()


def test_problem_named_like_a_question_note_is_refused(vault):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault).returncode == 0
    note = note_of(vault, record()["id"])
    write_problems(vault, [{"title": note, "questions": [record()["id"]]}])
    result = run("build_wiki.py", vault)
    assert result.returncode != 0 and note in result.stdout


@pytest.mark.parametrize(
    "domains, relations, error",
    [
        (
            [
                {
                    "key": ["not", "a", "slug"],
                    "title": "X",
                    "capabilities": [{"title": "c", "problems": ["p"]}],
                }
            ],
            [],
            "must be a slug",
        ),
        (
            [
                {"key": "a", "title": "X", "capabilities": [{"title": "c", "problems": ["p"]}]},
                {"key": "b", "title": "x", "capabilities": [{"title": "c", "problems": ["q"]}]},
            ],
            [],
            "title 'x' used twice",
        ),
        (None, [{"source": "a", "target": "a"}], "cannot build on itself"),
        (None, [{"source": "a", "target": "b"}, {"source": "a", "target": "b"}], "listed twice"),
        (None, [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}], "opposite relation"),
    ],
)
def test_a_malformed_capability_map_is_reported_not_raised(tmp_path, domains, relations, error):
    two = [
        {"key": "a", "title": "A", "capabilities": [{"title": "c", "problems": ["p"]}]},
        {"key": "b", "title": "B", "capabilities": [{"title": "c", "problems": ["q"]}]},
    ]
    (tmp_path / "Wiki").mkdir()
    (tmp_path / "Wiki" / "capability_map.json").write_text(
        json.dumps({"domains": domains or two, "relations": relations}), encoding="utf-8"
    )
    cmap, errors = load_capability_map(str(tmp_path))
    assert cmap is None and any(error in e for e in errors), errors


def test_md_escapes_tags_but_not_comparisons_or_code():
    assert md("Promise<Response> in </a> and a < b") == r"Promise\<Response> in \</a> and a < b"
    assert md("`<x>` and\n```\n<y>\n```\n<z>") == "`<x>` and\n```\n<y>\n```\n\\<z>"
    assert md(md("<example>")) == r"\<example>"


def test_notes_and_wiki_show_tags_in_prose_and_keep_mermaid(vault):
    d = record()
    d["stem"] = "Where do <example> tags go?"
    d["answers"][0]["text"] = "Inside <examples>"
    d["game"]["ask"] = ""
    d["game"]["map_mermaid"] = 'flowchart TD\n  a["x<br/>y"]'
    write_raw(vault, d)
    assert run("new_from_raw.py", vault).returncode == 0
    note = next((vault / "Questions").rglob("*.md")).read_text(encoding="utf-8")
    assert r"Where do \<example> tags go?" in note and r"Inside \<examples>" in note
    assert "x<br/>y" in note
    built = run("build_wiki.py", vault)
    assert built.returncode == 0, built.stdout + built.stderr
    assert r"Where do \<example> tags go?" in (vault / "index.md").read_text(encoding="utf-8")


def test_entity_pages_list_the_questions_whose_card_draws_them_and_restore_from_raw(vault):
    drawn = record()
    drawn["game"]["cast"] = [
        {
            "ref": "e1",
            "name": "Refund Reviewer",
            "type": "actor",
            "aliases": [],
            "description": "",
            "scene": True,
            "icon": "subagent",
            "entity": "subagent",
        }
    ]
    drawn["game"]["actions"] = [
        {
            "ref": "ev1",
            "name": "spawns the reviewer",
            "actor": "",
            "target": "",
            "icon": "delegate",
            "entity": "delegate",
        }
    ]
    write_raw(vault, drawn, record(SECOND, minimal=True))
    assert run("new_from_raw.py", vault).returncode == 0
    catalog = {
        "entities": [
            {
                "key": "subagent",
                "name": "Subagent",
                "kind": "claude",
                "type": "actor",
                "icons": ["subagent"],
                "aliases": [],
                "summary": "A Claude instance with its own context.",
            },
            {
                "key": "delegate",
                "name": "Delegate",
                "kind": "action",
                "type": "",
                "icons": ["delegate"],
                "aliases": [],
                "summary": "",
            },
            {
                "key": "mcp-json",
                "name": ".mcp.json",
                "kind": "claude",
                "type": "artifact",
                "icons": ["config-file"],
                "aliases": [],
                "summary": "",
            },
        ]
    }
    # Only in raw/ (a vault rebuilt from an export): restored first.
    (vault / "raw" / "_entities.json").write_text(json.dumps(catalog), encoding="utf-8")
    (vault / "raw" / "_entity_links.json").write_text(json.dumps({"questions": {}}), encoding="utf-8")
    first = run("build_wiki.py", vault)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "RESTORE Wiki/entities.json" in first.stdout.replace("\\", "/")
    assert (
        json.loads((vault / "Wiki" / "entities.json").read_text(encoding="utf-8"))["entities"]
        == catalog["entities"]
    )
    assert (vault / "Wiki" / "entity_links.json").exists()

    page = (vault / "Wiki" / "Entities" / "subagent.md").read_text(encoding="utf-8")
    note = note_of(vault, drawn["id"])
    assert 'type: "entity"' in page and 'aliases: ["Subagent"]' in page and "questions: 1" in page
    assert "# Subagent" in page and "A Claude instance with its own context." in page
    assert f"- [[{note}]] · hard: " in page and "(as Refund Reviewer)" in page
    assert "questions: 1" in (vault / "Wiki" / "Entities" / "delegate.md").read_text(encoding="utf-8")
    # Named by key: ".mcp.json" would be a hidden file.
    assert "questions: 0" in (vault / "Wiki" / "Entities" / "mcp-json.md").read_text(encoding="utf-8")
    assert "[[subagent|Subagent]] (1)" in (vault / "index.md").read_text(encoding="utf-8")
    assert "changed=0" in run("build_wiki.py", vault).stdout

    catalog["entities"].pop()
    (vault / "Wiki" / "entities.json").write_text(json.dumps(catalog), encoding="utf-8")
    assert "STALE  Wiki/Entities/mcp-json.md" in run("build_wiki.py", vault).stdout


EXPLAINER = {
    "fact": "A new session has no memory.",
    "tests": ["Is the check made without the old context?"],
    "options": [
        {"answer": "a", "results": [{"passes": False, "result": "Same session a|b"}]},
        {"answer": "b", "results": [{"passes": True, "result": "New session"}]},
    ],
    "trap": {"answer": "a", "shared": "Both add a check.", "difference": "Only one starts fresh."},
    "terms": [{"term": "session", "meaning": "One conversation."}],
    "ignore": [],
    "rule": "When an agent checks itself, use a fresh one.",
}


def test_a_note_explains_the_question_in_a_folded_callout_when_it_has_an_explainer(vault):
    tpl = TEMPLATE.read_text(encoding="utf-8")
    case = {
        "cause": "The agent reads its own reasons.",
        "if_wrong": [{"answer": "a", "then": "Refunds still pass."}],
    }
    note = render_template(tpl, {**record(), "explainer": EXPLAINER, "case": case}, "T", [], None)
    start = note.index("> [!tip]- In simple words")
    block = note[start : note.index("### Answer")].rstrip()
    assert note.index("### Question") < start
    assert all(line.startswith(">") for line in block.split("\n"))  # one callout, nothing outside the fold
    assert "**What is going on:** The agent reads its own reasons." in block
    assert "\n> | a | ❌ Same session a\\|b |\n> | **b** (correct) | ✅ New session |\n" in block
    assert "> - **a**: Refunds still pass." in block and "> - **session**: One conversation." in block
    assert "Does not matter here" not in block and "{{" not in note

    long = {**EXPLAINER, "fact": "First part.\n\nSecond part."}
    note = render_template(tpl, {**record(), "explainer": long, "case": case}, "T", [], None)
    assert "First part.\n>\n> Second part." in note  # quoted once, not nested

    assert "In simple words" not in render_template(tpl, record(), "T", [], None)


def test_an_empty_rule_leaves_no_line():
    tpl = TEMPLATE.read_text(encoding="utf-8")
    assert "**Rule:** Review needs independence." in render_template(tpl, record(), "T", [], None)
    d = record()
    d["game"]["rule"] = ""
    note = render_template(tpl, d, "T", [], None)
    assert "**Rule:**" not in note and "### Resolution" in note
