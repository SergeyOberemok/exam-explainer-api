"""The stdlib vault scripts (scripts/qlib.py and the scripts on it), on a temporary vault."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TEMPLATE = SCRIPTS / "vault_skeleton" / "Templates" / "Question_Template.md"


def qlib():
    spec = importlib.util.spec_from_file_location("qlib", SCRIPTS / "qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script, *args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / script), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8",
    )


CATALOG = {
    "company": "Copperline",
    "company_intro": "A shop.",
    "stages": [{"key": "design", "title": "Design", "description": "choosing"},
               {"key": "incident", "title": "Incident", "description": "fixing"}],
    "scenarios": [{"key": "support", "title": "The Front Desk", "district": "Desk",
                   "intro": "Support wants an agent. More.", "outro": "Done."}],
    "objectives": [
        {"key": "review", "section": "Prompts", "title": "Independent review", "statement": "Use a fresh reviewer."},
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
            "level": "analyze", "difficulty": 3, "tempting": [],
            "distractors": [{"answer": "a", "misconception": "Confidence is reliable.",
                             "confused_with": "human", "confused_with_title": "Human review"}],
        },
        "story": {"scenario": "support", "stage": "incident", "order": 1003, "beat": "Audits find bad refunds.",
                  "win": "Refunds are caught.", "fail": "Bad refunds go out."},
        "game": {
            "briefing": [{"role": "current_state", "text": "Agent re-checks itself."}],
            "ask": "Which change catches flawed decisions?",
            "map_mermaid": 'flowchart TD\n  n1(["Start"])\n  n1 --> n2{"Which?"}',
            "rule": "Review needs independence.",
            "answer_requirements": ["Reviewer without the conversation"],
            "resolution_mermaid": "",
            "outcomes": [
                {"answer": "a", "label": "Confidence gate", "verdict": "wrong", "impact": "failure",
                 "consequence": "Bad refunds pass.", "reason": "", "gaps": ["self-assessed"],
                 "beats": [{"kind": "action", "text": "Add a score."}], "finding": "Miscalibrated.", "next_move": "Look."},
                {"answer": "b", "label": "Fresh reviewer", "verdict": "correct", "impact": "success",
                 "consequence": "Caught.", "reason": "", "gaps": [], "beats": [], "finding": "", "next_move": ""},
            ],
        },
    }
    if minimal:
        d.update(objectives=None, game=None, story=None, scenario={"key": None, "title": None, "paragraph": "Unknown."})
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
    q = qlib()
    monkeypatch.delenv("VAULT_PATH", raising=False)
    q.ENV_FILE = str(tmp_path / ".env")
    assert q.default_vault() == q.DEFAULT_VAULT  # no .env

    env = tmp_path / ".env"
    env.write_text("DATABASE_URL=x\nVAULT_PATH=\n", encoding="utf-8-sig")
    assert q.default_vault() == q.DEFAULT_VAULT  # empty counts as unset

    spaced = tmp_path / "my vault #1"
    env.write_text(f'VAULT_PATH="{spaced}"  # mine\n', encoding="utf-8")
    assert q.default_vault() == str(spaced)

    env.write_text("# VAULT_PATH=no\nVAULT_PATH=../elsewhere # note\n", encoding="utf-8")
    assert q.default_vault() == str(Path(q.REPO_ROOT).parent / "elsewhere")

    monkeypatch.setenv("VAULT_PATH", str(tmp_path / "from-env"))
    assert q.default_vault() == str(tmp_path / "from-env")


def test_scripts_use_vault_path_without_an_argument(tmp_path, monkeypatch):
    v = tmp_path / "vault"
    monkeypatch.setenv("VAULT_PATH", str(v))
    assert run("init_vault.py").returncode == 0  # -I keeps ordinary environment variables
    write_raw(v, record())
    created = run("new_from_raw.py")
    assert created.returncode == 0 and "created=1" in created.stdout, created.stdout + created.stderr


@pytest.mark.parametrize("minimal", [False, True])
def test_template_renders_without_leftover_placeholders(minimal):
    q = qlib()
    d = record(minimal=minimal)
    assert q.validate(d) is None
    out = q.render_template(TEMPLATE.read_text(encoding="utf-8"), d, "Title", q.default_tags(d), None, [])
    assert "{{" not in out and "<!--" not in out
    if minimal:
        assert "## Play-through" not in out and "chapter: \"\"" in out
    else:
        assert 'chapter: "[[The Front Desk]]"' in out and '  - "[[Independent review]]"' in out
        assert "```mermaid\nflowchart TD" in out and "> [!failure]- a. Confidence gate (failure)" in out
        assert "confused with [[Human review]]" in out


def test_parse_old_reads_only_the_roadmap_line():
    q = qlib()
    text = ("---\ntags:\n  - x\nrating: 70\n---\n# T\nSee [[Elsewhere]]\n##### References\n"
            "https://docs\nRoadmap: [[Step One]]\n\n##### Notes\n- **2026-12-01**: compare with [[Other card]]\n")
    assert q.parse_old(text) == (["x"], 70, ["Step One"])


def test_replace_generated_keeps_text_around_the_region():
    q = qlib()
    page = q.replace_generated("# T\n\nintro\n", "v1")
    page = page + "\n## Synthesis\nmine\n"
    again = q.replace_generated(page, "v2")
    assert "v2" in again and "v1" not in again and again.endswith("## Synthesis\nmine\n") and "intro" in again


def test_unknown_flag_is_refused(vault):
    for script in ("new_from_raw.py", "import_raw.py", "backfill_props.py", "normalize_tags.py", "build_wiki.py"):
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
    assert "Mistaken for this objective" in (vault / "Wiki" / "Objectives" / "Human review.md").read_text(encoding="utf-8")
    log = (vault / "log.md").read_text(encoding="utf-8")

    chapter.write_text(chapter.read_text(encoding="utf-8") + "\nClaude's own note.\n", encoding="utf-8")
    second = run("build_wiki.py", vault)
    assert "changed=0" in second.stdout
    assert (vault / "log.md").read_text(encoding="utf-8") == log  # nothing changed, nothing logged
    assert "Claude's own note." in chapter.read_text(encoding="utf-8")

    rerender = run("import_raw.py", vault, "--dry-run")
    assert rerender.returncode == 0 and "matched=2" in rerender.stdout, rerender.stdout + rerender.stderr


def test_build_wiki_refuses_a_note_named_like_a_page(vault):
    write_raw(vault, record())
    assert run("new_from_raw.py", vault, "--title", f"{record()['id']}=Human review").returncode == 0
    # new_from_raw sees the clash and adds the id's tail, so no note is named "Human review".
    assert not (vault / "Questions" / "Prompt and Context Engineering" / "Human review.md").exists()
    note = next((vault / "Questions").rglob("*.md"))
    note.rename(note.with_name("Human review.md"))
    result = run("build_wiki.py", vault)
    assert result.returncode != 0 and "Human review" in result.stdout
