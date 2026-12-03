"""scripts/push_findings.py on a temporary vault, over fake collections; and the way back
(raw/ restoring what a push stored), through the stdlib vault scripts."""

import importlib.util
import json
from pathlib import Path

import pytest
from bson import ObjectId
from fakes import FakeCollection, FakeStore
from test_vault_scripts import CATALOG, record, run, write_raw

from claude_exam.api.findings.repository import ProblemRepository, QuestionFindingsRepository
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.questions.repository import QuestionRepository

pytestmark = pytest.mark.anyio

ROOT = Path(__file__).resolve().parents[1]
FIRST, SECOND = "6b0da10b0812eafe54e025c0", "6b0da10b0812eafe54e025c1"
HUB = "Self-review misses its own mistakes"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def script():
    spec = importlib.util.spec_from_file_location("push_findings", ROOT / "scripts" / "push_findings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    assert run("init_vault.py", v).returncode == 0
    (v / "raw" / "_catalog.json").write_text(json.dumps(CATALOG), encoding="utf-8")
    write_raw(v, record(), record(SECOND, minimal=True))
    assert run("new_from_raw.py", v).returncode == 0
    return v


class Db:
    def __init__(self):
        self.examination = FakeCollection([{"_id": ObjectId(FIRST)}, {"_id": ObjectId(SECOND)}])
        self.problems = FakeStore(unique=("title",))
        self.findings = FakeStore(unique=("title",))

    def service(self):
        return FindingsService(
            QuestionRepository(self.examination),
            ProblemRepository(self.problems),
            QuestionFindingsRepository(self.findings),
        )


def write_problems(vault, problems):
    (vault / "Wiki" / "problems.json").write_text(
        json.dumps({"method": "by hand", "problems": problems}), encoding="utf-8"
    )


def built(vault):
    """A consistent vault: one problem with both questions, built, its synthesis written."""
    write_problems(vault, [{"title": HUB, "summary": "A model judging itself.", "questions": [FIRST, SECOND]}])
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    hub = vault / "Wiki" / "Problems" / f"{HUB}.md"
    text = hub.read_text(encoding="utf-8")
    hub.write_text(text.split("## Synthesis")[0] + "## Synthesis\nReview needs a fresh context.\n", encoding="utf-8")
    return vault


async def test_a_push_stores_the_pass_writes_its_keys_back_and_logs_it(vault, capsys):
    built(vault)
    db = Db()
    mod = script()
    log = (vault / "log.md").read_text(encoding="utf-8")

    assert await mod.push(db.service(), str(vault), dry_run=True) == 0
    assert db.problems.docs == [] and db.findings.docs == []
    assert "key" not in (vault / "Wiki" / "problems.json").read_text(encoding="utf-8")
    assert "DRY RUN" in capsys.readouterr().out

    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "ADDED    problem " + HUB in out and "KEYS" in out
    [problem] = db.problems.docs
    assert problem["key"] == "self-review-misses-its-own-mistakes"
    assert problem["synthesis"] == "Review needs a fresh context."
    assert problem["question_ids"] == [FIRST, SECOND]
    titles = {f["question_id"]: f["title"] for f in db.findings.docs}
    assert set(titles) == {FIRST, SECOND}
    assert (vault / "Questions" / "Prompt and Context Engineering" / f"{titles[FIRST]}.md").exists()
    written = json.loads((vault / "Wiki" / "problems.json").read_text(encoding="utf-8"))
    assert written["method"] == "by hand" and written["problems"][0]["key"] == problem["key"]
    assert (vault / "log.md").read_text(encoding="utf-8").startswith(log)
    assert "] push | questions: 2 added" in (vault / "log.md").read_text(encoding="utf-8")
    assert "next: uv run python scripts/export_raw.py" in out

    log = (vault / "log.md").read_text(encoding="utf-8")
    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "questions: 2 unchanged; problems: 1 unchanged" in out and "next:" not in out
    assert (vault / "log.md").read_text(encoding="utf-8") == log  # nothing changed, nothing logged


async def test_a_vault_not_built_is_refused(vault, capsys):
    write_problems(vault, [{"title": HUB, "questions": [FIRST]}])  # build_wiki.py not run
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 1
    out = capsys.readouterr().out
    assert f"MISSING  Wiki/Problems/{HUB}.md" in out and "nothing pushed" in out
    assert db.problems.docs == [] and db.findings.docs == []


async def test_a_stale_hub_is_refused_and_ungrouped_questions_are_only_listed(vault, capsys):
    built(vault)
    write_problems(vault, [{"title": "Renamed", "questions": [FIRST]}])
    assert run("build_wiki.py", vault).returncode == 0
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 1
    out = capsys.readouterr().out
    assert f"STALE  Wiki/Problems/{HUB}.md" in out and "UNGROUPED" in out

    (vault / "Wiki" / "Problems" / f"{HUB}.md").unlink()
    assert await script().push(db.service(), str(vault), dry_run=False) == 0
    assert "UNGROUPED" in capsys.readouterr().out
    assert [p["title"] for p in db.problems.docs] == ["Renamed"]


async def test_a_pass_the_service_refuses_writes_nothing(vault, capsys):
    built(vault)
    note = next((vault / "Questions").rglob("*.md"))
    text = note.read_text(encoding="utf-8").replace("tags:\n", "tags:\n  - Not Kebab\n", 1)
    note.write_text(text, encoding="utf-8")
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 1
    assert "kebab-case" in capsys.readouterr().out
    assert db.problems.docs == [] and db.findings.docs == []
    assert "key" not in (vault / "Wiki" / "problems.json").read_text(encoding="utf-8")


async def test_a_problem_naming_a_question_raw_lacks_says_what_to_do(vault, capsys):
    built(vault)
    (vault / "raw" / f"{SECOND}.json").unlink()  # held since, or gone from the bank
    assert await script().push(Db().service(), str(vault), dry_run=False) == 1
    assert f"no raw question {SECOND} (held or gone" in capsys.readouterr().out
    result = run("build_wiki.py", vault)
    assert result.returncode == 1 and "--include-held" in result.stdout


# --- the way back: raw/ carries the last push ------------------------------------------


def raw_with_findings(qid, title, tags, minimal=False):
    d = record(qid, minimal=minimal)
    d.update(title=title, tags=tags, problems=[])
    return d


def test_new_notes_take_the_pushed_title_and_tags(tmp_path):
    v = tmp_path / "vault"
    assert run("init_vault.py", v).returncode == 0
    (v / "raw" / "_catalog.json").write_text(json.dumps(CATALOG), encoding="utf-8")
    write_raw(v, raw_with_findings(FIRST, "Fresh reviewer instead of self-review", ["support", "review"]))
    assert run("new_from_raw.py", v).returncode == 0
    note = v / "Questions" / "Prompt and Context Engineering" / "Fresh reviewer instead of self-review.md"
    assert "  - support\n  - review\n" in note.read_text(encoding="utf-8")


def test_build_wiki_restores_the_pushed_problems_and_synthesis(vault):
    raw = {"problems": [{"key": "self-review", "title": HUB, "summary": "A model judging itself.",
                         "questions": [FIRST, SECOND], "see": [], "synthesis": "Review needs a fresh context."}]}
    (vault / "raw" / "_problems.json").write_text(json.dumps(raw), encoding="utf-8")

    dry = run("build_wiki.py", vault, "--dry-run")
    assert "RESTORE" in dry.stdout and not (vault / "Wiki" / "problems.json").exists()

    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    restored = json.loads((vault / "Wiki" / "problems.json").read_text(encoding="utf-8"))
    assert restored["problems"][0]["key"] == "self-review" and "synthesis" not in restored["problems"][0]
    hub = vault / "Wiki" / "Problems" / f"{HUB}.md"
    assert hub.read_text(encoding="utf-8").endswith("## Synthesis\nReview needs a fresh context.\n")
    assert "changed=0" in run("build_wiki.py", vault).stdout

    # What the vault has wins: an edited synthesis and problems.json are never overwritten.
    hub.write_text(hub.read_text(encoding="utf-8").replace("a fresh context", "independence"), encoding="utf-8")
    assert "changed=0" in run("build_wiki.py", vault).stdout
    assert "independence" in hub.read_text(encoding="utf-8")
    assert "RESTORE" not in run("build_wiki.py", vault).stdout

    # A synthesis the vault cleared stays cleared, so the next push can store that.
    text = hub.read_text(encoding="utf-8")
    hub.write_text(text[: text.index("## Synthesis")] + "## Synthesis\n", encoding="utf-8")
    assert "changed=0" in run("build_wiki.py", vault).stdout
    assert hub.read_text(encoding="utf-8").rstrip().endswith("## Synthesis")


def test_import_raw_says_when_the_vault_is_ahead_of_the_last_push(vault):
    note = next((vault / "Questions").rglob("*.md"))
    qid = FIRST if FIRST in note.read_text(encoding="utf-8") else SECOND
    write_raw(vault, raw_with_findings(qid, "A title pushed earlier", [], minimal=qid == SECOND))
    result = run("import_raw.py", vault, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PUSH {note.stem}" in result.stdout

    write_raw(vault, raw_with_findings(qid, note.stem, [], minimal=qid == SECOND))
    assert "PUSH" not in run("import_raw.py", vault, "--dry-run").stdout
