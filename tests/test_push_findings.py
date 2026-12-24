"""scripts/push_findings.py on a temporary vault, over fake collections; and the way back
(raw/ restoring what a push stored), through the stdlib vault scripts."""

import importlib.util
import json
from pathlib import Path

import pytest
from bson import ObjectId

from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    EntityCatalogRepository,
    KnowledgeRelationRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.findings.service import FindingsService
from claude_exam.api.questions.repository import QuestionRepository
from fakes import FakeCollection, FakeStore
from qlib.vault import existing_ids
from test_vault_scripts import CATALOG, record, run, write_raw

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
        self.maps = FakeStore()
        self.catalog = FakeStore()
        self.relations = FakeStore()

    def service(self):
        return FindingsService(
            QuestionRepository(self.examination),
            ProblemRepository(self.problems),
            QuestionFindingsRepository(self.findings),
            capability_map=CapabilityMapRepository(self.maps),
            entity_catalog=EntityCatalogRepository(self.catalog),
            relations=KnowledgeRelationRepository(self.relations),
        )


def write_problems(vault, problems):
    (vault / "Wiki" / "problems.json").write_text(
        json.dumps({"method": "by hand", "problems": problems}), encoding="utf-8"
    )


def built(vault):
    """A consistent vault: one problem with both questions, built, its synthesis written."""
    write_problems(
        vault, [{"title": HUB, "summary": "A model judging itself.", "questions": [FIRST, SECOND]}]
    )
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    hub = vault / "Wiki" / "Problems" / f"{HUB}.md"
    text = hub.read_text(encoding="utf-8")
    hub.write_text(
        text.split("## Synthesis")[0] + "## Synthesis\nReview needs a fresh context.\n", encoding="utf-8"
    )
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
    raw = {
        "problems": [
            {
                "key": "self-review",
                "title": HUB,
                "summary": "A model judging itself.",
                "questions": [FIRST, SECOND],
                "see": [],
                "synthesis": "Review needs a fresh context.",
            }
        ]
    }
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
    hub.write_text(
        hub.read_text(encoding="utf-8").replace("a fresh context", "independence"), encoding="utf-8"
    )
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


# --- the capability map -------------------------------------------------------------------

OTHER = "A subagent starts with nothing"
MAP_PAGE = ("Wiki", "Synthesis", "Claude capability map.md")


def write_map(vault, cmap):
    (vault / "Wiki" / "capability_map.json").write_text(json.dumps(cmap), encoding="utf-8")


def a_map(*refs):
    return {
        "updated": "2026-12-10",
        "root": "Claude",
        "domains": [
            {
                "key": "eval",
                "title": "Evaluation and release",
                "summary": "Evidence before trust.",
                "capabilities": [{"title": "Independent review", "problems": list(refs)}],
            }
        ],
        "relations": [],
    }


def two_hubs(vault):
    write_problems(
        vault,
        [
            {
                "title": HUB,
                "summary": "A model judging itself.",
                "questions": [FIRST],
                "see": ["Self-assessment"],
            },
            {"title": OTHER, "summary": "", "questions": [SECOND, FIRST]},
        ],
    )


async def test_the_map_is_pushed_its_titles_become_keys_and_unplaced_hubs_are_listed(vault, capsys):
    two_hubs(vault)
    cmap = a_map(HUB)
    cmap["domains"][0]["note"] = "by hand"
    cmap["domains"][0]["capabilities"][0]["why"] = "by hand too"
    write_map(vault, cmap)
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"UNMAPPED  {OTHER}" in result.stdout
    db = Db()
    mod = script()
    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "ADDED    capability map" in out and f"UNMAPPED  {OTHER}" in out and "capability map: added" in out
    [stored] = db.maps.docs
    key = "self-review-misses-its-own-mistakes"
    assert stored["domains"][0]["capabilities"][0]["problem_keys"] == [key]
    written = json.loads((vault / "Wiki" / "capability_map.json").read_text(encoding="utf-8"))
    assert written["domains"][0]["capabilities"][0]["problems"] == [key]
    assert written["updated"] == "2026-12-10"  # other keys are kept
    assert written["domains"][0]["note"] == "by hand"  # hand-added fields too
    assert written["domains"][0]["capabilities"][0]["why"] == "by hand too"
    assert list(written) == list(cmap)  # and the key order
    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    assert "capability map: unchanged" in capsys.readouterr().out


async def test_a_map_naming_an_unknown_problem_is_refused(vault, capsys):
    two_hubs(vault)
    assert run("build_wiki.py", vault).returncode == 0
    write_map(vault, a_map("No such hub"))
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 1
    assert "No such hub" in capsys.readouterr().out
    assert db.problems.docs == [] and db.maps.docs == []
    result = run("build_wiki.py", vault)
    assert result.returncode == 1 and "No such hub" in result.stdout


def test_build_wiki_draws_the_map_in_the_crate_colours_and_keeps_the_hand_text(vault):
    two_hubs(vault)
    write_map(vault, a_map(HUB, OTHER))
    raw = {
        "problems": [
            {
                "key": None,
                "title": HUB,
                "summary": "",
                "questions": [FIRST],
                "see": [],
                "synthesis": "",
                "colour": 5,
                "hex": "abcdef",
            }
        ]
    }
    # Colours come from the last push, by key: give the hub its key first.
    problems = json.loads((vault / "Wiki" / "problems.json").read_text(encoding="utf-8"))
    problems["problems"][0]["key"] = "self-review"
    (vault / "Wiki" / "problems.json").write_text(json.dumps(problems), encoding="utf-8")
    raw["problems"][0]["key"] = "self-review"
    (vault / "raw" / "_problems.json").write_text(json.dumps(raw), encoding="utf-8")
    page = vault.joinpath(*MAP_PAGE)
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        '---\ntype: synthesis\nsummary: "The map."\n---\n\n# Claude capability map\n\n'
        "How to read it, by hand.\n\n<!-- generated:start (build_wiki.py rewrites this part; write outside it) -->\n"
        "old\n<!-- generated:end -->\n\n## Open issues\n- by hand\n",
        encoding="utf-8",
    )

    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UNMAPPED" not in result.stdout
    text = page.read_text(encoding="utf-8")
    assert (
        "How to read it, by hand." in text and "## Open issues\n- by hand" in text and "\nold\n" not in text
    )
    assert 'summary: "The map."' in text
    assert "mindmap" in text and f"        {HUB} · 1" in text and f"        {OTHER} · 2" in text
    assert "style p0 fill:#abcdef,stroke:#555,color:#222" in text
    assert "style p1 " not in text  # no colour pushed yet
    assert 'p0 <-->|"1 shared question"| p1' in text
    assert "d_eval -.->|1| s0" in text and "Self-assessment" in text
    assert "obsidian://open?vault=vault&file=Wiki%2FProblems%2F" in text
    assert "changed=0" in run("build_wiki.py", vault).stdout


def test_build_wiki_restores_the_pushed_map(vault):
    two_hubs(vault)
    raw = a_map(HUB, OTHER)
    del raw["updated"]
    (vault / "raw" / "_capability_map.json").write_text(json.dumps(raw), encoding="utf-8")
    dry = run("build_wiki.py", vault, "--dry-run")
    assert "RESTORE Wiki" in dry.stdout and not (vault / "Wiki" / "capability_map.json").exists()
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    restored = json.loads((vault / "Wiki" / "capability_map.json").read_text(encoding="utf-8"))
    assert restored["domains"] == raw["domains"]
    assert vault.joinpath(*MAP_PAGE).exists()
    assert "RESTORE Wiki" not in run("build_wiki.py", vault).stdout


def test_a_domain_key_is_never_a_mermaid_keyword_or_another_node(vault):
    two_hubs(vault)
    cmap = a_map(HUB, OTHER)
    cmap["domains"][0]["key"] = "end"
    cmap["domains"].append(
        {
            "key": "s0",
            "title": "Another",
            "summary": "",
            "capabilities": [{"title": "None yet", "problems": [OTHER]}],
        }
    )
    cmap["domains"][0]["capabilities"][0]["problems"] = [HUB]
    cmap["relations"] = [{"source": "end", "target": "s0", "label": ""}]
    write_map(vault, cmap)
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    text = vault.joinpath(*MAP_PAGE).read_text(encoding="utf-8")
    assert "  d_end --> d_s0" in text and "subgraph d_end_c0[" in text
    assert "\n  end[" not in text and "\n  s0[" not in text


ENTITY_CATALOG = {
    "updated": "2026-12-16",
    "entities": [
        {
            "key": "subagent",
            "name": "Subagent",
            "kind": "claude",
            "type": "actor",
            "icons": ["subagent"],
            "aliases": [],
            "summary": "",
        },
        {
            "key": "report",
            "name": "Report",
            "kind": "scene",
            "type": "artifact",
            "icons": ["report", "summary"],
            "aliases": ["findings report"],
            "summary": "",
        },
    ],
}


async def test_the_entity_catalog_and_links_go_to_the_database_and_back_through_raw(vault, capsys, tmp_path):
    built(vault)
    (vault / "Wiki" / "entities.json").write_text(json.dumps(ENTITY_CATALOG), encoding="utf-8")
    links = {FIRST: [{"ref": "e2", "name": "Refund Reviewer", "key": "subagent"}]}
    (vault / "Wiki" / "entity_links.json").write_text(json.dumps({"questions": links}), encoding="utf-8")
    db = Db()
    mod = script()
    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "ADDED    entity catalog" in out and "CHANGED  entity links of 1 question(s)" in out
    assert "next: POST /examination/compose/backfill" in out
    assert [e["key"] for e in db.catalog.docs[0]["entities"]] == ["subagent", "report"]
    assert {f["question_id"]: f.get("entities") for f in db.findings.docs}[FIRST] == links[FIRST]

    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "entity catalog: unchanged" in out and "compose/backfill" not in out

    # The way back: export writes what was pushed in the vault files' shapes.
    export = importlib.util.spec_from_file_location("export_raw", ROOT / "scripts" / "export_raw.py")
    exporter = importlib.util.module_from_spec(export)
    export.loader.exec_module(exporter)
    raw = exporter.build_entity_catalog(db.catalog.docs[0])
    assert raw["entities"] == ENTITY_CATALOG["entities"]
    assert exporter.build_entity_links(db.findings.docs) == {"questions": links}


async def test_a_link_to_a_key_the_catalog_lacks_is_refused_before_the_database(vault, capsys):
    built(vault)
    (vault / "Wiki" / "entities.json").write_text(json.dumps(ENTITY_CATALOG), encoding="utf-8")
    bad = {FIRST: [{"ref": "e2", "name": "Refund Reviewer", "key": "nope"}]}
    (vault / "Wiki" / "entity_links.json").write_text(json.dumps({"questions": bad}), encoding="utf-8")
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 1
    assert "nope" in capsys.readouterr().out
    assert db.catalog.docs == [] and db.problems.docs == []


async def test_relations_are_drawn_pushed_and_come_back_through_raw(vault, capsys):
    two_hubs(vault)
    assert run("build_wiki.py", vault).returncode == 0
    db = Db()
    mod = script()
    assert await mod.push(db.service(), str(vault), dry_run=False) == 0  # the hubs get keys
    capsys.readouterr()
    hub, other = "self-review-misses-its-own-mistakes", db.problems.docs[1]["key"]
    relations = {
        "updated": "2026-12-21",
        "hubs": [
            {
                "source": hub,
                "target": other,
                "type": "LEADS_TO",
                "why": "A fresh *reviewer* needs a brief.",
                "evidence": [FIRST],
                "status": "reviewed",
                "note": "kept",
            }
        ],
        "objectives": [],
    }
    (vault / "Wiki" / "relations.json").write_text(json.dumps(relations), encoding="utf-8")
    result = run("build_wiki.py", vault)
    assert result.returncode == 0, result.stdout + result.stderr
    page = (vault / "Wiki" / "Problems" / f"{HUB}.md").read_text(encoding="utf-8")
    assert "## Related problems" in page and f"- Its fix leads to **{OTHER}**: A fresh" in page
    assert "[[" + OTHER not in page  # named, not linked: the graph view clusters by hub
    back = (vault / "Wiki" / "Problems" / f"{OTHER}.md").read_text(encoding="utf-8")
    assert f"- Follows from the fix of **{HUB}**" in back

    assert await mod.push(db.service(), str(vault), dry_run=False) == 0
    out = capsys.readouterr().out
    assert "ADDED    relations" in out and "relations: added" in out
    [stored] = db.relations.docs
    assert stored["hubs"][0]["type"] == "LEADS_TO" and "note" not in stored["hubs"][0]

    export = importlib.util.spec_from_file_location("export_raw", ROOT / "scripts" / "export_raw.py")
    exporter = importlib.util.module_from_spec(export)
    export.loader.exec_module(exporter)
    raw = exporter.build_relations(stored)
    assert raw["hubs"][0] == {k: v for k, v in relations["hubs"][0].items() if k != "note"}
    (vault / "raw" / "_relations.json").write_text(json.dumps(raw), encoding="utf-8")
    (vault / "Wiki" / "relations.json").unlink()
    result = run("build_wiki.py", vault)
    assert result.returncode == 0 and "RESTORE Wiki" in result.stdout
    restored = json.loads((vault / "Wiki" / "relations.json").read_text(encoding="utf-8"))
    assert restored["hubs"] == raw["hubs"]


def test_build_wiki_refuses_a_relation_to_an_unknown_hub(vault):
    two_hubs(vault)
    bad = {"hubs": [{"source": "nope", "target": "nope-2", "type": "REQUIRES", "why": "x"}]}
    (vault / "Wiki" / "relations.json").write_text(json.dumps(bad), encoding="utf-8")
    result = run("build_wiki.py", vault)
    assert result.returncode != 0 and "no problem key 'nope'" in result.stdout


async def test_a_hub_s_questions_are_pushed_in_its_teaching_order(vault, capsys):
    """The order of the hub's "What sets each one apart" list is the order the game walks
    the hub in (`walk: "route"`); questions it does not name follow in problems.json order."""
    built(vault)
    titles = {i: Path(p).stem for i, p in existing_ids(str(vault)).items()}
    hub = vault / "Wiki" / "Problems" / f"{HUB}.md"
    text = hub.read_text(encoding="utf-8").split("## Synthesis")[0]
    hub.write_text(
        text + "## Synthesis\nReview needs a fresh context.\n\n### What sets each one apart\n"
        f"- [[{titles[SECOND]}]]: the basic case.\n- [[A note of another hub]]: skipped.\n\n"
        "Order of checks: who reviews?\n",
        encoding="utf-8",
    )
    db = Db()
    assert await script().push(db.service(), str(vault), dry_run=False) == 0
    [problem] = db.problems.docs
    assert problem["question_ids"] == [SECOND, FIRST]
    # problems.json is left as curated.
    written = json.loads((vault / "Wiki" / "problems.json").read_text(encoding="utf-8"))
    assert written["problems"][0]["questions"] == [FIRST, SECOND]
