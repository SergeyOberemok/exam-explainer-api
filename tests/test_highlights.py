"""The keywords step (`pipeline/highlights.py`): the matching rule (and its stdlib copy in
`scripts/qlib.py`), the gate, what the hubs add to the prompt, the job, compose, the game
route and the vault's note marking (`scripts/apply_highlights.py`)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from claude_exam.api.config import PipelineSettings
from claude_exam.api.pipeline import batch, highlights
from claude_exam.api.pipeline.stages import is_current
from claude_exam.api.pipeline.stores import Stores
from claude_exam.api.schemas.game import GameCard, GameCardKey
from test_jobs import (
    TAGGABLE,
    FakeMongo,
    ScriptedIca,
    decomposition_with_plan_mode,
    in_chapter,
    reply,
    run_job,
)

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def qlib():
    spec = importlib.util.spec_from_file_location("qlib", SCRIPTS / "qlib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- the matching rule ----------

RULE_CASES = [
    ("A PreToolUse hook denies the call.", ["pretooluse hook"]),
    ("Set allowed_domains, not allowed_domain.", ["allowed_domain"]),
    ("The deny outranks allow; deny wins.", ["deny", "deny outranks allow"]),
    ("Use   async\n  output here", ["async output"]),
    ("Pass --max-turns 5 to the CLI.", ["--max-turns"]),
    ("denies, denied, deny.", ["deny"]),
    ("ask outranks allow", ["outranks", "ask outranks allow", "allow"]),
    ("", ["x"]),
    ("Nothing here", []),
]


@pytest.mark.parametrize("text,phrases", RULE_CASES)
def test_the_vault_and_the_api_find_the_same_spans(text, phrases):
    assert qlib().find_spans(text, phrases) == highlights.find_spans(text, phrases)


def test_the_rule_is_case_free_whole_word_longest_first_and_never_overlaps():
    text = "The deny outranks allow; a later deny wins, but denies nothing."
    spans = highlights.find_spans(text, ["deny", "Deny outranks allow"])
    assert [text[s:e] for s, e in spans] == ["deny outranks allow", "deny"]
    assert highlights.find_spans("allowed_domains", ["allowed"]) == []


# ---------- the gate ----------

DOC = {
    "_id": "q1",
    "correct_response": ["b"],
    "prompt": {
        "question": "SCENARIO: A team adds hooks to a support agent. QUESTION: A PreToolUse "
        "hook denies refunds above the cap. Which design keeps the cap enforced?",
        "answers": ["Move the cap check into a PostToolUse hook.", "Keep the deny hook unchanged."],
        "feedbacks": ["PostToolUse runs after the refund.", "A deny outranks any allow."],
        "explanation": "A PreToolUse hook that denies wins: deny outranks allow.",
    },
}


def errors(*phrases):
    return highlights.highlights_errors(DOC, highlights.texts_of(DOC, None), {"phrases": list(phrases)})


def test_phrases_linking_the_question_to_what_resolves_it_pass():
    assert errors("PreToolUse hook", "deny outranks allow", "the cap") == []


def test_a_single_word_passes_only_when_written_as_a_term():
    found = errors("PreToolUse hook", "deny outranks allow", "cap")
    assert any("'cap' is one plain word" in e for e in found)
    texts = [highlights.Text("question", "q", 'Set tool_choice to "auto" at 71% and BM25.')]
    for word in ("tool_choice", "auto", "71%", "BM25", "PreToolUse", "--max-turns"):
        assert highlights.is_term(word, texts), word
    for word in ("retry", "contents", "Prefilling"):
        assert not highlights.is_term(word, texts), word


@pytest.mark.parametrize(
    "phrases,fault",
    [
        (["PreToolUse hook", "made up words"], "occurs in none of the texts"),
        (["PreToolUse hook", "hook"], "is inside"),
        (["PreToolUse hook", "Keep the deny hook unchanged."], "is a whole answer"),
        (["PreToolUse hook", "of the"], "only small words"),
        (["PreToolUse hook", "answer B"], "by letter"),
        (["PreToolUse hook", "pretooluse HOOK"], "listed twice"),
        (["PreToolUse hook"], "list 2 to 12"),
        (["support agent", "team adds hooks"], "no phrase occurs in the explanation"),
    ],
)
def test_the_gate_names_what_to_fix(phrases, fault):
    assert any(fault in e for e in errors(*phrases)), errors(*phrases)


def test_a_question_word_and_a_resolving_word_must_share_a_phrase():
    found = errors("support agent", "outranks allow")
    assert any("both in the question and in what resolves it" in e for e in found)


def test_a_long_text_may_not_be_mostly_highlighted():
    doc = {**DOC, "prompt": {**DOC["prompt"], "explanation": " ".join(["deny outranks allow"] * 10)}}
    texts = highlights.texts_of(doc, None)
    found = highlights.highlights_errors(doc, texts, {"phrases": ["PreToolUse hook", "deny outranks allow"]})
    assert any("highlighted" in e for e in found)


def test_phrases_sent_as_a_json_string_are_decoded():
    assert highlights.decode_phrases({"phrases": '["a", "b"]'}) == {"phrases": ["a", "b"]}


# ---------- what the hubs add ----------

SYNTHESIS = """Some synthesis.

### What sets each one apart
The decisive fact is **who decides and where it runs**:
- [[Deny outranks a later allow|Deny wins]]: a promo hook returns allow. → Keep the `deny` hook.
- [[Another question]]: something else. → Something.

### Other
- [[Deny outranks a later allow]]: not this one.
"""


def test_the_contrast_is_the_hub_s_decisive_fact_and_the_question_s_own_line():
    problems = [{"key": "hooks", "title": "Hooks decide", "order": 0, "synthesis": SYNTHESIS}]
    assert highlights.contrast_of(problems, "deny outranks a later allow") == [
        "Hooks decide: The decisive fact is who decides and where it runs:",
        "This question: a promo hook returns allow. → Keep the deny hook.",
    ]
    assert highlights.contrast_of(problems, None) == [
        "Hooks decide: The decisive fact is who decides and where it runs:"
    ]
    assert highlights.contrast_of([{"title": "x", "synthesis": "no block"}], "t") == []


# ---------- the job, compose and the game ----------


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(batch, "BACKOFF_SECONDS", 0)


async def _full(**ica):
    q = in_chapter(section=TAGGABLE)
    mongo = FakeMongo([q])
    db = mongo.get_default_database()
    await db["problems"].insert_one(
        {
            "key": "modes",
            "title": "Modes",
            "order": 0,
            "question_ids": [str(q["_id"])],
            "synthesis": SYNTHESIS,
        }
    )
    await db["question_findings"].insert_one(
        {"question_id": str(q["_id"]), "title": "Deny outranks a later allow"}
    )
    script = ScriptedIca(decompose=[reply(decomposition_with_plan_mode())], **ica)
    job = await run_job(mongo, script, [q["_id"]], "full")
    return q, mongo, script, job


@pytest.mark.anyio
async def test_a_full_job_stores_the_phrases_and_composes_them_into_the_key_only():
    q, mongo, ica, job = await _full()
    assert (job.failed, job.errors) == (0, [])
    db = mongo.get_default_database()
    record = db["question_decomposition"].docs[0]
    phrases = record["highlights"]["phrases"]
    assert phrases and record["highlights_input_key"]
    # The hub's contrast reached the prompt.
    prompt = ica.prompts[ica.calls.index("highlights")]
    assert "This question: a promo hook returns allow." in prompt
    assert await is_current("highlights", Stores.from_db(db), q)
    doc = db["game_question"].docs[0]
    assert GameCardKey.model_validate(doc["key"]).highlights == phrases
    assert "highlights" not in doc["public"] and GameCard.model_validate(doc["public"])

    # A new vault title changes what the hub says of the question: outdated.
    db["question_findings"].docs[0]["title"] = "Renamed"
    assert not await is_current("highlights", Stores.from_db(db), q)


@pytest.mark.anyio
async def test_a_failed_highlights_step_holds_nothing_up():
    bad = reply({"phrases": ["nowhere at all", "not here"]})
    q, mongo, _, job = await _full(highlights=[bad] * 9)
    assert job.stages_failed == {"highlights": 1}
    doc = mongo.get_default_database()["game_question"].docs[0]
    assert "highlights" not in doc["key"]


# ---------- the vault ----------

NOTE = """---
id: "q1"
tags:
  - hooks
---

# Deny wins

### Question
A PreToolUse hook denies refunds. ==old mark== stays plain.
- **b.** Keep the deny hook; `deny` in code stays.

```mermaid
flowchart TD
  a ==>|deny| b
```

> [!success]- b. Keep the deny hook
> ```mermaid
> flowchart TD
>   n1 ==> n2
> ```
> The deny outranks allow, see [[Deny page]].

##### References
https://example.com/deny  deny
"""


def test_marking_a_note_is_markup_only_idempotent_and_skips_what_it_must():
    q = qlib()
    marked = q.mark_note(NOTE, ["deny", "PreToolUse hook", "deny outranks allow"])
    assert "A ==PreToolUse hook== denies refunds. old mark stays plain." in marked
    assert "- **b.** Keep the ==deny== hook; `deny` in code stays." in marked
    assert "> The ==deny outranks allow==, see [[Deny page]]." in marked
    assert "a ==>|deny| b" in marked and ">   n1 ==> n2" in marked
    assert "> [!success]- b. Keep the deny hook" in marked
    assert "https://example.com/deny  deny" in marked and 'id: "q1"' in marked
    assert q.unmark_note(marked) == q.unmark_note(NOTE)
    assert q.mark_note(marked, ["deny", "PreToolUse hook", "deny outranks allow"]) == marked
    # Without keywords the old highlights go.
    assert "==" not in q.mark_note(NOTE, []).split("```")[0]


def test_a_literal_double_equals_is_never_taken_for_a_mark():
    q = qlib()
    for text in (
        "Compare with if (a===b && c===d) before you call it.",
        "It retries while x==1 or y==2 in the loop.",
        'It stops when stop_reason == "end_turn" is seen.',
        "Inline `a==b and c==d` stays too.",
    ):
        note = f"### Question\n{text}"
        for phrases in ([], ["call it"], ["retries"], ["end_turn"]):
            marked = q.mark_note(note, phrases)
            assert q.unmark_note(marked) == note and q.same_words(marked, note)
            assert q.mark_note(marked, phrases) == marked
    assert q.mark_note("### Question\nx==1 or y==2", []) == "### Question\nx==1 or y==2"
    # The apply script's guard catches a lost `=` even where both sides unmark alike.
    assert not q.same_words("a=b", "a==b")


def test_no_mark_lands_next_to_an_escape_a_tag_or_an_equals_sign():
    q = qlib()
    note = "### Question\nWrap it in \\<thinking> tags, see Promise\\<Response> and word> or \\word x."
    phrases = ["<thinking> tags", "thinking", "Response", "word"]
    marked = q.mark_note(note, phrases)
    assert "\\<thinking> tags" in marked and "Promise\\<Response>" in marked
    assert "word> or \\word x" in marked
    assert q.same_words(marked, note) and q.mark_note(marked, phrases) == marked
    # A plain match beside them is still marked.
    assert q.mark_note("### Question\nthe word here", ["word"]) == "### Question\nthe ==word== here"


def test_the_apply_script_marks_notes_from_raw_and_check_tells_when_behind(tmp_path):
    (tmp_path / "Questions" / "Hooks").mkdir(parents=True)
    (tmp_path / "raw").mkdir()
    note = tmp_path / "Questions" / "Hooks" / "Deny wins.md"
    note.write_bytes(NOTE.replace("\n", "\r\n").encode())
    (tmp_path / "raw" / "q1.json").write_text(
        json.dumps({"id": "q1", "game": {"highlights": ["PreToolUse hook"]}})
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPTS / "apply_highlights.py"), str(tmp_path), *args],
            capture_output=True,
            text=True,
        )

    assert run("--check").returncode == 1
    assert run().returncode == 0
    text = note.read_bytes().decode()
    assert "A ==PreToolUse hook== denies" in text and "\r\n" in text
    assert run("--check").returncode == 0
    assert run().stdout.strip().endswith("changed=0 refused=0")


def test_a_reply_without_a_link_is_told_which_phrases_the_two_sides_share():
    found = errors("support agent", "outranks allow")
    hint = next(e for e in found if "both in the question" in e)
    assert "for example" in hint and "'PreToolUse hook'" in hint


def test_near_duplicate_notes_are_left_out_of_the_contrast():
    synthesis = (
        "### What sets each one apart\n"
        "- [[Deny wins]]: a bare deny. Near-duplicate of Other question (0.87). → Keep it.\n"
    )
    assert highlights.contrast_of([{"title": "H", "synthesis": synthesis}], "Deny wins") == [
        "This question: a bare deny. → Keep it."
    ]


# ---------- switched off (`PIPELINE_DISABLED_STEPS`) ----------


def test_only_optional_steps_can_be_switched_off():
    from claude_exam.api.pipeline import hold

    assert hold.parse_disabled(" highlights , ") == {"highlights"}
    assert hold.parse_disabled("") == frozenset()
    # The steps whose results were barely read can go too (2026-12-20); the frame, the
    # objectives (the knowledge graph reads them) and what compose builds on cannot.
    assert hold.parse_disabled(PipelineSettings.model_fields["pipeline_disabled_steps"].default) == {
        "highlights",
        "story",
        "beat",
        "resolve",
        "playout",
    }
    for required in ("frame", "objectives", "decompose", "flow", "briefing", "compose"):
        with pytest.raises(ValueError, match=required):
            hold.parse_disabled(f"highlights,{required}")


@pytest.mark.anyio
async def test_a_switched_off_step_is_not_run_not_needed_not_composed_and_refused(monkeypatch):
    import asyncio

    from claude_exam.api.pipeline import hold
    from claude_exam.api.pipeline.errors import StepDisabled
    from claude_exam.api.pipeline.jobs import JobRepository
    from claude_exam.api.pipeline.service import PipelineService
    from claude_exam.api.pipeline.stages import missing_stages, stages_of

    # Stored with the step on: the record keeps its phrases.
    q, mongo, _, job = await _full()
    db = mongo.get_default_database()
    phrases = db["question_decomposition"].docs[0]["highlights"]["phrases"]
    assert phrases

    monkeypatch.setattr(hold, "DISABLED", frozenset({"highlights"}))
    assert "highlights" not in stages_of("full")
    assert stages_of("highlights") == ("compose",)
    # Outdating the keywords leaves nothing to do but compose (which now drops them).
    db["question_findings"].docs[0]["title"] = "Renamed"
    stores = Stores.from_db(db)
    assert await missing_stages("full", stores, q) == ["compose"]

    script = ScriptedIca()
    job = await run_job(mongo, script, [q["_id"]], "full", only_missing=True)
    assert (job.failed, job.errors) == (0, [])
    assert "highlights" not in script.calls
    doc = db["game_question"].docs[0]
    assert "highlights" not in doc["key"]
    assert db["question_decomposition"].docs[0]["highlights"]["phrases"] == phrases
    assert await missing_stages("full", stores, q) == []

    service = PipelineService(stores, JobRepository.from_db(db), script, asyncio.Semaphore(1))
    with pytest.raises(StepDisabled):
        await service.run_step("highlights", q)
    with pytest.raises(StepDisabled):
        await service.backfill("highlights", "claude-sonnet-5-5", label="x")
