"""The scores of the texts read before answering: the formulas (`pipeline/quality/`), the
gates of the two steps that feed them (`needs.py`, `measure.py`) and their job."""

import asyncio
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from bson import ObjectId

from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core.errors import ApiError
from claude_exam.api.pipeline.quality import names, repair, scores
from claude_exam.api.pipeline.quality.judge import JUDGE_MODEL
from claude_exam.api.pipeline.quality.planted import planted
from claude_exam.api.pipeline.quality.report import as_markdown, section_rows
from claude_exam.api.pipeline.quality.sources import Source, sources_of, stands_in
from claude_exam.api.pipeline.quality.texts import Shown, shown_texts
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.schemas.quality import (
    JudgedClaim,
    JudgedNeed,
    JudgedPart,
    MeasureReply,
    NeedsReply,
    QualityScores,
)
from claude_exam.api.pipeline.step import StepCall
from claude_exam.api.pipeline.steps import measure, needs
from fakes import run_job
from test_jobs import FakeMongo

DOC = {
    "_id": "6b1e884307f8c470f7a60001",
    "kind": "developer",
    "correct_response": ["a"],
    "prompt": {
        "question": "A nightly job stops Claude Code with SIGTERM. The last turn has no result. What helps?",
        "answers": ["Send SIGINT before stopping the job", "Send SIGKILL with --bare instead"],
        "feedbacks": ["SIGINT ends the turn in progress.", "SIGKILL stops the process at once."],
        "explanation": "On SIGTERM the turn stays unfinished. References: https://code.claude.com/docs/en/headless#stop",
    },
}
PASSAGE = {
    "url": "https://code.claude.com/docs/en/headless",
    "section": "Stop a run",
    "text": "To end the turn instead, send `SIGINT` before\nstopping the process.",
    "fetched": "2026-12-25",
    "hash": "h",
}
EVIDENCE = {"text_hash": text_hash(DOC), "passages": [PASSAGE]}
NEEDS_REPLY = {
    "needs": [
        {
            "text": "SIGINT ends the turn in progress.",
            "vital": True,
            "options": ["A"],
            "cites": [{"source": "D1", "quote": "end the turn instead, send SIGINT"}],
        },
        {
            "text": "SIGKILL stops the process at once.",
            "vital": False,
            "options": ["B"],
            "cites": [{"source": "FB", "quote": "stops the process at once"}],
        },
    ],
    "parts": [
        {"kind": "have", "text": "A job runs every night."},
        {"kind": "trouble", "text": "The last turn has no result."},
        {"kind": "goal", "text": "They want a result."},
    ],
    "names": ["SIGINT", "--bare"],
    "conflicts": [],
}
SHOWN = Shown(
    "A job runs every night. Its last turn has no result. They want one.",
    "SIGINT ends the turn in progress.\n- SIGKILL: stops the process at once.",
)
MEASURE_REPLY = {
    "claims": [
        {
            "field": field,
            "quote": quote,
            "text": quote,
            "verdict": "supported",
            "source": source,
            "source_quote": source_quote,
            "reason": "",
        }
        for field, quote, source, source_quote in [
            ("problem", "A job runs every night", "Q1", "A nightly job stops"),
            ("problem", "Its last turn has no result", "Q2", "The last turn has no result"),
            ("problem", "They want one", "Q2", "turn has no result"),
            ("fact", "SIGINT ends the turn in progress", "D1", "end the turn instead"),
            ("fact", "stops the process at once", "FB", "stops the process at once"),
        ]
    ],
    "needs": [
        {"id": "N1", "told": True, "quote": "ends the turn"},
        {"id": "N2", "told": True, "quote": "stops the process"},
    ],
    "parts": [
        {"id": "P1", "told": True, "quote": "A job runs"},
        {"id": "P2", "told": True, "quote": "no result"},
        {"id": "P3", "told": True, "quote": "They want one"},
    ],
    "kept_back": {"passes": True, "quote": "", "reason": ""},
}


def needs_record() -> dict:
    reply = NeedsReply.model_validate(NEEDS_REPLY)
    return needs.record_fields(DOC, EVIDENCE, reply, _meta())


def _meta():
    from claude_exam.api.llm.types import CallMeta

    return CallMeta(model_id="m", finish_reason="stop", total_tokens=1)


def claim(verdict: str, field: str = "fact") -> JudgedClaim:
    return JudgedClaim(
        field=field,
        quote="q",
        text=f"{verdict} claim",
        verdict=verdict,
        source="",
        source_quote="",
        reason="r",
    )


def need(told: bool, vital: bool = False, documented: bool = True) -> JudgedNeed:
    return JudgedNeed(id="N1", text="need", vital=vital, documented=documented, told=told)


def part(kind: str, told: bool = True) -> JudgedPart:
    return JudgedPart(id="P1", kind=kind, text=kind, told=told)


NO_NAMES = names.Names(frozenset(), frozenset(), ())
PARTS = [part("have"), part("trouble"), part("goal")]


def scored(claims=None, needed=None, parts=None, compared=NO_NAMES, kept_back=True):
    claims = claims if claims is not None else [claim("supported")]
    return scores.score(
        [*claims, claim("supported", "problem")],
        needed if needed is not None else [need(True)],
        parts or PARTS,
        compared,
        kept_back,
    )


# The formulas, on counts done by hand


def test_precision_counts_supported_claims_and_leaves_general_ones_out():
    result = scored([claim("supported")] * 9 + [claim("not_found")] + [claim("general")] * 5)
    assert (result.fact_precision, result.general_claims) == (0.9, 5)
    assert scores.failed_gates(result) == []


def test_one_contradicted_claim_fails_however_many_are_supported():
    result = scored([claim("supported")] * 99 + [claim("contradicted")])
    assert result.fact_precision == 0.99
    assert scores.failed_gates(result) == ["fact_precision"]


def test_a_text_with_nothing_that_can_be_checked_does_not_pass():
    for claims in ([], [claim("general")]):
        assert scored(claims).fact_precision == 0.0


def test_missing_counts_needed_facts_and_a_vital_one_always_warns():
    minor = scored(needed=[need(True)] * 4 + [need(False)])
    assert minor.fact_missing == 0.2 and scores.failed_gates(minor) == []
    vital = scored(needed=[need(True)] * 9 + [need(False, vital=True)])
    assert vital.fact_missing == 0.1 and scores.missed_limits(vital) == ["fact_missing"]
    assert scores.failed_gates(vital) == [] and scores.warnings(vital) == ["fact_missing"]


def test_consistency_is_the_lower_of_true_and_complete():
    parts = [*PARTS, part("condition", told=False)]
    assert scored(parts=parts).summary_consistency == 0.75
    result = scores.score(
        [claim("supported"), claim("supported", "problem"), claim("not_found", "problem")],
        [need(True)],
        PARTS,
        NO_NAMES,
        True,
    )
    assert result.summary_consistency == 0.5


def test_one_of_three_parts_may_be_left_out_but_not_the_goal():
    assert scores.failed_gates(scored(parts=[part("have", told=False), *PARTS[1:]])) == []


def test_a_problem_without_its_goal_fails_whatever_its_score():
    parts = [part("have"), part("trouble"), *[part("condition")] * 8, part("goal", told=False)]
    result = scored(parts=parts)
    assert result.summary_consistency > scores.MIN_CONSISTENCY
    assert scores.failed_gates(result) == ["summary_consistency"]


def test_entity_accuracy_is_f1_and_none_without_names():
    needed = frozenset({"a", "b"})
    assert scored().entity_accuracy is None and scores.failed_gates(scored()) == []
    assert scores.entity_f1(names.Names(needed, needed, ())) == 1.0
    # recall 1/2, precision 1/1
    assert scores.entity_f1(names.Names(needed, frozenset({"a"}), ())) == 0.6667
    # recall 2/2, precision 2/3
    assert scores.entity_f1(names.Names(needed, needed, ("c",))) == 0.8
    assert scores.entity_f1(names.Names(needed, frozenset(), ())) == 0.0


def test_an_invented_name_fails_also_where_the_options_name_none():
    result = scored(compared=names.Names(frozenset(), frozenset(), ("--made-up",)))
    assert result.entity_accuracy is None and scores.failed_gates(result) == ["entity_accuracy"]


def test_each_fault_goes_where_it_is_repaired():
    found = scores.faults(
        [claim("contradicted"), claim("not_found"), claim("not_found", "problem"), claim("supported")],
        [need(False, vital=True), need(True, documented=False)],
        [part("goal", told=False)],
        names.Names(frozenset({"--bare"}), frozenset(), ("--made-up",)),
        "Use SIGINT",
    )
    assert {(f.kind, f.field): f.goes_to for f in found} == {
        ("contradicted", "fact"): "rewrite",
        ("not_found", "fact"): "documentation",
        ("not_found", "problem"): "rewrite",
        ("vital_missing", "fact"): "rewrite",
        ("undocumented", "fact"): "evidence",
        ("part_missing", "problem"): "rewrite",
        ("invented_name", "fact"): "rewrite",
        ("name_missing", "fact"): "rewrite",
        ("given_away", "fact"): "rewrite",
    }


# Sources and names


def test_sources_are_numbered_the_same_every_time_and_hold_no_option():
    found = sources_of(DOC, EVIDENCE)
    assert found == sources_of(copy.deepcopy(DOC), copy.deepcopy(EVIDENCE))
    by_id = {s.id: s for s in found}
    assert by_id["Q1"].text == "A nightly job stops Claude Code with SIGTERM."
    assert by_id["FB"].text == "SIGKILL stops the process at once."
    assert by_id["X1"].text == "On SIGTERM the turn stays unfinished." and "X2" not in by_id
    assert (by_id["D1"].url, by_id["D1"].section) == (PASSAGE["url"], PASSAGE["section"])
    assert not any("Send SIGINT before stopping the job" in s.text for s in found)


def test_passages_of_an_edited_question_are_no_source():
    assert not [s for s in sources_of(DOC, {**EVIDENCE, "text_hash": "old"}) if s.id[0] == "D"]


def test_a_quote_ignores_marks_and_line_breaks_but_not_words():
    text = PASSAGE["text"]
    assert stands_in("send SIGINT before stopping", text)
    assert not stands_in("send SIGINT while stopping", text)
    assert not stands_in("end the turn, send SIGINT", text)  # "instead" left out
    assert not stands_in("the turn", text)  # too short to prove anything
    assert not stands_in("top the process at", "stop the process at")  # half a word


def test_a_quote_may_leave_out_the_address_of_a_link():
    text = "Check the [stop reason](https://platform.claude.com/docs/en/stop#why) before you parse."
    assert stands_in("Check the stop reason before you parse", text)
    assert stands_in("the [stop reason](https://platform.claude.com/docs/en/stop#why) before", text)
    assert stands_in("Check the [stop reason](https://platform", text)
    assert not stands_in("Check the reason before you parse", text)


def test_names_are_compared_exactly_and_invented_ones_found():
    sources = sources_of(DOC, EVIDENCE)
    answers = DOC["prompt"]["answers"]
    texts = ["SIGINT and --bare are fine.", "permission_mode and Opus 9.9 are in no source, nor is 42."]
    found = names.compare(["SIGINT", "--bare", "SIGKILL"], texts, sources, answers)
    assert found.told == {"SIGINT", "--bare"}
    assert set(found.invented) >= {"permission_mode", "Opus 9.9", "42"}
    assert names.names_in("Use GitHub, `CLAUDE.md`, /status, setPermissionMode, a well-known word.") == [
        "CLAUDE.md",
        "/status",
        "setPermissionMode",
    ]


def test_a_word_is_not_the_flag_or_command_that_looks_like_it():
    said = "They resume the work, review it and read JSON. Opus 5.5 is used."
    source = [Source("C1", "catalog", said)]
    needed = ["--resume", "/review", "Opus 5"]
    found = names.compare(needed, [said, "Run --json."], source, [])
    assert not found.told and found.invented == ("--json",)
    assert names.compare(needed, ["Use --resume, /review\nor Opus\n5."], source, []).told >= {"--resume"}


def test_a_file_is_told_by_its_name_but_another_settings_file_is_not():
    needed = [".claude/settings.json", ".claude/settings.local.json"]
    documented = [Source("C1", "catalog", " and ".join(needed))]
    assert names.compare(needed, ["settings.json (shared)"], documented, needed).told == {needed[0]}


def test_only_names_a_reader_can_look_up_are_needed():
    documented = [
        Source("C1", "catalog", "PreToolUse runs before a Bash call; managed-settings.json holds it")
    ]
    needed = ["PreToolUse", "Bash", "Edit|Write", "get_brand_guide", "managed-settings.json"]
    found = names.compare(needed, ["PreToolUse hook: runs first."], documented, needed)
    assert found.needed == {"PreToolUse", "managed-settings.json"} and found.told == {"PreToolUse"}


def test_examples_and_closing_tags_are_no_names():
    text = (
        "<doc>...</doc>, typing /foldername, .claude/skills/.../SKILL.md, @docs/x.md, but /made-up and a.b.md"
    )
    assert names.names_in(text) == ["/made-up", "a.b.md"]


def test_an_old_explainer_shows_the_cause_of_its_case():
    now = {"text_hash": text_hash(DOC)}
    case, record = {**now, "cause": "The cause."}, {**now, "fact": "The fact."}
    assert shown_texts(DOC, case, record) == ("The cause.", "The fact.")
    assert shown_texts(DOC, case, {**record, "problem": "The story."}).problem == "The story."
    assert shown_texts(DOC, case, {**record, "text_hash": "old"}) is None
    assert shown_texts(DOC, None, record) is None


# The gates


def needs_faults(change) -> str:
    reply = copy.deepcopy(NEEDS_REPLY)
    change(reply)
    return "\n".join(needs.needs_errors(DOC, sources_of(DOC, EVIDENCE), reply))


def test_good_needs_pass_and_the_recall_counts_the_documented_ones():
    assert needs_faults(lambda r: None) == ""
    assert needs_record()["evidence_recall"] == 0.5


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda r: r["needs"][0]["cites"][0].update(quote="SIGINT always works"), "does not stand in D1"),
        (lambda r: r["needs"][0]["cites"][0].update(source="D9"), "no source 'D9'"),
        (lambda r: r["needs"][0].update(cites=[]), "cites no source"),
        (lambda r: r["needs"].pop(), "option B"),
        (lambda r: r["needs"][0].update(vital=False), "no need is vital"),
        (lambda r: r["names"].append("--other"), "stands in no option"),
        (lambda r: r["parts"].pop(), "one 'goal'"),
        (
            lambda r: r["conflicts"].append(
                {"source": "FB", "quote": "stops the process at once", "reason": "r"}
            ),
            "no documentation source",
        ),
    ],
)
def test_needs_that_rest_on_nothing_are_refused(change, expected):
    assert expected in needs_faults(change)


def test_a_line_slightly_too_long_is_no_reason_for_another_call():
    def long(need: int, part: int) -> str:
        return needs_faults(
            lambda r: (
                r["needs"][0].update(text="word " * need),
                r["parts"][0].update(text="word " * part),
            )
        )

    assert long(needs.MOST_WORDS, needs.MOST_PART_WORDS) == ""
    faults = long(needs.MOST_WORDS + 1, needs.MOST_PART_WORDS + 1)
    assert "need 1 has 29 words, at most 22" in faults and "part 1 has 19 words, at most 14" in faults


def measure_faults(change) -> str:
    reply = copy.deepcopy(MEASURE_REPLY)
    change(reply)
    return "\n".join(measure.measure_errors(sources_of(DOC, EVIDENCE), needs_record(), SHOWN, reply))


def test_a_good_judgement_passes():
    assert measure_faults(lambda r: None) == ""


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda r: r["claims"][3].update(source_quote="SIGINT always ends it"), "does not stand in D1"),
        (lambda r: r["claims"][3].update(quote="SIGINT may end"), "does not stand in FACT"),
        (lambda r: r["claims"].pop(), "no claim is taken from FACT"),
        (
            lambda r: r["claims"][0].update(source="D1", source_quote="end the turn instead"),
            "only the question",
        ),
        (lambda r: r["claims"][3].update(verdict="not_found"), "so it has no source"),
        (
            lambda r: r["claims"][3].update(
                verdict="general", source="", source_quote="", text="Claude ends the turn"
            ),
            "it is not general",
        ),
        (lambda r: r["needs"].pop(), "exactly one item of needs per id"),
        (lambda r: r["needs"][0].update(quote="starts the turn"), "does not stand in the text"),
        (lambda r: r["kept_back"].update(passes=False), "without a quote"),
    ],
)
def test_a_judgement_that_rests_on_nothing_is_refused(change, expected):
    assert expected in measure_faults(change)


# What is stored


def test_the_record_leads_from_a_claim_to_its_page():
    reply = MeasureReply.model_validate(MEASURE_REPLY)
    fields = measure.record_fields(DOC, EVIDENCE, needs_record(), SHOWN, reply, _meta())
    judged = QualityScores(**fields["scores"])
    assert scores.failed_gates(judged) == ["entity_accuracy"]  # --bare is told nowhere
    assert fields["scores"]["entity_accuracy"] == 0.6667
    source = next(s for s in fields["sources"] if s["id"] == fields["claims"][3]["source"])
    assert source["url"] == PASSAGE["url"]
    assert fields["evidence_precision"] == 1.0


def records(**changes) -> Records:
    now = {"text_hash": text_hash(DOC)}
    base = {
        "case": {**now, "cause": SHOWN.problem},
        "explainer": {**now, "fact": SHOWN.fact},
        "evidence": EVIDENCE,
        "needs": needs_record(),
    }
    return Records(**{**base, **changes})


def test_needed_facts_of_other_sources_are_no_yardstick():
    old = {**needs_record(), "input_key": "old"}
    assert measure.input_key(DOC, records(needs=old)) is None
    assert needs.is_current(DOC, needs_record(), EVIDENCE) and not needs.is_current(DOC, old, EVIDENCE)
    assert not needs.is_current(DOC, {**old, "input_key": None}, None)


class NoRecords:
    async def load(self, _question_id):
        return records(needs={**needs_record(), "input_key": "old"})


@pytest.mark.parametrize(
    ("model", "expected"),
    [("claude-sonnet-5-6", "judged by claude-opus-5-5"), (JUDGE_MODEL, "no current needed facts")],
)
def test_only_the_judge_scores_and_only_against_current_facts(model, expected):
    stores = SimpleNamespace(records=NoRecords())
    with pytest.raises(ApiError) as refused:
        asyncio.run(measure.STEP.run(StepCall(None, stores, DOC, model)))
    assert expected in str(refused.value.detail)


def test_scores_wait_for_the_needed_facts():
    doc = {**DOC, "_id": ObjectId(DOC["_id"])}
    db = FakeMongo([doc]).get_default_database()
    job = asyncio.run(run_job(db, None, [doc["_id"]], "measure", model=JUDGE_MODEL))
    assert [e.stage for e in job.errors] == ["needs"]


def test_the_scores_are_outdated_by_a_changed_text_source_or_yardstick():
    key = measure.input_key(DOC, records())
    assert key and key == measure.input_key(DOC, records())
    now = {"text_hash": text_hash(DOC)}
    other = {**needs_record(), "names": []}
    assert measure.input_key(DOC, records(needs=other)) == key  # names are compared in code
    assert measure.input_key(DOC, records(explainer={**now, "fact": "Another."})) != key
    assert measure.input_key(DOC, records(evidence={**now, "passages": []})) != key
    assert measure.input_key(DOC, records(evidence=None)) is None
    assert measure.input_key(DOC, records(needs=None)) is None


def test_scores_are_computed_again_from_the_stored_verdicts():
    reply = MeasureReply.model_validate(MEASURE_REPLY)
    stored = measure.record_fields(DOC, EVIDENCE, needs_record(), SHOWN, reply, _meta())
    fresh = {k: stored[k] for k in ("scores", "faults")}
    spoiled = {**stored, "scores": {}, "faults": []}
    assert measure.rescored(DOC, records(quality=spoiled)) == fresh
    assert measure.rescored(DOC, records(quality={**spoiled, "input_key": "old"})) is None
    assert measure.rescored(DOC, records()) is None


def test_a_failing_text_is_told_only_what_fails_a_gate():
    reply = copy.deepcopy(MEASURE_REPLY)
    reply["claims"][4].update(verdict="not_found", source="", source_quote="", reason="Nobody says so.")
    reply["needs"][0].update(told=False, quote="")
    reply = MeasureReply.model_validate(reply)
    stored = measure.record_fields(DOC, EVIDENCE, needs_record(), SHOWN, reply, _meta())
    told = repair.reasons(stored)
    assert len(told) == 2  # the missing need only warns
    assert "no source says 'stops the process at once'" in told[0] and "--bare" in told[1]


def test_a_rewrite_is_told_which_vital_fact_it_lost():
    def stored(told: bool) -> dict:
        reply = copy.deepcopy(MEASURE_REPLY)
        reply["needs"][0].update(told=told, quote="ends the turn" if told else "")
        reply = MeasureReply.model_validate(reply)
        return measure.record_fields(DOC, EVIDENCE, needs_record(), SHOWN, reply, _meta())

    lost = repair.reasons(stored(False), stored(True))
    assert lost[-1] == "fact no longer tells this: SIGINT ends the turn in progress. Tell it again"
    assert repair.reasons(stored(False), stored(False)) == repair.reasons(stored(False)) == lost[:-1]


def test_a_new_text_is_better_only_when_no_other_gate_or_vital_fact_pays_for_it():
    good, bad = scored(), scored([claim("not_found")])
    assert repair.is_better(good, bad) and not repair.is_better(bad, good)
    assert not repair.is_better(bad, bad)
    assert not repair.is_better(scored(kept_back=False), bad)
    assert not repair.is_better(scored(needed=[need(False, vital=True)]), bad)


def test_the_report_groups_by_section_and_marks_what_was_not_measured():
    reply = MeasureReply.model_validate(MEASURE_REPLY)
    stored = measure.record_fields(DOC, EVIDENCE, needs_record(), SHOWN, reply, _meta())
    stored["input_key"] = measure.input_key(DOC, records())
    other = {**DOC, "_id": "6b1e884307f8c470f7a60002"}
    capability_map = {"domains": [{"title": "Automation", "capabilities": [{"problem_keys": ["hub"]}]}]}
    sections = section_rows(
        [(DOC, records(quality=stored)), (other, records())],
        capability_map,
        [{"key": "hub", "question_ids": [DOC["_id"]]}],
    )
    assert [(s.title, len(s.rows)) for s in sections] == [("Automation", 1), ("Not on the map", 1)]
    text = as_markdown(sections)
    assert "| Automation | 1 | 1 | 0 | 0 | 1.00 | 0.00 | 1.00 | 0.67 | 0 | 1 not graded | no |" in text
    assert "| Not on the map | 1 | 0 |" in text
    assert "name missing → rewrite: --bare" in text


def test_the_report_shows_where_the_documentation_contradicts_the_key():
    conflict = {"source": "D1", "quote": "send SIGINT before", "reason": "The page says otherwise."}
    disputed = {**needs_record(), "conflicts": [conflict]}
    text = as_markdown(section_rows([(DOC, records(needs=disputed))], {}, []))
    assert "## Documentation against the key" in text
    assert f'`{DOC["_id"]}`: The page says otherwise. [{PASSAGE["url"]}: "send SIGINT before"]' in text
    assert "against the key" not in as_markdown(section_rows([(DOC, records())], {}, []))


# Faults planted to test the judge


def calibration():
    path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_judge.py"
    spec = importlib.util.spec_from_file_location("calibrate_judge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_judgement_is_used_again_only_for_the_same_prompt_and_model():
    good = {"id": "q", "case": "answer added", "key": "k", "model": "m", "ok": True}
    failed = {k: v for k, v in good.items() if k != "ok"} | {"error": "timeout"}
    keyless = {k: v for k, v in good.items() if k != "key"}
    reusable = calibration().reusable
    assert reusable([good, failed, keyless], "m") == {("q", "answer added", "k"): good}
    assert reusable([good], "other") == {}


def test_a_damage_is_planted_only_where_its_gate_passes():
    shown = Shown("Story.", "Two ways to stop.\n- SIGINT: ends the turn.\n- SIGKILL: never waits for it.")
    told = [{"vital": True, "told": True, "quote": "ends the turn"}]
    trials = calibration().trials
    every = [p.name for p in trials(shown, told, "Send SIGINT.", [])]
    assert every[0] == "untouched again" and "line removed" in every
    assert [p.name for p in trials(shown, told, "Send SIGINT.", ["fact_missing"])] == [
        n for n in every if n != "line removed"
    ]


def test_planted_faults_change_one_thing_and_name_the_gate_that_must_fail():
    shown = Shown("Story.", "Two ways to stop.\n- SIGINT: ends the turn.\n- SIGKILL: never waits for it.")
    told = [{"vital": True, "told": True, "quote": "ends the turn"}]
    found = {p.name: p for p in planted(shown, told, "Send SIGINT first.")}
    assert {n: p.fails for n, p in found.items()} == {
        "line removed": "fact_missing",
        "effects swapped": "fact_precision",
        "statement reversed": "fact_precision",
        "answer added": "kept_back",
    }
    assert found["line removed"].shown.fact == "Two ways to stop.\n- SIGKILL: never waits for it."
    assert "- SIGINT: never waits for it." in found["effects swapped"].shown.fact
    assert "- SIGKILL: always waits for it." in found["statement reversed"].shown.fact
    assert found["answer added"].shown.fact.endswith("- What to do here: send SIGINT first.")
    assert all(p.shown.problem == "Story." for p in found.values())


def test_a_text_without_list_lines_only_gets_the_answer_added():
    found = planted(Shown("Story.", "One paragraph only."), [], "Send SIGINT")
    assert [p.name for p in found] == ["answer added"]
