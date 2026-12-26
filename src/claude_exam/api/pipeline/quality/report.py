"""The stored scores as a report per section of the capability map. Pure. Holds the key."""

from collections import Counter
from typing import NamedTuple

from claude_exam.api.content.source import source_parts
from claude_exam.api.pipeline.quality.scores import MIN_SECTION_PASSED, failed_gates, warnings
from claude_exam.api.pipeline.quality.sources import sources_of
from claude_exam.api.pipeline.records import Records
from claude_exam.api.pipeline.schemas.quality import QualityScores
from claude_exam.api.pipeline.steps import measure, needs

METRICS = (
    ("fact_precision", "Fact precision"),
    ("fact_missing", "Fact missing"),
    ("summary_consistency", "Summary consistency"),
    ("entity_accuracy", "Entity accuracy"),
)


class Row(NamedTuple):
    question_id: str
    stem: str
    # The `question_quality` record; None when the question was not measured.
    quality: dict | None
    # The scores are of the texts, sources and prompt as they are today.
    current: bool
    # "passed", "not passed" or "not graded": the pass/fail grader (`steps/grade.py`).
    grader: str
    # Where the documentation contradicts the answer key, as (page, quote, reason).
    against_key: tuple[tuple[str, str, str], ...] = ()

    @property
    def failed(self) -> list[str]:
        return failed_gates(QualityScores(**self.quality["scores"]))

    @property
    def warned(self) -> list[str]:
        return warnings(QualityScores(**self.quality["scores"]))


class Section(NamedTuple):
    title: str
    rows: list[Row]


def _grader(records: Records) -> str:
    grade = (records.explainer or {}).get("grade")
    return "not graded" if not grade else "passed" if grade["passed"] else "not passed"


def _against_key(doc: dict, records: Records) -> tuple[tuple[str, str, str], ...]:
    if not needs.is_current(doc, records.needs, records.evidence):
        return ()
    url = {s.id: s.url for s in sources_of(doc, records.evidence)}
    return tuple((url[c["source"]], c["quote"], c["reason"]) for c in records.needs["conflicts"])


def section_rows(
    loaded: list[tuple[dict, Records]], capability_map: dict, problems: list[dict]
) -> list[Section]:
    """The questions by domain of the map, in its order; one of two hubs is listed once."""
    hub_ids = {p["key"]: p.get("question_ids") or [] for p in problems}
    title_of: dict[str, str] = {}
    titles = []
    for domain in capability_map.get("domains") or []:
        titles.append(domain["title"])
        for capability in domain.get("capabilities") or []:
            for key in capability.get("problem_keys") or []:
                for question_id in hub_ids.get(key, []):
                    title_of.setdefault(question_id, domain["title"])
    grouped: dict[str, list[Row]] = {t: [] for t in [*titles, "Not on the map"]}
    for doc, records in loaded:
        question_id, quality = str(doc["_id"]), records.quality
        current = bool(quality) and quality.get("input_key") == measure.input_key(doc, records)
        grouped[title_of.get(question_id, "Not on the map")].append(
            Row(
                question_id,
                source_parts(doc)[1],
                quality,
                current,
                _grader(records),
                _against_key(doc, records),
            )
        )
    return [Section(t, rows) for t, rows in grouped.items() if rows]


def _mean(rows: list[Row], metric: str) -> str:
    values = [r.quality["scores"][metric] for r in rows if r.quality["scores"][metric] is not None]
    return f"{sum(values) / len(values):.2f}" if values else "n/a"


def is_good(measured: list[Row]) -> bool:
    """At least 95% pass (one may fail in a section of 5 to 20) and nothing is contradicted."""
    failing = sum(bool(r.failed) for r in measured)
    allowed = max(int(len(measured) >= 5), int(len(measured) * (1 - MIN_SECTION_PASSED)))
    contradicted = sum(
        r.quality["scores"]["contradicted_fact"] + r.quality["scores"]["contradicted_problem"]
        for r in measured
    )
    return bool(measured) and failing <= allowed and not contradicted


def _question(row: Row) -> list[str]:
    q = row.quality
    s = q["scores"]
    numbers = ", ".join(
        f"{title.lower()} {'n/a' if s[key] is None else format(s[key], '.2f')}" for key, title in METRICS
    )
    lines = [
        f"#### `{row.question_id}`",
        "",
        f"{' '.join(row.stem.split())[:220]}",
        "",
        f"- fails: **{', '.join(row.failed)}** ({numbers}); grader: {row.grader}",
        f"- going on: {q['problem']}",
        f"- need to know: {' / '.join(q['fact'].splitlines())}",
    ]
    where = {c["id"]: c for c in q["sources"]}
    by_text = {c["text"]: c for c in q["claims"]}
    for f in q["faults"]:
        if f["goes_to"] == "evidence":
            continue
        line = f"- {f['kind'].replace('_', ' ')} → {f['goes_to']}: {f['what']}"
        if f["why"]:
            line += f" ({f['why']})"
        claim = by_text.get(f["what"])
        if claim and claim["source"]:
            source = where[claim["source"]]
            line += f' [{claim["source"]} {source["url"] or source["kind"]}: "{claim["source_quote"]}"]'
        lines.append(line)
    return [*lines, ""]


def as_markdown(sections: list[Section]) -> str:
    head = [
        "Section",
        "Questions",
        "Measured",
        "Pass",
        "Warned",
        *(t for _, t in METRICS),
        "Contradicted",
        "Grader",
        "Good",
    ]
    out = [
        "# Quality of the texts read before answering",
        "",
        "Holds the answer key. Fact missing: lower is better, and it only warns; the others: higher.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
    ]
    details = []
    for title, rows in sections:
        measured = [r for r in rows if r.quality and r.current]
        grades = Counter(r.grader for r in rows)
        grader = ", ".join(f"{n} {name}" for name, n in sorted(grades.items()))
        if not measured:
            out.append(f"| {title} | {len(rows)} | 0 |" + " |" * 7 + f" {grader} | |")
            continue
        passed = sum(not r.failed for r in measured)
        contradicted = sum(
            bool(r.quality["scores"]["contradicted_fact"] + r.quality["scores"]["contradicted_problem"])
            for r in measured
        )
        cells = [
            title,
            str(len(rows)),
            str(len(measured)),
            str(passed),
            str(sum(bool(r.warned) for r in measured)),
            *(_mean(measured, key) for key, _ in METRICS),
            str(contradicted),
            grader,
            "yes" if is_good(measured) else "no",
        ]
        out.append("| " + " | ".join(cells) + " |")
        failing = sorted(
            (r for r in measured if r.failed),
            key=lambda r: (-len(r.failed), r.question_id),
        )
        if failing:
            details += [f"## {title}", ""]
            details += [line for r in failing for line in _question(r)]
        if kinds := Counter(f["kind"] for r in measured for f in r.quality["faults"]):
            listed = ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in kinds.most_common())
            details += [f"Faults in {title}: {listed}.", ""]
    disputed = [
        f'- `{r.question_id}`: {reason} [{url}: "{quote}"]'
        for _, rows in sections
        for r in rows
        for url, quote, reason in r.against_key
    ]
    if disputed:
        title = "## Documentation against the key"
        out += ["", title, "", "For a person to decide; their texts are not rewritten.", "", *disputed]
    return "\n".join([*out, "", *details])
