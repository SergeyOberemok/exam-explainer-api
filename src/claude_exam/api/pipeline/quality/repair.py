"""What a failing text is told when it is written again, and whether the new one is better.
Pure; the loop is `cli/rewrite_failing.py`."""

from claude_exam.api.pipeline.quality.scores import failed_gates
from claude_exam.api.pipeline.schemas.quality import QualityScores


def _lost(record: dict, before: dict) -> list[str]:
    """The vital facts the texts of `before` told and those of `record` do not."""
    told = {n["id"] for n in before["needs"] if n["told"]}
    return [n["text"] for n in record["needs"] if n["vital"] and not n["told"] and n["id"] in told]


def reasons(record: dict, before: dict | None = None) -> list[str]:
    """Why the texts of a `question_quality` record fail, as sentences the writer can act on.
    Only what fails a gate: a warning is no reason to touch a text. A rewrite of the texts of
    `before` must also not lose a vital fact they told (`is_better`)."""
    failed = failed_gates(QualityScores(**record["scores"]))
    sources = {s["id"]: s for s in record["sources"]}
    found = []
    for c in record["claims"]:
        gate = "fact_precision" if c["field"] == "fact" else "summary_consistency"
        if gate not in failed:
            continue
        if c["verdict"] == "contradicted":
            said = sources[c["source"]]["text"]
            found.append(f"{c['field']}: {c['quote']!r} is wrong. {c['reason']} The source says: {said}")
        elif c["verdict"] == "not_found":
            found.append(
                f"{c['field']}: no source says {c['quote']!r}. {c['reason']} Say only what the message "
                "says about it, or leave it out"
            )
    if "summary_consistency" in failed:
        found += [
            f"problem does not tell the {p['kind']}: {p['text']} Tell its point in simple words, "
            "without the answer"
            for p in record["parts"]
            if not p["told"]
        ]
    if "entity_accuracy" in failed:
        found += [
            f"fact does not name {f['what']}, which an option relies on: name it exactly and say what it does"
            if f["kind"] == "name_missing"
            else f"{f['what']!r} stands in no source: leave it out"
            for f in record["faults"]
            if f["kind"] in ("name_missing", "invented_name")
        ]
    if "kept_back" in failed:
        kept = record["kept_back"]
        found.append(f"{kept['quote']!r} gives the answer away. {kept['reason']}")
    if before is not None:
        found += [f"fact no longer tells this: {text} Tell it again" for text in _lost(record, before)]
    return found


def is_better(new: QualityScores, old: QualityScores) -> bool:
    """Fewer gates fail, none that passed before, and no vital fact got lost on the way."""
    now, before = set(failed_gates(new)), set(failed_gates(old))
    return now < before and new.vital_missing <= old.vital_missing
