"""The scores of a question's texts, their limits, and where each fault is repaired. Pure: the
judge (`steps/measure.py`) only says what each claim, needed fact and part is; every number
comes from here.

- **fact precision**: supported claims of `fact` / its claims (as in Ragas' FactualCorrectness).
- **fact missing**: needed facts `fact` does not tell / needed facts.
- **summary consistency** of `problem`: the lower of its supported claims / its claims and the
  parts of the situation it tells / the parts (DeepEval's summary score: min(alignment,
  coverage)).
- **entity accuracy**: F1 of the exact names (settings, commands, files, models): those the
  options rely on against those the texts use. None when the options name none.
- **kept back**: no text names, advises or judges an option.

A `general` claim (what a commit is) is about no Claude feature, so no documentation can
support it: it counts neither for nor against.
"""

from collections import Counter
from typing import NamedTuple

from claude_exam.api.pipeline.schemas.quality import (
    ClaimVerdict,
    Fault,
    JudgedClaim,
    JudgedNeed,
    JudgedPart,
    QualityScores,
)

# Set from the labelled questions (2026-12-26, the user's decision). Most questions have 3 or 4
# parts, so a higher consistency would let no text leave out even one.
MIN_PRECISION = 0.90
MAX_MISSING = 0.20
MIN_CONSISTENCY = 0.65
MIN_ENTITIES = 0.90
# Reported, but fails no question until the needed facts are stable: the judge agreed with only
# 37 of 57 labels, and a list written again can turn the verdict.
WARNINGS = frozenset({"fact_missing"})
# The parts without which `problem` tells no problem.
REQUIRED_PARTS = frozenset({"trouble", "goal"})
# A section is good when so many of its questions pass and none has a contradicted claim.
MIN_SECTION_PASSED = 0.95


class Names(NamedTuple):
    """The exact names of a question's texts, compared in code (`names.py`)."""

    needed: frozenset[str]
    told: frozenset[str]
    # Names and values the texts use that stand in no source.
    invented: tuple[str, ...]


def ratio(part: int, whole: int, empty: float) -> float:
    return round(part / whole, 4) if whole else empty


def _count(claims: list[JudgedClaim], field: str) -> Counter[ClaimVerdict]:
    return Counter(c.verdict for c in claims if c.field == field)


def entity_f1(names: Names) -> float | None:
    if not names.needed:
        return None
    told = len(names.needed & names.told)
    recall = told / len(names.needed)
    used = told + len(names.invented)
    precision = told / used if used else 0.0
    return round(2 * precision * recall / (precision + recall), 4) if told else 0.0


def score(
    claims: list[JudgedClaim],
    needs: list[JudgedNeed],
    parts: list[JudgedPart],
    names: Names,
    kept_back: bool,
) -> QualityScores:
    fact, problem = _count(claims, "fact"), _count(claims, "problem")
    checked = fact.total() - fact["general"]
    told_of = problem.total() - problem["general"]
    missing = [n for n in needs if not n.told]
    return QualityScores(
        # A text without one claim that can be checked proves nothing.
        fact_precision=ratio(fact["supported"], checked, 0.0),
        fact_missing=ratio(len(missing), len(needs), 0.0),
        summary_consistency=min(
            ratio(problem["supported"], told_of, 0.0), ratio(sum(p.told for p in parts), len(parts), 0.0)
        ),
        entity_accuracy=entity_f1(names),
        kept_back=kept_back,
        contradicted_fact=fact["contradicted"],
        contradicted_problem=problem["contradicted"],
        vital_missing=sum(n.vital for n in missing),
        required_parts_missing=sum(p.kind in REQUIRED_PARTS and not p.told for p in parts),
        invented_names=list(names.invented),
        general_claims=fact["general"] + problem["general"],
    )


def missed_limits(s: QualityScores) -> list[str]:
    """The metrics whose limit the question misses, the warnings too."""
    gates = {
        "fact_precision": s.fact_precision >= MIN_PRECISION and not s.contradicted_fact,
        "fact_missing": s.fact_missing <= MAX_MISSING and not s.vital_missing,
        "summary_consistency": s.summary_consistency >= MIN_CONSISTENCY
        and not s.contradicted_problem
        and not s.required_parts_missing,
        "entity_accuracy": (s.entity_accuracy is None or s.entity_accuracy >= MIN_ENTITIES)
        and not s.invented_names,
        "kept_back": s.kept_back,
    }
    return [name for name, passed in gates.items() if not passed]


def failed_gates(s: QualityScores) -> list[str]:
    """What the question fails for ([]: it passes). Always computed from the stored scores, so a
    changed limit needs no new measurement."""
    return [name for name in missed_limits(s) if name not in WARNINGS]


def warnings(s: QualityScores) -> list[str]:
    return [name for name in missed_limits(s) if name in WARNINGS]


def faults(
    claims: list[JudgedClaim],
    needs: list[JudgedNeed],
    parts: list[JudgedPart],
    names: Names,
    given_away: str,
) -> list[Fault]:
    """Every fault with the place that can repair it: the text (`rewrite`; the writer always
    had a missing fact, since each comes from the question's own sources), the facts catalog
    (`documentation`) or the choice of passages (`evidence`, which fails no gate)."""
    found = []
    for c in claims:
        if c.verdict == "contradicted":
            found.append(
                Fault(kind="contradicted", field=c.field, what=c.text, goes_to="rewrite", why=c.reason)
            )
        elif c.verdict == "not_found":
            # What `problem` tells can only come from the question.
            where = "documentation" if c.field == "fact" else "rewrite"
            found.append(Fault(kind="not_found", field=c.field, what=c.text, goes_to=where, why=c.reason))
    for n in needs:
        if not n.told:
            found.append(
                Fault(
                    kind="vital_missing" if n.vital else "missing",
                    field="fact",
                    what=n.text,
                    goes_to="rewrite",
                    why="",
                )
            )
        if not n.documented:
            found.append(
                Fault(
                    kind="undocumented",
                    field="fact",
                    what=n.text,
                    goes_to="evidence",
                    why="no passage or catalog fact",
                )
            )
    found += [
        Fault(kind="part_missing", field="problem", what=p.text, goes_to="rewrite", why=p.kind)
        for p in parts
        if not p.told
    ]
    found += [
        Fault(kind="invented_name", field="fact", what=name, goes_to="rewrite", why="stands in no source")
        for name in names.invented
    ]
    found += [
        Fault(kind="name_missing", field="fact", what=name, goes_to="rewrite", why="an option relies on it")
        for name in sorted(names.needed - names.told)
    ]
    if given_away:
        found.append(Fault(kind="given_away", field="fact", what=given_away, goes_to="rewrite", why=""))
    return found
