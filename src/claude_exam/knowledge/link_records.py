"""The question links, cases and campaigns as the vault and the knowledge graph read them
(pure): one shape for the graph built from MongoDB (`scripts/graph_report.py`) and the one
built from the vault's export (`scripts/export_raw.py`, `knowledge/vault.py`). They hold
the answer key: study and review material, never sent to the game."""

from collections.abc import Iterable

CASE_FIELDS = ("starts_from", "symptom", "cause", "fixed", "leaves_open")
CAMPAIGN_FIELDS = ("domain", "kind", "title", "goal", "opening", "meter", "acts", "bridges", "endings")


def letter(index: int | None) -> str | None:
    return None if index is None else chr(ord("a") + index)


def case_of(record: dict) -> dict:
    """A `question_case` record as a question's export holds it."""
    return {
        **{f: record.get(f) or "" for f in CASE_FIELDS},
        "if_wrong": [{"answer": letter(w["index"]), "then": w["then"]} for w in record.get("if_wrong") or []],
    }


def explainer_of(record: dict) -> dict:
    """A `question_explainer` record as a question's export holds it."""
    trap = record["trap"]
    return {
        **({"problem": record["problem"]} if record.get("problem") else {}),
        "fact": record.get("fact") or "",
        **({"analogy": record["analogy"]} if record.get("analogy") else {}),
        "tests": list(record["tests"]),
        "options": [
            {
                "answer": letter(o["index"]),
                "results": [{"passes": r["passes"], "result": r["result"]} for r in o["results"]],
                **({"why": o["why"]} if o.get("why") else {}),
            }
            for o in record["options"]
        ],
        "trap": {"answer": letter(trap["index"]), "shared": trap["shared"], "difference": trap["difference"]},
        "terms": [{"term": t["term"], "meaning": t["meaning"]} for t in record.get("terms") or []],
        "ignore": list(record.get("ignore") or []),
        "rule": record["rule"],
    }


def _link(e: dict, served: bool) -> dict:
    audit = e.get("audit") or {}
    return {
        "source": e["source"],
        "target": e["target"],
        "type": e["type"],
        "answer": letter(e.get("answer")),
        "line": e.get("line") or "",
        "why": e.get("why") or "",
        "audit": audit.get("verdict") or "",
        "audit_reason": audit.get("reason") or "",
        "served": served,
    }


def links_of(records: Iterable[dict], campaigns: Iterable[dict], current: set[str]) -> dict:
    """`links`, one per pair and type, and `dropped` (what the audit rejected), between questions of
    `current` (those whose case fits their text). `served` marks a link a campaign sends as
    a door. The doors no reply holds (NEXT, SAME_CASE, which code and the campaign made)
    are links too."""
    records = sorted(records, key=lambda r: (r["round"], r["question_id"], r["direction"]))
    doors = {
        (a, d["target"], d["type"]): d
        for c in campaigns
        for a, ds in (c.get("doors") or {}).items()
        for d in ds
    }

    def inside(e: dict) -> bool:
        return e["source"] in current and e["target"] in current

    links: dict[tuple[str, str, str], dict] = {}
    for r in records:
        for e in filter(inside, r.get("links") or []):
            key = (e["source"], e["target"], e["type"])
            door = doors.get(key)
            links.setdefault(key, _link(e, bool(door) and door["line"] == e["line"]))
    for (a, b, type_), d in doors.items():
        e = {**d, "source": a}
        if inside(e):
            links.setdefault((a, b, type_), _link(e, True))
    return {
        "links": sorted(links.values(), key=lambda e: (e["source"], e["target"], e["type"])),
        "dropped": sorted(
            (_link(e, False) for r in records for e in filter(inside, r.get("dropped") or [])),
            key=lambda e: (e["source"], e["target"], e["type"]),
        ),
    }


def campaign_of(doc: dict) -> dict:
    """A stored campaign without its doors, which are links (`links_of`)."""
    return {f: doc.get(f) for f in CAMPAIGN_FIELDS}


def places(campaign: dict) -> list[tuple[dict, str]]:
    """(act, question id) along the campaign's path."""
    return [(a, q) for a in campaign.get("acts") or [] for q in a.get("question_ids") or []]
