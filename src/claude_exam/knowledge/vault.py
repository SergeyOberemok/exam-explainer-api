"""The knowledge graph's inputs read from the study vault instead of MongoDB: `raw/` (the
export of the database) and the vault's curated JSON (`Wiki/problems.json`,
`Wiki/capability_map.json`, `Wiki/relations.json`, each falling back to its copy in
`raw/` from the last export). So the vault's MCP server and the relation proposals see
the curation as it is in the vault, before it is pushed.

Pure reading; nothing here writes. A malformed file reads as missing (the vault's own
scripts, `build_wiki.py` and `push_findings.py`, are what report it).
"""

import json
from pathlib import Path

from claude_exam.knowledge.graph import GraphInputs


def _read(path: Path):
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _curated(vault: Path, wiki_name: str, raw_name: str):
    """A curated file of the vault, else its copy in raw/ (None when neither reads)."""
    data = _read(vault / "Wiki" / wiki_name)
    return data if data is not None else _read(vault / "raw" / raw_name)


def records(vault: str | Path) -> dict[str, dict]:
    """Every exported question of raw/, by id."""
    out = {}
    for path in sorted(Path(vault, "raw").glob("*.json")):
        if path.name.startswith("_"):
            continue
        d = _read(path)
        if isinstance(d, dict) and isinstance(d.get("id"), str):
            out[d["id"]] = d
    return out


def problems(vault: str | Path) -> list[dict]:
    """The problem hubs in vault order, as the graph reads them (`key`, `title`,
    `summary`, `question_ids`, `order`); a hub not pushed yet (no key) is left out."""
    data = _curated(Path(vault), "problems.json", "_problems.json") or {}
    out = []
    for order, p in enumerate(data.get("problems") or []):
        if isinstance(p, dict) and p.get("key"):
            out.append(
                {
                    "key": p["key"],
                    "title": p.get("title") or p["key"],
                    "summary": p.get("summary") or "",
                    "question_ids": list(p.get("questions") or p.get("question_ids") or []),
                    "see": list(p.get("see") or []),
                    "order": order,
                }
            )
    return out


def capability_map(vault: str | Path) -> dict | None:
    """The capability map in its stored shape (`problem_keys`), or None."""
    data = _curated(Path(vault), "capability_map.json", "_capability_map.json")
    if not isinstance(data, dict):
        return None
    return {
        "root": data.get("root") or "",
        "domains": [
            {
                "key": d.get("key", ""),
                "title": d.get("title", ""),
                "summary": d.get("summary", ""),
                "order": i,
                "capabilities": [
                    {"title": c.get("title", ""), "problem_keys": list(c.get("problems") or [])}
                    for c in d.get("capabilities") or []
                ],
            }
            for i, d in enumerate(data.get("domains") or [])
            if isinstance(d, dict)
        ],
        "relations": list(data.get("relations") or []),
    }


def relations(vault: str | Path) -> dict | None:
    """The curated relations (`hubs`, `objectives` edge lists), or None."""
    data = _curated(Path(vault), "relations.json", "_relations.json")
    if not isinstance(data, dict):
        return None
    return {side: [e for e in data.get(side) or [] if isinstance(e, dict)] for side in ("hubs", "objectives")}


def question_links(vault: str | Path) -> dict:
    """The links between questions, `links` and `dropped` (`link_records.links_of`), as the
    last export wrote them; both empty without one."""
    data = _read(Path(vault) / "raw" / "_question_links.json")
    data = data if isinstance(data, dict) else {}
    return {k: [e for e in data.get(k) or [] if isinstance(e, dict)] for k in ("links", "dropped")}


def campaigns(vault: str | Path) -> list[dict]:
    """The campaigns the game plays (`link_records.campaign_of`), from the last export."""
    data = _read(Path(vault) / "raw" / "_campaigns.json")
    return [c for c in (data if isinstance(data, dict) else {}).get("campaigns") or [] if isinstance(c, dict)]


def graph_inputs(vault: str | Path, reviewed_only: bool = False) -> GraphInputs:
    """The graph's inputs from the vault (see the module docstring)."""
    vault = Path(vault)
    recs = records(vault)
    objective_titles: dict[str, str] = {}
    questions, objectives, tags, entities = {}, {}, {}, {}
    for qid, d in recs.items():
        scenario = d.get("scenario") or {}
        questions[qid] = {
            "chapter": scenario.get("key", "") if isinstance(scenario, dict) else "",
            "stage": (d.get("story") or {}).get("stage", ""),
        }
        obj = d.get("objectives")
        obj = obj if isinstance(obj, dict) else {}
        keys = [k.get("key") for k in obj.get("keys") or [] if isinstance(k, dict) and k.get("key")]
        for k in obj.get("keys") or []:
            if isinstance(k, dict) and k.get("key"):
                objective_titles.setdefault(k["key"], k.get("title") or k["key"])
        letters = "abcdefghij"
        distractors = [None] * len(d.get("answers") or [])
        for x in obj.get("distractors") or []:
            if not isinstance(x, dict):
                continue
            i = letters.find(str(x.get("answer") or "")[:1].lower())
            if 0 <= i < len(distractors):
                distractors[i] = {"confused_with": x.get("confused_with")}
            if x.get("confused_with") and x.get("confused_with_title"):
                objective_titles.setdefault(x["confused_with"], x["confused_with_title"])
        objectives[qid] = {"objectives": keys, "distractors": distractors}
        tags[qid] = list(d.get("tags") or [])
        game = d.get("game") or {}
        entities[qid] = [
            m.get("entity")
            for m in [*(game.get("cast") or []), *(game.get("actions") or [])]
            if isinstance(m, dict) and m.get("entity")
        ]
    return GraphInputs(
        questions=questions,
        objectives=objectives,
        problems=problems(vault),
        capability_map=capability_map(vault),
        tags=tags,
        entities=entities,
        objective_titles=objective_titles,
        relations=relations(vault),
        question_links=question_links(vault)["links"],
        reviewed_only=reviewed_only,
    )
