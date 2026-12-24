"""The curated relations between hubs and between objectives, `Wiki/relations.json`."""

import json
import os

from qlib.text import SLUG
from qlib.vault import read_json

# The relations Claude curates between problem hubs and between learning objectives (typed
# edges; proposed by ICA, reviewed by the user), and their copy in raw/ after the last push.
RELATIONS_REL = os.path.join("Wiki", "relations.json")


RAW_RELATIONS_REL = os.path.join("raw", "_relations.json")


HUB_RELATION_TYPES = ("REQUIRES", "CONTRASTS_WITH", "SAME_PRINCIPLE", "LEADS_TO", "ADVANCED_OF")


OBJECTIVE_RELATION_TYPES = ("REQUIRES",)


RELATION_STATUSES = ("proposed", "reviewed")


def load_relations(vault, rel=RELATIONS_REL):
    """The curated relations in `rel` as (relations, errors): relations is None when the
    file is missing or malformed (errors say why):

        {"hubs": [{"source": problem key, "target": problem key, "type": HUB_RELATION_TYPES,
                   "why": str, "evidence": [question id], "status": "proposed"|"reviewed"}],
         "objectives": [{... objective keys, type "REQUIRES", no evidence}]}

    Other top-level keys (e.g. updated) and an edge's other keys (e.g. "note") are kept:
    the file's extra keys in "extra", an edge's in its "extra". The keys, cycles and
    evidence are checked by the push (`findings.rules.relation_faults`) and build_wiki.py."""
    data, errors = read_json(vault, rel)
    if data is None:
        return None, errors
    if not isinstance(data, dict):
        return None, [f"{rel}: expected an object with 'hubs' and 'objectives' lists"]
    out = {}
    for side, types in (("hubs", HUB_RELATION_TYPES), ("objectives", OBJECTIVE_RELATION_TYPES)):
        items = data.get(side, [])
        if not isinstance(items, list):
            errors.append(f"{rel}: '{side}' must be a list")
            continue
        edges = []
        for n, e in enumerate(items, 1):
            where = f"{rel} {side} {n}"
            if not isinstance(e, dict):
                errors.append(f"{where}: not an object")
                continue
            ends = [e.get("source"), e.get("target")]
            if not all(isinstance(k, str) and SLUG.fullmatch(k) for k in ends):
                errors.append(f"{where}: 'source' and 'target' must be keys (kebab-case)")
                continue
            where = f"{rel} {side} {ends[0]} -{e.get('type')}-> {ends[1]}"
            if e.get("type") not in types:
                errors.append(f"{where}: 'type' must be one of {', '.join(types)}")
            if not isinstance(e.get("why"), str) or not e["why"].strip():
                errors.append(f"{where}: no 'why'")
            evidence = e.get("evidence", [])
            if not isinstance(evidence, list) or not all(isinstance(i, str) for i in evidence):
                errors.append(f"{where}: 'evidence' must be a list of question ids")
                evidence = []
            status = e.get("status", "proposed")
            if status not in RELATION_STATUSES:
                errors.append(f"{where}: 'status' must be one of {', '.join(RELATION_STATUSES)}")
            known = ("source", "target", "type", "why", "evidence", "status")
            edges.append(
                {
                    "source": ends[0],
                    "target": ends[1],
                    "type": e.get("type"),
                    "why": (e.get("why") or "").strip(),
                    "evidence": evidence,
                    "status": status,
                    "extra": {k: v for k, v in e.items() if k not in known},
                }
            )
        out[side] = edges
    if errors:
        return None, errors
    out["extra"] = {k: v for k, v in data.items() if k not in ("hubs", "objectives")}
    return out, []


def relations_payload(relations):
    """The relations as the push sends them (`KnowledgeRelations`): no extra keys."""
    return {
        side: [{k: v for k, v in e.items() if k != "extra"} for e in relations[side]]
        for side in ("hubs", "objectives")
    }


def write_relations_file(path, relations):
    """Write relations (`load_relations`'s shape) back: the file's extra keys first, each
    edge's extra keys after its own."""
    data = {**relations.get("extra", {})}
    for side in ("hubs", "objectives"):
        data[side] = [
            {**{k: v for k, v in e.items() if k != "extra"}, **e.get("extra", {})} for e in relations[side]
        ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
