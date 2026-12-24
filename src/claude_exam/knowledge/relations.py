"""Proposing curated relations (pure): which pairs to ask about, the gate a model's reply
must pass, and how accepted proposals join `Wiki/relations.json` without breaking its
rules (`findings.rules.relation_faults`). The I/O and the model calls are in
`scripts/propose_relations.py` and `scripts/propose_prerequisites.py`.

Proposals are `status: "proposed"`; the user reviews them (the relation-linker skill),
and only `reviewed` edges reach the game.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import networkx as nx

from claude_exam.api.schemas.findings import ORDERED_RELATIONS, SYMMETRIC_RELATIONS
from claude_exam.knowledge import graph as kg

HUB_TYPES = ("REQUIRES", "CONTRASTS_WITH", "SAME_PRINCIPLE", "LEADS_TO", "ADVANCED_OF")
# What each hub type means, as the model reads it (A and B are the two hubs of a pair).
HUB_TYPE_MEANINGS = {
    "REQUIRES": "understanding A's fix needs B's understood first (B is a building block of A)",
    "CONTRASTS_WITH": "A and B look alike (the same symptom or setting) but need different fixes",
    "SAME_PRINCIPLE": "one general rule fixes both A and B, though they look different",
    "LEADS_TO": "applying A's fix commonly opens B's problem next",
    "ADVANCED_OF": "A is a harder, more specific case of B",
}
WHY_WORDS = (6, 45)
MAX_EVIDENCE = 4
# "A" and "B" are the prompt's names for the hubs; the why is read on a hub page, where
# they mean nothing. "A" alone is also an article, so only its unambiguous uses count.
_LETTER_NAMES = re.compile(
    r"\bB\b|\bA['’]s\b|\b(?:in|for|of|to|than|from|and|with|like) A\b|\bA (?:and|or|vs\.?|versus) B\b"
)
# The key of an "unrelated" pair recorded in Wiki/relations.json (`unrelated`), so a
# rerun does not ask again.
PAIR_SEP = "|"


def pair_key(a: str, b: str) -> str:
    return PAIR_SEP.join(sorted((a, b)))


# ---------- candidates ----------


@dataclass
class Candidate:
    a: str  # hub key
    b: str
    score: float
    confusions: int = 0
    shared_objectives: list[str] = field(default_factory=list)
    same_domain: bool = False


def _main_objectives(g: nx.MultiDiGraph, hub: str) -> Counter:
    out: Counter = Counter()
    for q, _, d in g.in_edges(hub, data=True):
        if d.get("type") == "POSES":
            out.update(kg.targets(g, q, "TEACHES", main=True))
    return out


def _domain(g: nx.MultiDiGraph, hub: str) -> str | None:
    for cap in kg.targets(g, hub, "PART_OF"):
        for dom in kg.targets(g, cap, "PART_OF"):
            return dom
    return None


def hub_candidates(g: nx.MultiDiGraph, per_hub: int = 4) -> list[Candidate]:
    """The hub pairs worth asking about: for each hub its `per_hub` nearest others by
    the confusions between them (`kg.hub_confusions`), the overlap of their questions'
    main objectives and a shared capability-map domain. A pair with neither a confusion
    nor a shared objective is never a candidate. Highest score first."""
    hubs = kg.nodes_of(g, "hub")
    confusions = kg.hub_confusions(g)
    objs = {h: _main_objectives(g, h) for h in hubs}
    domains = {h: _domain(g, h) for h in hubs}
    scored: dict[tuple[str, str], Candidate] = {}
    for i, a in enumerate(hubs):
        for b in hubs[i + 1 :]:
            pair = tuple(sorted((a, b)))
            conf = confusions.get(pair, 0)
            ta, tb = sum(objs[a].values()) or 1, sum(objs[b].values()) or 1
            shared = [o for o in objs[a] if o in objs[b]]
            overlap = sum(min(objs[a][o] / ta, objs[b][o] / tb) for o in shared)
            if not conf and not shared:
                continue
            same = domains[a] is not None and domains[a] == domains[b]
            score = conf + 4 * overlap + (0.5 if same else 0)
            scored[pair] = Candidate(
                g.nodes[pair[0]]["key"],
                g.nodes[pair[1]]["key"],
                round(score, 3),
                conf,
                sorted(g.nodes[o]["key"] for o in shared),
                same,
            )
    by_hub: dict[str, list[Candidate]] = defaultdict(list)
    for c in scored.values():
        by_hub[c.a].append(c)
        by_hub[c.b].append(c)
    chosen: dict[str, Candidate] = {}
    for items in by_hub.values():
        for c in sorted(items, key=lambda c: -c.score)[:per_hub]:
            chosen[pair_key(c.a, c.b)] = c
    return sorted(chosen.values(), key=lambda c: (-c.score, c.a, c.b))


# ---------- the gate ----------


def _words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def hub_reply_errors(parsed: dict, a_ids: set[str], b_ids: set[str]) -> list[str]:
    """What makes a reply about hubs A and B unusable (empty when it passes). The reply is
    {"relations": [{"type", "direction", "why", "evidence"}]}: one item `NONE`, or one or
    two typed relations, each with a direction for a one-way type, a why of a few words
    and evidence ids from both hubs (only the questions shown)."""
    items = parsed.get("relations")
    if not isinstance(items, list) or not items:
        return ['"relations" must be a non-empty list (use one item of type "NONE" for no relation)']
    errors: list[str] = []
    types = [i.get("type") if isinstance(i, dict) else None for i in items]
    if "NONE" in types:
        return [] if len(items) == 1 else ['"NONE" must be the only item']
    if len(items) > 2:
        errors.append("give at most two relations")
    if len(set(types)) != len(types):
        errors.append("a type is given twice")
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            errors.append(f"relation {n} is not an object")
            continue
        t = item.get("type")
        if t not in HUB_TYPES:
            errors.append(f"relation {n}: type must be one of {', '.join(HUB_TYPES)} or NONE, got {t!r}")
        if t not in SYMMETRIC_RELATIONS and item.get("direction") not in ("A->B", "B->A"):
            errors.append(f'relation {n}: "direction" must be "A->B" or "B->A" for {t}')
        lo, hi = WHY_WORDS
        if not lo <= _words(item.get("why", "")) <= hi:
            errors.append(f'relation {n}: "why" must be {lo}-{hi} words')
        if _LETTER_NAMES.search(item.get("why") or ""):
            errors.append(
                f'relation {n}: "why" calls a hub "A" or "B"; name each by a short phrase of '
                "its problem instead (it is read on the hub pages, where A and B mean nothing)"
            )
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence or len(evidence) > MAX_EVIDENCE:
            errors.append(f'relation {n}: "evidence" must list 1-{MAX_EVIDENCE} question ids shown')
            continue
        stray = [i for i in evidence if i not in a_ids | b_ids]
        if stray:
            errors.append(f"relation {n}: evidence {', '.join(map(str, stray))} is not a question shown")
        elif not (set(evidence) & a_ids and set(evidence) & b_ids):
            errors.append(f"relation {n}: evidence must include a question of each hub")
    return errors


def edges_of_reply(parsed: dict, a: str, b: str) -> list[dict]:
    """The proposed edges of a reply that passed `hub_reply_errors` (none for NONE)."""
    out = []
    for item in parsed.get("relations") or []:
        if item.get("type") == "NONE":
            continue
        source, target = (b, a) if item.get("direction") == "B->A" else (a, b)
        if item["type"] in SYMMETRIC_RELATIONS:
            source, target = sorted((a, b))
        out.append(
            {
                "source": source,
                "target": target,
                "type": item["type"],
                "why": re.sub(r"\s+", " ", item["why"]).strip(),
                "evidence": list(dict.fromkeys(item["evidence"])),
                "status": "proposed",
            }
        )
    return out


def objective_reply_errors(parsed: dict, allowed: set[str], max_items: int = 3) -> list[str]:
    """What makes a reply about one objective's prerequisites unusable: {"requires":
    [{"key", "why"}]}, at most `max_items`, keys from `allowed`, once each."""
    items = parsed.get("requires")
    if not isinstance(items, list):
        return ['"requires" must be a list (empty when it needs none of them)']
    errors: list[str] = []
    if len(items) > max_items:
        errors.append(f"give at most {max_items}")
    keys = [i.get("key") if isinstance(i, dict) else None for i in items]
    if len(set(keys)) != len(keys):
        errors.append("a key is given twice")
    lo, hi = WHY_WORDS
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict) or item.get("key") not in allowed:
            errors.append(f"item {n}: key must be one of the objectives listed, got {item!r}"[:200])
            continue
        if not lo <= _words(item.get("why", "")) <= hi:
            errors.append(f'item {n}: "why" must be {lo}-{hi} words')
    return errors


# ---------- joining the file ----------


def _same(e: dict, f: dict) -> bool:
    if e["type"] != f["type"]:
        return False
    if (e["source"], e["target"]) == (f["source"], f["target"]):
        return True
    return e["type"] in SYMMETRIC_RELATIONS and (e["source"], e["target"]) == (f["target"], f["source"])


def merge(existing: list[dict], proposed: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """`existing` plus the `proposed` edges that keep the rules: not already there (a
    symmetric type either way), and no cycle of an ordered type (`ORDERED_RELATIONS`),
    taken in the order given. Existing edges are never changed. Returns (the merged
    list, the proposals left out with why)."""
    out = list(existing)
    dropped: list[tuple[dict, str]] = []
    for e in proposed:
        if any(_same(e, f) for f in out):
            dropped.append((e, "already listed"))
            continue
        if e["type"] in ORDERED_RELATIONS:
            dag = nx.DiGraph((f["source"], f["target"]) for f in out if f["type"] == e["type"])
            if e["target"] in dag and e["source"] in dag and nx.has_path(dag, e["target"], e["source"]):
                dropped.append((e, f"would close a {e['type']} cycle"))
                continue
        out.append(e)
    return out, dropped


def redundant_requires(edges: list[dict]) -> list[dict]:
    """The proposed `REQUIRES` edges a longer path of other edges already implies (a
    transitive reduction would drop them). Reviewed edges are never listed."""
    dag = nx.DiGraph((e["source"], e["target"]) for e in edges if e["type"] == "REQUIRES")
    if not nx.is_directed_acyclic_graph(dag):
        return []
    kept = set(nx.transitive_reduction(dag).edges)
    return [
        e
        for e in edges
        if e["type"] == "REQUIRES"
        and e.get("status") != "reviewed"
        and (e["source"], e["target"]) not in kept
    ]


# ---------- auditing the curated edges (scripts/audit_relations.py) ----------

SUPPORT = ("yes", "partly", "no")
AUDIT_REASON_WORDS = (4, 60)


def rejudge_verdict(stored: dict, found: list[dict]) -> str:
    """How a blind re-ask of a pair (`edges_of_reply` of a reply that never saw the stored
    edge) compares with the stored edge: `AGREE` (the same type and, for a one-way type,
    direction), `DIRECTION_FLIPPED` (the same one-way type the other way round),
    `MODEL_SAYS_NONE`, or `TYPE_DIFFERS`."""
    if not found:
        return "MODEL_SAYS_NONE"
    if any(_same(stored, f) for f in found):
        return "AGREE"
    if any(f["type"] == stored["type"] for f in found):
        return "DIRECTION_FLIPPED"
    return "TYPE_DIFFERS"


def grounding_errors(parsed: dict) -> list[str]:
    """{"supported": "yes" | "partly" | "no", "reason": a few words}."""
    errors = []
    if parsed.get("supported") not in SUPPORT:
        errors.append(f'"supported" must be one of {", ".join(SUPPORT)}')
    lo, hi = AUDIT_REASON_WORDS
    if not lo <= _words(parsed.get("reason", "")) <= hi:
        errors.append(f'"reason" must be {lo}-{hi} words')
    return errors


def needed_errors(parsed: dict) -> list[str]:
    """{"needed": true | false, "reason": a few words}."""
    errors = []
    if not isinstance(parsed.get("needed"), bool):
        errors.append('"needed" must be true or false')
    lo, hi = AUDIT_REASON_WORDS
    if not lo <= _words(parsed.get("reason", "")) <= hi:
        errors.append(f'"reason" must be {lo}-{hi} words')
    return errors


def direction_verdict(forward: bool, backward: bool) -> str:
    """A stored `X REQUIRES Y` asked both ways: does X need Y first (`forward`), does Y
    need X first (`backward`)? `AGREE`, `BOTH` (no clear order), `REVERSED`, or
    `NOT_NEEDED`."""
    if forward and not backward:
        return "AGREE"
    if forward and backward:
        return "BOTH"
    return "REVERSED" if backward else "NOT_NEEDED"
