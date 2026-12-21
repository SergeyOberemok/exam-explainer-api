---
name: relation-linker
description: >-
  Use when the study vault's curated relations between problem hubs and between learning objectives (`Wiki/relations.json` in ../claude-exam-questions) have to be proposed, reviewed, extended or checked: the knowledge graph's typed edges (REQUIRES, CONTRASTS_WITH, SAME_PRINCIPLE, LEADS_TO, ADVANCED_OF between hubs; REQUIRES between objectives, which gives the learning tiers). Typical triggers: the user wants hubs linked to their neighbours, a learning order of the objectives, the relations reviewed or pushed, new hubs were added or merged (their relations are missing or STALE RELATIONS), or `graph_report.py` / `build_wiki.py` report a cycle or an unknown key. ICA proposes (scripts/propose_relations.py, scripts/propose_prerequisites.py); Claude audits against the notes; the user marks what is `reviewed`; then build, push and export. Claude never writes an edge itself. Runs after problem-linker, duplicate-patterns and capability-map.
---

# Relation linker

The relations are curated, not derived: ICA proposes them, Claude audits them, the user decides. Only `reviewed` edges reach the game; the `why` texts name fixes, so like the hubs' synthesis they are shown outside play or after answering only (the user's decision, 2026-12-20).

| What | Where | Who writes it |
| --- | --- | --- |
| Relations | vault `Wiki/relations.json`: `updated`, `unrelated` (hub pairs ICA judged unrelated: `key|key`), `hubs` and `objectives` [`source`, `target`, `type`, `why`, `evidence`, `status`] | the propose scripts (as `proposed`); the user (or Claude on the user's word) sets `reviewed` or deletes |
| Hub and objective pages | "Related problems" on each hub page, "Learning order" on each objective page, between the generated markers (other hubs named, not linked, so the graph view still clusters by hub) | `build_wiki.py` |
| Stored relations | DB `knowledge_relations` (one document) | `push_findings.py` |
| Copy in raw | vault `raw/_relations.json` (never edit) | `export_raw.py` |

Types (hub → hub): `REQUIRES` (the source needs the target understood first), `CONTRASTS_WITH` (same symptom, different fix; symmetric), `SAME_PRINCIPLE` (one rule fixes both; symmetric), `LEADS_TO` (the source's fix opens the target's problem), `ADVANCED_OF` (the source is a harder case of the target). Objective → objective: `REQUIRES` only, no evidence. `REQUIRES` and `ADVANCED_OF` may form no cycle. Keys only (hubs get theirs at their first push: propose after it). The push checks every rule (`findings.rules.relation_faults`).

## 1. See where things stand

```
uv run python scripts/graph_report.py [--reviewed]  # "curated relations": counts, objective tiers, then the consistency findings
```

The consistency findings (`knowledge/checks.py`) are faults, which must be fixed before a push (`UNKNOWN_KEY`, `CYCLE`, `EVIDENCE_OUTSIDE`, `TIERS_DISAGREE`), and warnings, which go to the review: `MULTI_TYPE_PAIR` (keep one type per pair unless both truly hold), `TIER_INVERTED` (a hub REQUIRES whose prerequisite is learned later: check the direction), `ADVANCED_REQUIRES_CLASH`, `NO_SIGNAL`, `REDUNDANT_REQUIRES`, `HUB_WITHOUT_RELATION`, `PROPOSED_LEFT`.

Or the MCP server's `graph` tool: no ref for the summary (with the same `findings`), a hub or objective (key or title) for its relations, its nearest hubs by the bank's own signals and whether a relation joins them, its chapters, tier and place on each chapter route. The `route` tool walks a chapter's hubs in the order the game serves them; with `reviewed_only: false` it previews the order the proposals would give, so you can see what reviewing an ordering edge (`REQUIRES`, `ADVANCED_OF`, `LEADS_TO`) changes before the user marks it.

## 2. Propose (ICA)

Check `GET /ica/health` first. Every script writes only with `--write`; run `--dry-run` to see the pairs and the prompt.

```
uv run python scripts/propose_relations.py --dry-run
uv run python scripts/propose_relations.py --write [--hub KEY] [--per-hub 4] [--limit N]
uv run python scripts/propose_prerequisites.py --write [--only KEY,KEY]
```

- `propose_relations.py` asks, for each hub, about its nearest hubs (confusions between their wrong answers, shared main objectives, same domain); pairs already related or recorded `unrelated` are skipped (`--recheck` asks the unrelated ones again). Each reply passes a gate: a known type, a direction for a one-way type, a why of 6-45 words that never calls a hub "A" or "B", and evidence from both hubs.
- `propose_prerequisites.py` asks each objective which objectives of its own exam (architect or developer) it needs first, at most three. A pair each names as the other's prerequisite is CONTESTED and left out (decide it by hand: add one direction or neither).
- Both merge without touching existing edges, and drop a proposal that is already listed or would close a cycle (DROPPED). REDUNDANT lists a proposed REQUIRES that a longer path implies: delete it.

## 3. Audit (Claude) and review (the user)

For each proposed edge, read the two hubs (`get_note` on the hub pages, their Synthesis and "What sets each one apart") and the evidence questions (`get_raw`):
- **Type.** CONTRASTS_WITH needs a shared symptom or setting and a different fix; if one rule fixes both it is SAME_PRINCIPLE. LEADS_TO needs the source's *fix* to open the target's problem, not just a later topic. REQUIRES needs the target to be truly needed first; sharing a topic is not enough. ADVANCED_OF needs the source to be the same problem made harder.
- **Direction** of a one-way type.
- **Why**: concrete, names what tells the two apart or links them, reads on both hub pages (no "A"/"B", no "the first hub").
- **Evidence**: the questions show it.
- **Duplicates in meaning**: two types on one pair only when both hold.

Report to the user per hub or per type: the edges you would keep, fix or delete, with a line of reason each. The user decides; on their word set `"status": "reviewed"`, delete an edge, or rerun a pair (`--hub KEY --recheck`, after deleting its edges). Never invent a `why` or an edge by hand: a missing relation is proposed again by the script.

### Audit the stored edges again (ICA, writes nothing)

After a review, or when the hubs or their questions changed, measure how well the edges hold up:

```
uv run python scripts/audit_relations.py --dry-run --limit 3
uv run python scripts/audit_relations.py [--side hubs|objectives] [--only KEY] [--model M] --json <scratch>/audit.json
```

`rejudge` asks a hub pair again without the stored edge (AGREE / TYPE_DIFFERS / DIRECTION_FLIPPED / MODEL_SAYS_NONE); `grounding` asks whether the evidence shows the claim (yes / partly / no); `direction` asks an objective REQUIRES both ways (AGREE / BOTH / REVERSED / NOT_NEEDED). It prints the share of edges every probe backs and the doubts. Treat each doubt like a proposal: read the notes as in step 3 and report keep / fix / delete with a reason; the user decides. A doubt is not a verdict: one model's second opinion.

## 4. Build, push, export

```
python -I scripts/build_wiki.py                 # hub and objective pages; aborts on an unknown key
uv run python scripts/push_findings.py --dry-run
uv run python scripts/push_findings.py          # "ADDED/CHANGED relations"; refused whole on a broken rule
uv run python scripts/export_raw.py             # raw/_relations.json
uv run python scripts/graph_report.py --check   # exits 1 on a consistency fault (cycle, unknown key, stray evidence, tiers)
```

A pass without `Wiki/relations.json` leaves the stored relations; `STALE RELATIONS <key>` then names a hub they still use that the pass no longer pushes (a merged or dropped hub): fix its edges in the file and push again.
