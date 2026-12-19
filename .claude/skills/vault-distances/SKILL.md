---
name: vault-distances
description: >-
  Use when the user asks how near or far apart the study vault's groupings are (../claude-exam-questions): problem hubs, capability-map domains or capabilities, question categories (folders), main objectives or chapters; which questions sit in the wrong hub, which hubs overlap or could merge, where an ungrouped question or an unmapped hub belongs, or whether a domain is missing from the capability map. Runs the `distances` read of the claude-exam-vault MCP server (or `rag distances`), reads the suggestions against the notes, and reports or applies them through the owning workflow. Measures only; moves go through problems.json (problem-linker rules), domain placement through the capability map's iteration. Not for clustering new groups (use problem-linker) or near-duplicate questions and recurring beliefs (use duplicate-patterns).
---

# Vault distances

The vault already groups its questions several ways. `distances` says how well each grouping
holds together and where it leaks, from the stored vectors only (no Ollama, no model call). Every
number is a suggestion: read the notes before acting on one.

## 1. Run it

MCP tool (claude-exam-vault, read-only; after the tool is added to a running session, `/mcp`
reconnect picks it up):

```
distances(by="problem", section_kind="case", limit=30)
```

CLI, same read, also when the MCP server is not connected:

```
uv run --extra rag python -m claude_exam.rag distances --by problem --section-kind case [--group "<title>"] [--nearest 3] [--limit 30] [--json] [--no-sync]
```

| Parameter | Values | Use |
| --- | --- | --- |
| `by` | `problem` (hubs of `Wiki/problems.json` over their questions), `capability` / `domain` (`Wiki/capability_map.json` over its hubs), `category` (question folder), `objective` (main), `chapter` | which grouping to measure |
| `section_kind` | `case`, `answer` (the problem posed); `option`, `misconception` (shared distractors) | which chunks make each note's vector; run `case` and `answer` for hubs, read both |
| `wrong_only` | true | only wrong options / misconceptions |
| `group` | a group's title | only what concerns that group |
| `nearest` | 1-10 (3) | nearest groups listed per group |
| `limit` | 1-200 (30) | most misfits and pairs returned |

The CLI updates the index first unless `--no-sync` (the vault's own server does that too; other
servers read the index as it is and warn when it is behind; run `rag index` then).

## 2. Read the result

- `groups`: each group's `size`, `cohesion` (mean pairwise similarity, tightest first) and the
  groups nearest its centroid.
- `misfits`: items nearer another group's centroid than their own **with themselves left out of
  their own** (else every member looks at home): `own`, `best` (group, score), `margin`.
- `pairs`: closest group pairs by centroid, with `shared` members: merge or contrast candidates.
- `placements`: ungrouped items (for `domain` / `capability`: hubs the map does not place) with
  their nearest groups; `no_close_group` when even the best is below `own_p10`.
- `stats`: `own_p10` / `own_median` (members against their own group), `pair_mean` / `pair_p95`
  (between centroids). Compare every score with these, never with a fixed number.

Reference on 990 questions (2026-12-14), case chunks by problem: members score a median 0.79
against their own hub (`own_p10` 0.70), hub centroids a mean 0.72 against each other (p95 0.83);
308 of 980 were nominal misfits, nearly all by a margin under 0.05. By domain, a placed hub scores
0.85-0.94 against its own domain; unmapped hubs 0.74-0.94, four with `no_close_group`.

Judge before acting:
- **Margins.** Start from the largest (about 0.08 and up). A small margin means neighbouring hubs,
  not a misplaced question. Read it with `get_note(ref, sections=["Question","Answer"])` against
  both hubs' summaries; move it only when the other hub's problem is the one its answer solves.
- **Both views.** A misfit on `case` but not on `answer` shares a setting, not a problem; keep it.
- **Size bias.** A big group's centroid is smooth and pulls everything; a small group's left-out
  centroid is noisy (a two-member hub's misfit is often just its other member being different).
- **`no_close_group`.** The right group may not exist: a domain the map lacks, a hub not written
  yet. Never place it in the nearest wrong one; propose a new group or leave it to the user.
  Removed domains can be recovered from the vault's git history (`git log -- Wiki/capability_map.json`).
- **Close pairs.** Two hubs above `pair_p95` with the same fix are merge candidates; with
  different fixes they are contrast material (a sentence in each hub's synthesis), not a merge.

## 3. Act (only what reading confirmed)

- **Hubs** (`by="problem"`): move, merge or split in `Wiki/problems.json` under problem-linker's
  rules (keys kept; a renamed hub keeps its key; a moved question leaves its old hub's contrast
  bullet and synthesis line), then `python -I scripts/build_wiki.py` (errors=0), then fix the
  "What sets each one apart" blocks of both hubs (duplicate-patterns step 3).
- **Domains and capabilities**: do not edit `Wiki/capability_map.json` unless the user asked for
  the map iteration, which the `capability-map` skill runs (placement, page prose, push and
  export). Otherwise record suggestions (nearest and runner-up with scores, the flags) under
  `## Open issues` of `Wiki/Synthesis/Claude capability map.md`, outside the generated markers.
- **Category, objective, chapter**: these come from the database (folders, tagging, story); report
  only, with the questions that look mistagged, under the relevant page's Open issues.
- **Ungrouped questions**: place one in a hub only when its nearest hub's problem is truly its
  own; otherwise leave it under *Not grouped*.
- Log what changed in the vault's `log.md`. A changed hub reaches the database through the push
  (`uv run python scripts/push_findings.py --dry-run`, then without, then `export_raw.py`); push
  only when the user's pass includes it.

## Report

Give the user: the grouping and section kind measured, the stats line, the misfits and pairs you
read and what you did with each (moved, kept and why), placements with scores and flags, and
anything left for them to decide (a missing domain, a merge).
