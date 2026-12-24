---
name: capability-map
description: >-
  Use when the study vault's capability map (the main diagram, `Wiki/capability_map.json` drawn into `Wiki/Synthesis/Claude capability map.md` in ../claude-exam-questions) has to be updated. Typical triggers: `build_wiki.py` or `push_findings.py` list UNMAPPED hubs or STALE MAP keys, hubs were added, renamed, split or dropped, a domain or capability has to be added, revived or removed, or the user wants the main diagram or the game's `/v2/game/capability-map` brought up to date. The skill places every hub under one capability of one domain, checks the placement with `distances`, rewrites the map page's own prose, then pushes and exports, so the vault, `raw/` and the database hold the same map. Not for grouping questions into hubs (problem-linker) or for near-duplicates (duplicate-patterns): run this one after them.
---

# Capability map

The map is curated, not derived. Claude decides where each hub goes; the scripts draw it, check it and store it.

| What | Where | Who writes it |
| --- | --- | --- |
| Placement | vault `Wiki/capability_map.json`: `updated`, `root`, `domains` [`key`, `title`, `summary`, `capabilities` [`title`, `problems` (hub keys)]], `relations` [`source`, `target`, `label`] | Claude (this skill) |
| Diagrams | vault `Wiki/Synthesis/Claude capability map.md`, between the generated markers | `build_wiki.py` |
| Page prose | the same page: frontmatter `summary`, the blockquote, "Neighbourhoods", "Where the bank is thin", "Open issues" | Claude |
| Stored map | DB `capability_map`, served by `GET /v2/game/capability-map` | `push_findings.py` |
| Copy in raw | vault `raw/_capability_map.json` (never edit) | `export_raw.py` |

Domain order is the list order in the file; the push stores it as `order` 0..n-1. Colours are not part of the map: each hub keeps its crate colour from `problem_colours` (hex from `api/catalogs/palette.py`), so moving a hub changes no colour.

## 1. See what needs placing

From this repo:

```
python -I scripts/build_wiki.py
uv run python scripts/push_findings.py --dry-run
```

- `UNMAPPED <title>`: a hub the map places nowhere. Every one must be placed before the push: the game draws the map from it.
- `STALE MAP`: the stored map names a key the pass no longer pushes.
- An ERROR / abort from `build_wiki.py`: a ref no hub has, or a hub placed twice. A dropped or merged hub has to leave the map.

A renamed hub keeps its key, so the map needs no change for it. Before its first push a new hub can be referred to by title; the push then writes its key back over the title.

## 2. Decide each placement

For every unplaced hub:
1. Read it: its `summary` in `Wiki/problems.json`, and the hub page's Synthesis (or `get_note`). It belongs under the capability that its **correct answers use**, which is not always the domain its scenario mentions.
2. Measure it with `distances(by="domain")` and `distances(by="capability")` (MCP, or `uv run --extra rag python -m claude_exam.rag distances --by domain --section-kind case`, then again with `--section-kind answer`). Its row under `placements` gives the nearest domains.
3. When the result is `no_close_group`, no domain fits. Don't use the nearest wrong one. Look for a domain the map lost first: `git -C ../claude-exam-questions log -p -- Wiki/capability_map.json`, or `git show <rev>:Wiki/capability_map.json`. Revive it with its old key, summary and relations. Only add a new domain when none fits.
4. Choose an existing capability. If none fits, add one: a short title naming the feature, such as "Request IDs, logs and traces". A capability may hold several hubs.

When several hubs are unplaced, or a domain is revived or added, ask the user before editing. Bring the list with suggested homes, and the domain decision as its own question. They may also want the map left for a later iteration: in that case, write the suggestions with their scores under Open issues instead of editing the map.

## 3. Edit `Wiki/capability_map.json`

- **List order is nearness.** Domains form a ring (the last is next to the first), and each domain sits between its most similar neighbours; capabilities and hubs follow the same rule, the ends facing the neighbouring domain. Put a new domain, capability or hub beside its nearest one by `distances` (`case` and `answer` scores averaged; the MCP tool cuts the pair list, so for every pair call `claude_exam.rag.distances.distances` with a large `limit`). Treat differences under about 0.01 as ties. The push stores domain order, so the game's map follows it.
- Edit it with a small script (`json.load`, change, `json.dump(..., ensure_ascii=False, indent=2)` with a trailing newline and LF line endings) or by hand. Keep the existing fields and key order, and set `updated` to today.
- When a domain gains or loses a capability, update its `summary` (one sentence; the game shows it).
- Relations mean "target builds on source". Use domain keys and a short label. The push refuses:
  - a self-loop;
  - a duplicate;
  - both directions between the same two domains.
- The push's rules (`findings/rules.capability_map_faults`) refuse:
  - a domain key that is not a kebab-case slug, or one used twice;
  - a domain title used twice, in any case;
  - a domain without a capability;
  - an empty capability, or a capability title repeated within its domain;
  - a ref no pushed problem has;
  - a problem placed twice.
- Check by script that the placed keys equal the keys in `problems.json`, with no repeats.

## 4. Check the placement

1. Run `distances --by domain` again, with both `case` and `answer`, and read the `misfits`:
   - Margins under about 0.03 are noise.
   - For a larger margin, read the hub before moving it: centroids of small domains (one to three hubs) are rough, and a hub whose decisive fact belongs to its domain stays where it is.
   - Move a hub only when the reading agrees with the measurement, as on 2026-12-14, when "A capability offered as the wrong kind of primitive" moved from Tool use to MCP.
2. Run `python -I scripts/build_wiki.py` until it shows no ERROR, STALE or UNMAPPED. It redraws the page.

## 5. Rewrite the page's own prose

Edit `Wiki/Synthesis/Claude capability map.md` outside the generated markers, keeping its line endings:
- The frontmatter `summary` and the blockquote: the domain and hub counts. Change `updated` too.
- **Neighbourhoods**: the ring of domains with each link's score, and the closest hub pairs across domains (read the hubs first). Refresh it when the order or the hubs change. These links are similarity, never `relations`.
- **Open issues**:
  - what this iteration changed (domains revived or added, new capabilities, moves);
  - hubs between two domains, each with its scores and why it was kept or moved;
  - thin domains;
  - remove any "unplaced hubs" list once it is placed.
- **Where the bank is thin**: touch it only when the user asks for a docs comparison.

Then:
- append `## [YYYY-MM-DD] lint | capability map` to the vault `log.md`: what was placed, revived or moved;
- run `python -I scripts/build_wiki.py`, which lists the page in `index.md`;
- run `uv run --extra rag python -m claude_exam.rag index`.

## 6. Push, export, prove the sync

From this repo:

```
uv run python scripts/push_findings.py --dry-run   # expect: capability map changed (or added); questions/problems as you left them
uv run python scripts/push_findings.py
uv run python scripts/export_raw.py                 # rewrites raw/_capability_map.json
uv run python scripts/push_findings.py --dry-run   # must say: capability map unchanged
python -I scripts/build_wiki.py                     # must say: changed=0
```

If the first dry run also shows problem or question changes, they come from an earlier pass that was not pushed. Push them together only if that pass is finished; otherwise ask the user.

If the API is running, check the game's view:

```
curl -s "http://127.0.0.1:8000/v2/game/capability-map?assessment_type=any"
```

Expect every domain to come back, and the problems under its capabilities to add up to the number of hubs. `question_count` counts only served questions, so it is lower than the vault's count.

## What not to do

- Don't edit `raw/_capability_map.json`, the diagrams between the generated markers, or question notes.
- Don't place a hub in two capabilities. Pick one, and name the other domain under Open issues.
- Don't push a map that still has UNMAPPED hubs unless the user deferred them.
- Never put a hub's summary, synthesis or question ids in the map: the game serves it before play. Only the hubs' `see` pages reach the game, as `principles`, and that was the user's decision.
