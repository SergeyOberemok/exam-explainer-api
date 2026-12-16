---
name: entity-linker
description: Use when the game's cards should draw the same thing with the same icon across questions, when the study vault's entity catalog (`Wiki/entities.json` and `Wiki/entity_links.json` in ../claude-exam-questions) has to be created, extended or checked, after new questions were ingested (their casts are matched by name only until linked), or when `link_entities.py` or a recompose diff shows COLLISION, CLASH, SPLIT, STALE or many UNLINKED members. Curates the catalog (Claude entities, scene classes with alternate icons, action classes), links the cards' cast members and actions to it using the search index (`distances --by entity`, `similar`), then pushes, recomposes and exports. Runs after problem-linker and duplicate-patterns. Never edits question notes or the decomposition.
---

# Entity linker

Identity and icons come from a curated catalog, not from a model's pick per question. The decomposition keeps its question-local entities (`e1`, `ev1`...: the leak gates, briefing, flows and analogy hang on those ids); the catalog says which of them are the same thing across the bank, and compose draws every icon from it (`api/entity_catalog.py`).

| What | Where | Who writes it |
| --- | --- | --- |
| Catalog | vault `Wiki/entities.json`: `entities` [`key` (kebab, never changed), `name`, `kind` (`claude`, `scene`, `action`), `type`, `icons` (catalog keys: one for `claude`, primary plus alternates otherwise), `aliases`, `summary`] | Claude (this skill) |
| Links | vault `Wiki/entity_links.json`: `questions` {question id: [{`ref`, `name`, `key`}]} | `link_entities.py --write`, then Claude |
| Pages | vault `Wiki/Entities/<key>.md`, between the generated markers | `build_wiki.py` |
| Stored | DB `entity_catalog` (one document) and `question_findings.entities` | `push_findings.py` |
| Copies in raw | `raw/_entities.json`, `raw/_entity_links.json`, each question's `game.cast` / `game.actions` (never edit) | `export_raw.py` |

How compose uses them, so the decisions below make sense:
- A link counts only while the member still has the `name` it was made for; otherwise compose matches the member's **name** (not its aliases) against the catalog's spellings (name and aliases, actions apart from cast).
- A `claude` entity draws its one icon. A `scene` class draws its first icon no other entity in the card holds, so a root CLAUDE.md (`file`) pushes "Prompt Template Files" to `note`. An unlinked member keeps its old icon, or moves to its type's alternates (`icon_catalog.TYPE_ALTERNATES`) when a catalog entity holds it.
- A map, answer-step or resolution node, and an answer card, take a member's new icon only when they were drawing that member (their icon was its old one). Verb icons stay.

## 1. Read the state

From this repo:

```
uv run python scripts/export_raw.py               # raw/ with each card's cast and actions
uv run --extra rag python -m claude_exam.rag index  # the entity rows
uv run --extra rag python scripts/link_entities.py
```

- `UNLINKED n kind name`: names that recur and match nothing. The top of this list is the next catalog work.
- `PROPOSE`: an alias match, or the nearest catalog entity by vector. Read before writing.
- `STALE`: a link whose member was renamed by a new decomposition. Relink or drop.
- `COLLISION` (must reach 0), `CLASH`, `SPLIT`: what the exported cards draw.

## 2. Extend the catalog

For recurring unlinked names, measure before naming:
- `distances(by="entity")` (MCP, or `uv run --extra rag python -m claude_exam.rag distances --by entity`; `--section-kind action` for events): misfits are members drawn as the wrong entity; placements are where undrawn members would go, with `no_close_group` when nothing fits.
- `groups(level="chunk", section_kind="entity")` clusters the cast across questions: a cluster with no catalog entity is a class to add.
- `similar("<question id>#entity#e3")` shows one member's neighbours.

Rules:
- **claude**: a thing of Claude, its API, SDKs or Claude Code, named as the docs name it. One icon, never shared with another `claude` entity that can share a card (the push refuses two linked in one card with the same icon). Add the docs' other spellings as aliases.
- **scene**: a generic class of the scenarios (report, ticket, template file, customer, CI pipeline). Primary icon plus 1-3 alternates, so it can step aside in a card.
- **action**: a verb class for events (delegate, validate, generate, retry); its aliases are event names as decompositions write them.
- A new icon key the classes need goes into `api/icon_catalog.py` with `pick=False`, then `scripts/export_game_icons.py` and `UPDATE_CONTRACT=1 uv run --with pytest pytest tests/test_contract.py` (CLAUDE.md "Icons").
- Never rename a key: the links and the game's `entity` fields hold it.

## 3. Link

```
uv run --extra rag python scripts/link_entities.py --min-score 0.6 --write
```

Then read `Wiki/entity_links.json`'s new entries for the questions you touched and fix by hand what the vectors got wrong (a coordinator proposed as `subagent`, a SPLIT that is two different things). A member that is just scenery needs no link.

## 4. Check, push, recompose, export

```
python -I scripts/build_wiki.py                       # Wiki/Entities pages
uv run python scripts/push_findings.py --dry-run      # the rules: icons, spellings, refs, shared icons
uv run python scripts/push_findings.py
POST /examination/compose/backfill                    # every card composed again (only_missing)
uv run python scripts/export_raw.py
uv run --extra rag python -m claude_exam.rag index
uv run --extra rag python scripts/link_entities.py --check
```

`--check` must pass (no COLLISION, no STALE). Spot-check one card in `raw/` (`game.cast`, the map in `map_mermaid`) for each entity you changed. A second `link_entities.py --write` and `push_findings.py --dry-run` must change nothing. Log the pass in the vault's `log.md` (the push appends its line) and record decisions you want kept on the vault page `Wiki/Synthesis/Claude entity registry.md` (Open issues).
