---
paths:
  - "src/claude_exam/api/pipeline/entity_catalog.py"
  - "src/claude_exam/api/entity_catalog.py"
  - "src/claude_exam/api/icon_catalog.py"
  - "scripts/link_entities.py"
  - "scripts/seed_entity_catalog.py"
  - "scripts/export_game_icons.py"
  - "tests/test_entity_catalog.py"
  - "tests/test_icons.py"
  - "tests/test_link_entities.py"
  - "tests/test_rag_entities.py"
---

## Entity catalog and icons (`entity_catalog.py`, `icon_catalog.py`)

Identity and icons are curated, not picked per question. The decomposition keeps its question-local entities and events (`e1`, `ev1`: the leak gates, briefing, flows and analogy hang on them); the vault's **entity catalog** says which of them are the same thing across the bank, and compose draws every icon from it. There is no icon step (removed 2026-12-16, the user's choice: a model's per-question pick varied from card to card).

- **Catalog** (`schemas.findings.EntityCatalog`, DB `entity_catalog`, one document `key` "claude"; vault `Wiki/entities.json`): `entities` [`key` (kebab slug, never renamed), `name`, `kind`, `type`, `icons`, `aliases`, `summary`]. `kind` is `claude` (a thing of Claude, its API, SDKs or Claude Code, one icon; the 112 entries of the old `entity_registry.py` seeded it, `scripts/seed_entity_catalog.py`), `scene` (a generic class of the scenarios, a primary icon plus alternates) or `action` (a verb class for events).
- **Links** (`question_findings.entities`; vault `Wiki/entity_links.json` `{questions: {id: [{ref, name, key}]}}`) tie one card's member to a key.
- **Push**: both go with the rest of a vault pass (`push_findings.py`; `VaultIteration.entity_catalog` / `entity_links`, None: the stored ones stay; a links list replaces all stored links). Checked first by `rules.entity_catalog_faults` (unique kebab keys, names, icons in `ICON_KEYS` and listed once, one icon for `claude`, a spelling naming one key per side) and `rules.entity_link_faults` (known questions and keys, a ref linked once, `ev*` refs only to actions, no two `claude` entities linked in one card with the same icon). `PushReport.entity_catalog` / `entity_links_changed`, then `next: POST /examination/compose/backfill`. `reset_db.py` keeps both (`CURATED`). Curated with the `entity-linker` skill.
- **Compose** (`entity_catalog.draw`, pure). The job, the dry run (`preview`), `run_pipeline.py` and `pipeline_report.py` pass the same catalog and links (`Records.entity_catalog` / `entity_links`, `QuestionRecords.load`); a test pins that they give one `key_of`. A member resolves to a catalog entity by its link while it still has the linked `name`, else by its own name (not the model's aliases) against the catalog's spellings (actions apart). Then, per card:
  - cast (`cast_icons`): a `claude` entity its icon; a `scene` class its first icon no other entity of the card holds; an unlinked member its old icon (the stored pick of the removed icon step, `icons.entities`, still read, else `TYPE_FALLBACK`), moved to its type's alternates (`icon_catalog.TYPE_ALTERNATES`) when a catalog entity holds it. `GameCastMember.entity` / `GameAction.entity` carry the key ("" when none).
  - map, answer-step and resolution nodes (`node_icons`) and answer cards (`answer_icons`) take a member's new icon only when they were drawing that member: their icon was its old one, it changed, and no member they name still shows it (`redrawn`). Verb icons and the question node stay. An answer without a stored pick takes the icon of a catalog component only it names. Answers never share an icon when there is a way out.
  - actions: the action class's icon, else the stored pick, else `ACTION_FALLBACK`. The question: the stored pick unless an answer shows it, else a scene member's icon no answer shows.
  - A catalog or link change outdates the game documents (`compose.key_of`): `POST /examination/compose/backfill` (`only_missing`, `source`, `limit`, `include_manual`; decomposed questions) recomposes them without a model call.
- **Icons** (`icon_catalog.py`): `ICONS` is `(key, meaning, lucide, pick)`. The data and the game carry only `key`; `meaning` is what a flow prompt's model reads for the `pick` keys (`PICKABLE`: the flow, answer-step and resolution prompts still pick their nodes' verb icons); `lucide` is used only by `scripts/export_game_icons.py`, which writes `<key>.svg` into the game (`--check`, `--force`). After adding a key: run the export script and `UPDATE_CONTRACT=1 uv run --with pytest pytest tests/test_contract.py` (`tests/contract/icon_catalog.json` is copied to the game). Compose keeps only known keys.
- **Vault side**:
  - `export_raw.py` writes each card's `game.cast` (with the decomposition's description) and `game.actions`, and `raw/_entities.json` / `raw/_entity_links.json`.
  - `build_wiki.py` restores the two vault files from them when missing and writes `Wiki/Entities/<key>.md` (the questions whose card draws the entity; named by key, with the name as an alias).
  - The search index has one `entity` row per cast member and action (from `raw/<id>.json`; `section_kind` `entity` / `action`, left out of searches unless asked for), so `distances --by entity` and `similar` work on them.
  - `scripts/link_entities.py [--write] [--check]` proposes links (an alias match, or the nearest entity by vector) and reports `UNLINKED`, `STALE`, `COLLISION` (a Claude entity and another member sharing an icon in a card: 83 before the catalog, 0 in the first read-only recompose), `CLASH` and `SPLIT`.

Tests: `tests/test_entity_catalog.py`, `tests/test_icons.py`, `tests/test_compose.py`, `tests/test_findings.py`, `tests/test_push_findings.py`, `tests/test_export_raw.py`, `tests/test_vault_scripts.py`, `tests/test_rag_entities.py`, `tests/test_link_entities.py`.
