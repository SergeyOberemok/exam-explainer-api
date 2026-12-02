# Raw DB export → Obsidian wiki

Pipeline: `init_vault.py` (once) → `export_raw.py` (MongoDB → `raw/*.json`) → `new_from_raw.py` → `build_wiki.py` → Claude's ingest pass (the vault's `CLAUDE.md`)

The vault is the folder named by `VAULT_PATH` (environment variable, else the repository's `.env`; a relative path is taken from the repository folder), else the sibling `../claude-exam-questions`. Its layout and the LLM-wiki workflows (ingest, query, lint) are described in the vault's own `CLAUDE.md`, which comes from `vault_skeleton/CLAUDE.md`.

Every script below takes an optional `[vault]` argument that wins over `VAULT_PATH` (`export_raw.py`: `--out <vault>/raw`). Except for `init_vault.py`, the vault must contain `Questions/`.
They reject unknown flags, so a typo such as `--dryrun` never turns into a real run.

The vault scripts are Python 3 standard library only. Run them with `python -I` (or `uv run python -I`). Only `export_raw.py` needs the app's environment (`uv run`).
Layout comes from `Templates/Question_Template.md` in the vault:
- placeholders such as `{{stem}}`;
- `"{{x}}"`, which renders as a YAML-escaped scalar;
- repeated or optional blocks between `<!-- name -->` and `<!-- /name -->`; an empty list leaves the block out.

The versioned source of the template is `vault_skeleton/Templates/Question_Template.md`. Shared code is in `qlib.py`.

## Create the vault
`python -I scripts/init_vault.py [vault] [--dry-run]` creates `Questions/`, `raw/` and `Wiki/Synthesis/`. It copies the files of `vault_skeleton/` that are missing: the template, `CLAUDE.md` and `Wiki/Questions.base`. It never overwrites, so a changed skeleton file has to be copied by hand.

## Export from MongoDB
```
uv run python scripts/export_raw.py [DATABASE_URL] [--out DIR] [--section T] [--source S] [--include-held] [--limit N] [--clean]
```
Writes one `<question_id>.json` per question into `<vault>/raw/`. Each file holds:
- the question, its key and feedback;
- objectives with misconceptions;
- the story with its beat and win/fail lines;
- `game`, the play-through: briefing, ask, the maps as Mermaid, rule, requirements, and per answer the impact, consequence, beats, finding and next move.

It also writes `raw/_catalog.json` (company, stages, chapters, objectives). `--clean` cannot be combined with a filter.

## New questions
```
python -I scripts/new_from_raw.py --dry-run          # preview
python -I scripts/new_from_raw.py                    # create notes
python -I scripts/new_from_raw.py --title <id>="Better title"
python -I scripts/new_from_raw.py --only <id>
python -I scripts/new_from_raw.py D:\other\vault --dry-run   # another vault
```
- Skips any raw `id` that is already in a note's frontmatter. Never overwrites a file.
- Title = the first clause of the stem (at most ~70 chars). A clash with a note or a wiki page name adds ` (<last 4 of id>)`.
  - These titles are rough. Claude's ingest pass renames them, which is safe: notes are found by `id`.
- Folder = the raw `folder` (created if missing). Default tags: category, scenario key, `domain-N`.
- Invalid records are reported and skipped. The exit code is 1 if there were any.

## Wiki pages
`python -I scripts/build_wiki.py [vault] [--dry-run]` writes:
- `Wiki/Story/<Company>.md`;
- `Wiki/Chapters/*.md`, `Wiki/Objectives/*.md` and `Wiki/Misconceptions.md`;
- `index.md`.

It rewrites only the part between the `generated` markers, so Claude's `## Synthesis` sections and other text are kept. A page is written only when it changes, and a line goes to `log.md` only when something changed.
It refuses to run when a page name equals a question note's name, because Obsidian links by name.

## Rebuild existing notes from raw
`python -I scripts/import_raw.py [vault] [--dry-run] [--force]` re-renders notes that already exist. It keeps their tags, rating, `Roadmap:` link and title (file name).
- All records are matched and validated first. Any problem aborts before a file is written.
- Notes with a `status` other than `new`, or with a `##### Notes` section, are skipped unless you pass `--force`. `--force` then keeps their status and Notes.
- Otherwise it overwrites the note body, so use it after changing the template.

## Backfill properties on hand-written notes
`python -I scripts/backfill_props.py [vault] [--dry-run]` adds `category` (the folder name) and `status` (`reviewed` if rated, else `new`) to notes that lack them. Idempotent.

## Tags
`python -I scripts/normalize_tags.py [vault] [--dry-run]` merges synonym tags using `qlib.MAP`.

Tests: `tests/test_export_raw.py`, `tests/test_vault_scripts.py`.
