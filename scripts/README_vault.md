# Raw DB export → Obsidian notes

Pipeline: `export_raw.py` (MongoDB → `raw/*.json`) → `new_from_raw.py` → edit tags/links by hand → `normalize_tags.py`

The vault is the sibling folder `../claude-exam-questions` (`Questions/`, `Templates/`, `raw/`).
Every script below takes an optional `[vault]` argument to use another folder; it must contain `Questions/`.

The vault scripts are Python 3 standard library only, run with `python -I` (or `uv run python -I`).
Layout comes from `Templates/Question_Template.md` in the vault (placeholders such as `{{stem}}`,
repeated blocks between `<!-- options -->` and `<!-- /options -->`). Shared code is in `qlib.py`.

## Export from MongoDB
```
uv run python scripts/export_raw.py [DATABASE_URL] [--out DIR] [--section T] [--source S] [--limit N] [--clean]
```
Writes one `<question_id>.json` per question into `../claude-exam-questions/raw/` (see `CLAUDE.md`).

## New questions
```
python -I scripts/new_from_raw.py --dry-run          # preview
python -I scripts/new_from_raw.py                    # create notes
python -I scripts/new_from_raw.py --title <id>="Better title"
python -I scripts/new_from_raw.py --only <id>
python -I scripts/new_from_raw.py D:\other\vault --dry-run   # another vault
```
- Skips any raw `id` that is already in a note's frontmatter; never overwrites a file.
- Title = first clause of the stem (max ~70 chars). A clash adds ` (<last 4 of id>)`.
- Folder = raw `folder` (created if missing). Default tags: category, scenario key, `domain-N`.
- No rating or roadmap links yet: add them by hand, and set `status` when reviewed.
- Invalid records are reported and skipped; exit code 1 if any.

## Rebuild existing notes from raw
`python -I scripts/import_raw.py [vault] [--dry-run] [--force]` re-renders notes that already exist
(keeps tags, rating, roadmap links, title). All records are matched and validated first; any
problem aborts before a file is written. Notes with `status` other than `new`, or with a
`##### Notes` section, are skipped unless `--force` (which then keeps status and Notes).
Otherwise it overwrites the note body, so use it after changing the template.

## Backfill properties on hand-written notes
`python -I scripts/backfill_props.py [vault] [--dry-run]` adds `category` (folder name) and `status`
(`reviewed` if rated, else `new`) to notes without them. Idempotent.

## Tags
`python -I scripts/normalize_tags.py [vault] [--dry-run]` merges synonym tags using `qlib.MAP`.
