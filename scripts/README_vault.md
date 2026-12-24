# Raw DB export → Obsidian wiki

Pipeline: `init_vault.py` (once) → `export_raw.py` (MongoDB → `raw/*.json`) → `new_from_raw.py` → `build_wiki.py` → Claude's ingest pass (the vault's `CLAUDE.md`, including the `problem-linker` skill for the problem hubs) → `push_findings.py` (the pass → MongoDB) → `export_raw.py` again

The vault is the folder named by `VAULT_PATH` (environment variable, else the repository's `.env`; a relative path is taken from the repository folder), else the sibling `../claude-exam-questions`. Its layout and the LLM-wiki workflows (ingest, query, lint) are described in the vault's own `CLAUDE.md`, which comes from `vault_skeleton/CLAUDE.md`.

Every script below takes an optional `[vault]` argument that wins over `VAULT_PATH` (`export_raw.py`: `--out <vault>/raw`). Except for `init_vault.py`, the vault must contain `Questions/`.
They reject unknown flags, so a typo such as `--dryrun` never turns into a real run.

The vault scripts are Python 3 standard library only. Run them with `python -I` (or `uv run python -I`). Only `export_raw.py` and `push_findings.py` need the app's environment (`uv run`).
Layout comes from `Templates/Question_Template.md` in the vault:
- placeholders such as `{{stem}}`;
- `"{{x}}"`, which renders as a YAML-escaped scalar;
- repeated or optional blocks between `<!-- name -->` and `<!-- /name -->`; an empty list leaves the block out.

The versioned source of the template is `vault_skeleton/Templates/Question_Template.md`. Shared code is in the `qlib` package, by topic.

## Create the vault
`python -I scripts/init_vault.py [vault] [--dry-run]` creates `Questions/`, `raw/` and `Wiki/Synthesis/`. It copies the files of `vault_skeleton/` that are missing: the template, `CLAUDE.md`, `Wiki/Questions.base` and `.obsidian/graph.json` (the graph view: colour groups for problem hubs, objectives, chapters, synthesis and each question category; `index`, `log`, `Misconceptions` and `Problems across questions` filtered out, since they link to everything). It never overwrites, so a changed skeleton file has to be copied by hand.

## Export from MongoDB
```
uv run python scripts/export_raw.py [DATABASE_URL] [--out DIR] [--section T] [--source S] [--include-held] [--limit N] [--clean]
```
Writes one `<question_id>.json` per question into `<vault>/raw/`. Each file holds:
- the question, its key and feedback;
- objectives with misconceptions;
- the story with its beat and win/fail lines;
- `game`, the play-through: briefing, ask, the maps as Mermaid, rule, requirements, and per answer the impact, consequence, beats, finding and next move.

Each file also carries what the last pushed improvement pass found: `title` (null before the first push), `tags` and `problems` (`[{key, title}]`).

It also writes `raw/_catalog.json` (company, stages, chapters, objectives) and `raw/_problems.json` (the pushed problems, in `Wiki/problems.json`'s shape with `key`, each hub's `synthesis` and its crate colour in the game: `colour`, the slot in `problem_colours`, -1 without one, and `hex`, from `src/claude_exam/api/problem_palette.py`), and `raw/_capability_map.json` once a capability map was pushed (in `Wiki/capability_map.json`'s shape). `--clean` keeps the `_*.json` files and cannot be combined with a filter.

## New questions
```
python -I scripts/new_from_raw.py --dry-run          # preview
python -I scripts/new_from_raw.py                    # create notes
python -I scripts/new_from_raw.py --title <id>="Better title"
python -I scripts/new_from_raw.py --only <id>
python -I scripts/new_from_raw.py D:\other\vault --dry-run   # another vault
```
- Skips any raw `id` that is already in a note's frontmatter. Never overwrites a file.
- Title = `--title`, else the pushed `title` from raw, else the first clause of the stem (at most ~70 chars). Tags = the pushed `tags`, else the defaults below. A clash with a note or a wiki page name adds ` (<last 4 of id>)`.
  - These titles are rough. Claude's ingest pass renames them, which is safe: notes are found by `id`.
- Folder = the raw `folder` (created if missing). Default tags: category, scenario key, `domain-N`.
- Invalid records are reported and skipped. The exit code is 1 if there were any.

## Wiki pages
`python -I scripts/build_wiki.py [vault] [--dry-run]` writes:
- `Wiki/Story/<Company>.md`;
- `Wiki/Chapters/*.md`, `Wiki/Objectives/*.md` and `Wiki/Misconceptions.md`;
- `Wiki/Problems/<Title>.md`, one hub per problem in `Wiki/problems.json`: it links only its questions, and names the objectives and chapters they come from and the `see` pages in plain text, so the questions cluster around their hub in the graph;
- `index.md`, with a `## Problems` section when there are any.

It rewrites only the part between the `generated` markers, so Claude's `## Synthesis` sections and other text are kept. A page is written only when it changes, and a line goes to `log.md` only when something changed.
It refuses to run when a page name equals a question note's name or a synthesis page's name, because Obsidian links by name.

`Wiki/problems.json` is curated by Claude with the `problem-linker` skill (clustering through the `claude-exam-vault` MCP server):
```json
{"method": "...", "updated": "YYYY-MM-DD",
 "problems": [{"title": "A subagent knows only what it is given", "summary": "one line",
               "questions": ["<raw id>", "..."], "see": ["Subagents start with nothing"]}]}
```
- Questions are listed by raw `id`, so renaming a note keeps it in its problem.
- Without the file there are no hubs. A malformed file or an id `raw/` lacks aborts before anything is written.
- `STALE <page>` reports a hub page the file no longer names. It is never deleted. `UNGROUPED <note>` reports each question in no problem.
- `key` is the problem's stable id in the database. The first push writes it in for a new problem; keep it across renames.
- When the file is missing and `raw/_problems.json` exists, `build_wiki.py` restores it from there (`RESTORE`). A hub page it creates (a vault rebuilt from `raw/`, or a hub renamed: matched by `key`) gets the pushed Synthesis; an existing page is left alone, so a Synthesis you cleared stays cleared.

`Wiki/capability_map.json` places every hub under one capability of one domain and says how the domains depend on each other (`{root, domains: [{key, title, summary, capabilities: [{title, problems: [hub key, or title before its first push]}]}], relations: [{source, target, label}]}`). `build_wiki.py` draws `Wiki/Synthesis/Claude capability map.md` from it, only between its generated markers: a mindmap, the domains with the principles (`see`) their hubs rest on, and one diagram per domain with the questions hubs share. A hub node `p<n>` (its place in `Wiki/problems.json`) is filled with its crate colour from `raw/_problems.json`. A ref no hub has, or a hub placed twice, aborts; `UNMAPPED <title>` lists hubs placed nowhere; without the file the page is left alone; when it is missing and `raw/_capability_map.json` exists, it is restored from there (`RESTORE`).

## Push an improvement pass into MongoDB
```
uv run python scripts/push_findings.py [DATABASE_URL] [--vault DIR] [--dry-run]
```
The vault is where questions are improved; the database keeps each finished pass (`problems`, `question_findings`, through `FindingsService.push` in `src/claude_exam/api/findings/`).
- Reads every question note's `id`, file name (its title) and `tags`, `Wiki/problems.json`, each hub's `## Synthesis`, and `Wiki/capability_map.json` when there is one.
- Prints the diff (`ADDED`, `CHANGED` with the fields, `REMOVED`). Without `--dry-run` it stores the pass, writes new problems' keys into `Wiki/problems.json` and appends `## [date] push | ...` to `log.md`. Pushing the same pass again writes nothing. Titles may swap or be handed on within one pass. Moving a problem in `Wiki/problems.json` counts as `moved`, not as a change. After a push that changed something it prints `next: ... export_raw.py`: run it, so `raw/` carries the pass (until then `import_raw.py` prints `PUSH` for what was already pushed).
- Refuses before writing, exit code 1, when:
  - the vault is not consistent: `problems.json` does not read or names an id `raw/` lacks, a hub is `MISSING` (run `build_wiki.py`), or a hub page is `STALE`;
  - a rule is broken: a title that is not a valid page name or is a catalog page's name, a title used twice, non-kebab tags, an unknown question.
- `UNGROUPED` notes and `UNMAPPED` hubs (placed nowhere on the capability map) are listed, not refused. A map that does not read, names a problem the pass lacks or places one twice is refused. The keys given to new problems replace their titles in the map's refs too.
- A stored problem the pass no longer lists is deleted. A question with no note keeps its stored findings.

## Rebuild existing notes from raw
`python -I scripts/import_raw.py [vault] [--dry-run] [--force]` re-renders notes that already exist. It keeps their tags, rating and title (file name). `PUSH <note>` marks a note whose title or tags differ from the last push (raw `title`, `tags`): run `push_findings.py`.
- All records are matched and validated first. Any problem aborts before a file is written.
- Notes with a `status` other than `new`, or with a `##### Notes` section, are skipped unless you pass `--force`. `--force` then keeps their status and Notes.
- Otherwise it overwrites the note body, so use it after changing the template.

## Backfill properties on hand-written notes
`python -I scripts/backfill_props.py [vault] [--dry-run]` adds `category` (the folder name) and `status` (`reviewed` if rated, else `new`) to notes that lack them. Idempotent.

## Tags
`python -I scripts/normalize_tags.py [vault] [--dry-run]` merges synonym tags using `qlib.notes.TAG_SYNONYMS`.

Tests: `tests/test_export_raw.py`, `tests/test_vault_scripts.py`, `tests/test_push_findings.py`.
