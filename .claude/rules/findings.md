---
paths:
  - "src/claude_exam/api/findings/**"
  - "src/claude_exam/api/routers/findings.py"
  - "scripts/push_findings.py"
  - "src/claude_exam/problem_palette.py"
  - "src/claude_exam/api/problem_palette.py"
  - "tests/test_findings.py"
  - "tests/test_push_findings.py"
  - "tests/test_problem_palette.py"
---

## Vault findings (`api/findings/`, `/problems`, `scripts/push_findings.py`)

The study vault is where questions are improved: normalization and adjustment passes that make the question flow more informative for the learner. A pass leaves decision-shaped titles (the note file names), normalized tags, and the problem groups (`Wiki/problems.json` with each hub's `## Synthesis`). After a pass they are pushed into MongoDB, and `export_raw.py` carries them back into `raw/`, so a vault rebuilt from the database starts from the last pass. `examination` is not touched.

- **Collections** (`findings/repository.py`, the only code touching them; layout in its docstring):
  - `problems` (`ProblemRepository`): `key` (stable slug, unique, never changed), `title` (unique without case), `order`, `summary`, `question_ids`, `see`, `synthesis`.
  - `question_findings` (`QuestionFindingsRepository(RecordRepository)`): `title` (unique without case, partial), `tags`.
  - `problem_colours` (`ProblemColourRepository`): `key`, `colour` (both unique). This is each problem's permanent crate colour in the game, a slot from 0:
    - A push gives every problem without one the next slot after the highest ever given, in the vault's order. The first push gave each its `order`, which were the colours the game had used.
    - The collection is append-only. A rename or reorder keeps the slot, and a removed problem keeps its entry, so its slot is never reused and it gets the same colour if it comes back.
    - A dry run only counts the slots it would give (`PushReport.colours_assigned`).
  - `capability_map` (`CapabilityMapRepository`): one document (`key` "claude"), the vault's capability map: `root`, `domains` (`key`, `title`, `summary`, `order`, `capabilities` of `{title, problem_keys}`) and `relations` (`{source, target, label}`, domain keys: the target builds on the source). Only this curated structure is stored; counts, colours, principles and shared questions are derived when it is read.
  - `knowledge_relations` (`KnowledgeRelationRepository`): one document (`key` "claude"), the vault's `Wiki/relations.json`: `hubs` and `objectives` edge lists (`source`, `target`, `type`, `why`, `evidence`, `status`); see `knowledge-graph.md` for the types and the proposal scripts.
  - All of them are curated, not derived, so `scripts/reset_db.py` keeps them (`CURATED`).
- **Rules** (`findings/rules.py`, pure):
  - a title is a valid vault page name (`qlib.text.page_name`'s characters; no trailing `.` or `.md`; `tests/test_findings.py` pins the agreement);
  - a question title is not a catalog page's name (`reserved_titles`: company, chapters, objectives, `index`, `log`, `Misconceptions`, `CLAUDE`), nor a problem's, nor another question's;
  - tags are kebab-case (nesting with `/`);
  - a problem's `question_ids` exist, are not empty and do not repeat.
- **Service** (`findings/service.py` `FindingsService`):
  - `push(VaultIteration, dry_run)` is the one write path:
    - it checks the whole pass and writes nothing on any fault (`FindingInvalid`, 422 `finding_invalid`, all faults listed);
    - it writes only what changed and returns `PushReport` (added, changed with the fields, removed; `keys` by title);
    - a stored problem the pass no longer lists is deleted; a question the pass does not name keeps its findings (a held question, or one gone from the bank: its stored title stays taken, since a rebuild restores it);
    - titles may swap or be handed on within a pass: the renamed documents first free their old titles (`clear_titles`, `$unset`; both `title_unique` indexes are partial on strings), then take the new ones; a push cut off between the two leaves them untitled and the next one sets them;
    - a problem that only moved is counted as `moved` (its `order`), not as changed;
    - a problem without `key` takes the stored one with its title (a vault that lost its keys), else a new slug (`rules.key_of`);
    - a unique-index clash is 409 `title_taken`.
  - Reads: `question` (404 `question_not_found`), `problem_list`, `problem` (404 `problem_not_found`).
- **Routes** (`routers/findings.py`, read-only, behind `require_api_key`): `GET /problems`, `GET /problems/{key}`, `GET /questions/{id}/findings` (`title: null` for a question no pass has named). A pass is pushed by the script, which would overwrite anything written through the API, so there are no write routes.
- **The push**: `uv run python scripts/push_findings.py [DATABASE_URL] [--vault DIR] [--dry-run]`.
  - It reads the notes' ids, file names and tags, `Wiki/problems.json` and the hubs' synthesis (`qlib.pages.hub_synthesis`).
  - It stores each hub's `question_ids` in **teaching order** (`qlib.pages.teaching_order`, 2026-12-21): the questions the synthesis's `### What sets each one apart` list links, in that order, then the rest in `problems.json` order; `problems.json` itself is not rewritten. The game's route round walks a hub in that order (`knowledge-graph.md`). A hub of 2+ questions without the list is printed as `UNORDERED` (listed, never a fault; the `duplicate-patterns` skill writes the list in teaching order).
  - It refuses before asking the database when the vault is not consistent: problems.json errors, a `MISSING` hub (run `build_wiki.py`), a `STALE` hub. `UNGROUPED` is only listed.
  - It prints the diff. Without `--dry-run` it stores the pass, writes new keys into `Wiki/problems.json` (`qlib.problems.write_problems_file`) and appends a `push` entry to the vault's `log.md`. After a push that changed something it prints `next: ... export_raw.py`, the step that closes the loop. A problem listing a question `raw/` lacks (held, or gone) is refused by it and by `build_wiki.py` with what to do.
  - The vault's `CLAUDE.md` (source `scripts/vault_skeleton/CLAUDE.md`) has the **Improve** workflow, and the `problem-linker` skill ends with the push.
- **The capability map** (the vault's `Wiki/capability_map.json`, drawn into `Wiki/Synthesis/Claude capability map.md` by `build_wiki.py`): every hub placed under one capability of one domain, plus the domain relations.
  - A pass carries it as `VaultIteration.capability_map` (None: the stored map stays). `push` checks it with the rest (`rules.capability_map_faults`: slug domain keys used once, titles, a capability with problems, a ref no pushed problem has (a ref is a key, or a title before the first push, stored as the key it gets), a problem placed twice, relations between known, different domains, once each), so a bad map writes nothing at all. A pushed problem it places nowhere is `PushReport.unmapped` (`UNMAPPED`), not a fault, so a pass that adds a hub is not blocked. `PushReport.capability_map` is `added`/`changed`/`unchanged`/`none`; the script writes the keys back over title refs, changing nothing else in the file (`qlib.capability_map.replace_capability_map_refs`: hand-added fields and key order stay). A pass without a map leaves the stored one, and the keys it still places that the pass no longer pushes are `PushReport.map_stale` (`STALE MAP`). Refs resolve the same way on both sides (`rules.resolve_ref`, `qlib.problems.resolve_problem_ref`: a key, else a title in any case), and `qlib.capability_map.load_capability_map` refuses what the push would (repeated domain titles, a relation to itself, twice or both ways), so `build_wiki.py` never draws a map the push refuses. Domain node ids in the diagrams are `d_<key>`, so no key is a Mermaid keyword or another node's id.
  - `export_raw.py` writes `raw/_capability_map.json` (the vault's shape) and gives each problem in `raw/_problems.json` its `colour` (slot) and `hex`. The hex comes from `problem_palette.py` `PALETTE`, a copy of the game's 128 crate colours (`ProblemPalette.uss`; `tests/test_problem_palette.py` compares the two when the game repo is next to this one). So the vault's diagrams paint a problem like its crate. `build_wiki.py` restores the JSON from raw when missing (`RESTORE`), aborts on a ref no hub has or a hub placed twice, and lists `UNMAPPED`.
  - `GET /v2/game/capability-map` (`CardService.capability_map`, same query parameters and scope as `/problems`) → `GameCapabilityMap {root, domains: [{key, title, summary, order, problem_count, question_count, capabilities: [{title, problems: GameMapProblem[]}]}], relations, principles: [{domain, principle, count}], shared: [{source, target, count}]}`. `GameMapProblem` is `GameProblem` (`colour` is the crate's slot, the same as everywhere in `/v2/game`; `count` served questions) plus `principles` (its `see` pages). A key no pushed problem has is left out, with a capability, domain or relation it leaves empty; before a push the lists are empty (never a 404). It places each problem under the capability that fixes it, so the game shows it outside play, not while a question it covers is unanswered.
- **The curated relations** (`Wiki/relations.json`): a pass carries them as `VaultIteration.relations` (None: the stored ones stay; then `PushReport.relations_stale` lists the hub keys they name that the pass no longer pushes, `STALE RELATIONS`). `push` checks them with the rest (`rules.relation_faults`, against this pass's problem keys and questions and the objective catalog) and replaces the stored document whole; `PushReport.relations` is `added`/`changed`/`unchanged`/`none`. `push_findings.py` reads the file through `qlib.relations.load_relations` (malformed: refused before the database) and sends `qlib.relations.relations_payload` (no extra keys). No route serves them yet; only `reviewed` edges may reach the game, and their `why` only outside play or after answering.
- **The game's view** (`game/card_findings.py` `CardFindings`, read through the findings repositories): only a whitelist reaches `/v2/game`. A problem's `key`, `title`, `order`, `colour` (its slot, -1 before the push that gives it one; an int, since the game's `JsonUtility` can't read null) (+ served `count` in `GET /v2/game/problems`) and a question's `tags` (`GET /v2/game/tags` with counts). Never a problem's `summary`, `synthesis` or `see`, nor a question's vault `title`: they name the fix, and the game gets cards before answering (`tests/test_game_v2.py` checks none leaks). The one exception is the capability map, which carries the problems' `see` pages as `principles`, by the user's decision; it never carries a `summary`, `synthesis` or question ids either.
  - Every `GameCard` the game gets (round, batches, replayed batches, added question, browse, search) carries `problems: [{key, title, order}]` (vault order; a question may be in several) and `tags` (`FindingsIndex.enrich`).
  - `GameRoundRequest.problem` / `problems` / `domain` / `tag` resolve to question ids once, in `create_round`; the round keeps them in `filters.ids`, and `card_query` matches `question_id: {$in: ids, $nin: in_round}`, so batches stay inside the set.
    - The problem keys (`problem`, `problems`, and the problems a capability-map `domain` holds) give the union of their questions. That union is intersected with `tag`. A key no problem has is skipped.
    - A domain's problems come from `map_placement`, the same walk `capability_map` serves: each pushed problem goes under the first capability that lists it. So a domain round's `total` is the node's `question_count`.
    - 404 `no_questions` when no key is known, when the domain is unknown or empty (or no map is pushed), or when the tag is on no question.

Tests: `tests/test_findings.py` (rules, push, routes over `tests/fakes.py` `FakeStore`, which enforces the unique titles; `test_no_push_ever_writes_the_question_bank` runs every kind of push against `examination` behind a read-only guard), `tests/test_push_findings.py` (the script on a made-up vault, and the way back through `raw/`, the capability map's push, drawing and restore included), `tests/test_problem_palette.py`.
