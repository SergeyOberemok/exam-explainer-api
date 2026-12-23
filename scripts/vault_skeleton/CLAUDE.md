# CLAUDE.md: how this vault works

This Obsidian vault is a wiki about the question bank of a Claude certification exam
and about the game built on it. It follows the "LLM wiki" pattern. Scripts compile the
facts from the database. Claude maintains the synthesis on top of them. The person using
the vault reads it, asks questions and rates their understanding.

The scripts live in the API repository (`../exam-explainer-api/scripts/`, see its
`README_vault.md`). Run them from that folder.

## Layers

| Layer | What | Who writes it |
| --- | --- | --- |
| `raw/*.json` | One file per question, exported from MongoDB (question, key, feedback, objectives, misconceptions, story, game play-through, and `explainer`: the question in simple words, where written, shown in the note's folded "In simple words" block). `raw/_catalog.json`: company, stages, chapters, objectives. | `export_raw.py` only. **Never edit.** |
| `Questions/<Category>/<Title>.md` | One note per question, rendered from `Templates/Question_Template.md`. | `new_from_raw.py` creates; `import_raw.py` re-renders. By hand: only `rating`, `status`, `tags`, the file name, and a trailing `##### Notes` section. The `==highlight==` marks are the question's keywords (`raw` `game.highlights`, picked by the pipeline): `apply_highlights.py` and every re-render write them; never by hand. |
| `Wiki/Story`, `Wiki/Chapters`, `Wiki/Objectives`, `Wiki/Problems`, `Wiki/Misconceptions.md`, `index.md` | Entity, problem-hub and overview pages. | `build_wiki.py` writes **only between** `<!-- generated:start … -->` and `<!-- generated:end -->`. Claude writes the `## Synthesis` section below the generated part. |
| `Wiki/problems.json` | The problem hubs: each recurring problem's stable `key` (given by the first push), title, one-line summary, its questions (by `id`) and related `see` pages. `build_wiki.py` renders one `Wiki/Problems/<Title>.md` per problem. A hub links **only its questions** (chapters, objectives and related pages are plain text, also in its Synthesis), so in the graph view the questions cluster around it. | Claude, with the `problem-linker` skill (API repo). |
| `Wiki/capability_map.json` | The capability map: domains (key, title, summary), their capabilities, the problem hubs placed under each (by `key`; a new hub by title until its first push), and how the domains depend on each other. Every hub sits under exactly one capability. `build_wiki.py` draws the diagrams of `Wiki/Synthesis/Claude capability map.md` from it (only between its generated markers), in the crate colours of the last push; the game reads it after the push. | Claude, when hubs change (API repo `problem-linker`). |
| `Wiki/entities.json`, `Wiki/entity_links.json` | The entity catalog (what the game's cards draw, with one icon per Claude entity, scene classes with alternate icons, action classes; by stable `key`) and each card's cast members and actions linked to it (`{questions: {id: [{ref, name, key}]}}`; a member whose name is a catalog spelling needs no link). `build_wiki.py` writes `Wiki/Entities/<key>.md` per entity: the questions whose card draws it. | Claude, with the `entity-linker` skill (API repo); `link_entities.py --write` proposes links. |
| `raw/_entities.json`, `raw/_entity_links.json` | The catalog and links as the database holds them after the last push; `build_wiki.py` restores the vault files from them when missing. Each `raw/<id>.json` also carries its card's `game.cast` and `game.actions` with the entity each is drawn as. | `export_raw.py` only. **Never edit.** |
| `Wiki/relations.json` | Typed relations between problem hubs (`REQUIRES`, `CONTRASTS_WITH`, `SAME_PRINCIPLE`, `LEADS_TO`, `ADVANCED_OF`, by hub `key`) and between learning objectives (`REQUIRES`: the learning order), each with a `why`, `evidence` question ids and a `status` (`proposed` by ICA, `reviewed` once the user accepts it); `unrelated` lists hub pairs judged unrelated. `build_wiki.py` writes "Related problems" on the hub pages (other hubs named, not linked) and "Learning order" on the objective pages. | API repo `propose_relations.py` / `propose_prerequisites.py` propose; Claude audits with the `relation-linker` skill; the user sets `reviewed` or deletes. |
| `raw/_relations.json` | The relations as the database holds them after the last push; `build_wiki.py` restores `Wiki/relations.json` from it when missing. | `export_raw.py` only. **Never edit.** |
| `raw/_question_links.json`, `raw/_campaigns.json`, `case` in `raw/<id>.json` | The links between questions (type, the line the player reads, why, the audit's verdict; `dropped` holds the rejected ones), the campaigns the game plays, and each linked question's inputs and outputs. `build_wiki.py` writes one `Wiki/Campaigns/<Title>.md` per campaign from them; question notes do not link to each other. | API repo `question-links` skill and `export_raw.py`. **Never edit.** |
| `Wiki/pattern_labels.json` | Each question's question-shape patterns (`{id: {hash, labels: [{label, options, why}], applied, rejected}}`), the labels a model found with the key in view; each label is a `pattern/<label>` tag on the note (the game shows them only after an answer). Derived: a question whose message changed (`hash`) is sent again. | API repo `scripts/classify_patterns.py` only. Remove a wrong tag in the note: the next run records it as `rejected` and never adds it back. |
| `raw/_capability_map.json` | The capability map as the database holds it after the last push; `build_wiki.py` restores `Wiki/capability_map.json` from it when missing. | `export_raw.py` only. **Never edit.** |
| `raw/_problems.json` | The problems as the database holds them after the last push, each with its hub's synthesis and crate colour in the game (`colour` slot, `hex`). When `Wiki/problems.json` is missing, `build_wiki.py` restores it from here; a hub page it creates (a rebuilt vault, a renamed hub) gets the pushed Synthesis, so one you cleared stays cleared. | `export_raw.py` only. **Never edit.** |
| Database: `problems`, `question_findings`, `capability_map`, `entity_catalog`, `knowledge_relations` | The last pushed improvement pass: the problems and their synthesis, each question's title (its note's file name), tags and entity links, the capability map, the entity catalog and the relations. `export_raw.py` writes them back into `raw/` (`title`, `tags`, `problems` per question). | `push_findings.py` (API repo), after a pass. |
| `.obsidian/graph.json` | Graph view: colour groups per page kind and question category; `index`, `log`, `Misconceptions`, `Problems across questions` and `Claude capability map` filtered out (they link to everything). | `init_vault.py`; by hand after. |
| `Wiki/Synthesis/*.md` | Analyses, comparisons, answers worth keeping, study guides. | Claude. |
| `log.md` | Append-only timeline. | `build_wiki.py` and Claude. |
| `Wiki/Questions.base` | Table views over the question notes. | By hand. |
| `.rag/` | The search index: the question notes, `Wiki/**` and `index.md` in chunks, with local embeddings (Ollama, `qwen3-embedding`) in LanceDB. Derived; delete it to rebuild. | `python -m claude_exam.rag index`, or this vault's MCP server (`--allow-writes`; the servers other projects start only read it). |
| `.mcp.json` | Starts the `claude-exam-vault` MCP server from `../exam-explainer-api` (edit the path if the API repo lives elsewhere). | `init_vault.py`. |

This vault is where the questions are improved: normalization and adjustment passes that
make the question flow more informative for the learner (titles, tags, problem groups and
their synthesis). The database receives each finished pass through `push_findings.py`.

Facts (what a question asks, which answer is right, which objective it trains) come from
`raw/`. Never contradict them in synthesis. If something in `raw/` looks wrong, write
it under **Open issues** in the page's Synthesis section, and log it. Fixing it happens
in the database, followed by a new export.

## Conventions

- Link with `[[Page Name]]`. Obsidian resolves links by file name, so a question note
  must never share a name with a wiki page (`build_wiki.py` refuses to run if one does).
- Note titles state the decision ("Independent reviewer instead of same-context
  self-review"). They have no `: ? / # [ ] |`, and must not end in `.md` (Obsidian would
  read the link as a file extension).
- Frontmatter on question notes:
  - `id`, `category`, `domain`, `chapter` (a link), `stage`, `order`, `objectives`
    (links), `difficulty` (1-3), `level`, `correct`;
  - `status` (`new` → `reviewed`) and `rating` (0-100, self-assessed).
- Synthesis pages carry frontmatter `type: synthesis`, `summary: <one line>`, `sources:`
  (a list of the links they rest on), and `updated: YYYY-MM-DD`.
- Keep a synthesis page to one topic. Cite the question notes it rests on.
- Log entries start with `## [YYYY-MM-DD] <kind> | <title>`. Kinds: `build`, `ingest`,
  `query`, `lint`, `rename`, `push`.

## Workflows

### Ingest (new questions arrived in the database)
1. From the API repo:
   ```
   uv run python scripts/export_raw.py
   python -I scripts/new_from_raw.py --dry-run
   python -I scripts/new_from_raw.py
   python -I scripts/apply_highlights.py
   python -I scripts/build_wiki.py
   ```
2. Read each new note (the `CREATE` lines). Titles are cut from the stem and are often
   clumsy. Rename each such note to a short decision-shaped title ("Independent reviewer
   instead of self-review"). Notes are matched by `id`, so renaming is safe. Then:
   - Run `import_raw.py`, which updates the `# Title` heading to match the new file name.
     It skips notes that are `reviewed` or have Notes; give it `--force` for those.
   - Run `build_wiki.py` to update the links.
   - Log a `rename`.
   - The new titles reach the database with the push at the end of the ingest (step 7).
3. For every chapter and objective that gained questions, update its `## Synthesis`:
   - what the questions have in common;
   - the decisive distinction they test;
   - how this connects to other objectives (see "Mistaken for this objective");
   - contradictions with what the page already said.
4. Add or update `Wiki/Synthesis/*` pages when a pattern spans pages, for example "self-review vs
   independent review across chapters".
   Place the new questions in the problem hubs: follow the `problem-linker` skill
   (cluster with `groups`/`similar`, update `Wiki/problems.json`, keep existing titles,
   write each changed hub's `## Synthesis`).
   Then follow the `duplicate-patterns` skill (API repo): near-duplicate questions, wrong
   beliefs that recur across questions, and **What sets each one apart** on every hub with
   three or more questions.
5. Run `build_wiki.py` again (it lists Synthesis pages in `index.md`), then append an
   `ingest` entry to `log.md`: what was added, which pages were touched.
6. Update the search index (from the API repo; it embeds only the chunks whose text
   changed): `uv run --extra rag python -m claude_exam.rag index`.
7. Push the pass into the database (see Improve, step 4).

### Improve (a normalization or adjustment pass)
Titles, tags, problem groups or hub synthesis changed to make the questions read better:
1. Make the changes: rename notes in Obsidian (it updates the links), fix tags
   (`normalize_tags.py`), regroup with the `problem-linker` skill, write the hubs' Synthesis,
   place every new or renamed hub in `Wiki/capability_map.json` (API repo `capability-map` skill),
   link new cards' cast to the entity catalog (API repo `entity-linker` skill), propose and
   review the relations of new hubs (API repo `relation-linker` skill), tag new
   questions with their patterns (API repo `uv run python scripts/classify_patterns.py`: only the
   questions not yet in `Wiki/pattern_labels.json`; `--dry-run` first).
2. Run `build_wiki.py`. It must report no `ERROR` or `STALE` (`UNGROUPED` is fine; `UNMAPPED`
   names hubs the capability map does not place yet: place them).
3. Lint what you touched (see Lint).
4. From the API repo:
   ```
   uv run python scripts/push_findings.py --dry-run
   uv run python scripts/push_findings.py
   uv run python scripts/export_raw.py
   ```
   Read the dry run's diff before pushing. The push refuses, writing nothing, when the vault
   is not consistent or a title or tag breaks a rule, or when the capability map names a
   problem the pass lacks or places one twice. It gives new problems their `key` in
   `Wiki/problems.json` and in the map's refs, and logs a `push`. After a change to the entity
   catalog or links it prints `next: POST /examination/compose/backfill`: run it before the
   export, so the cards draw the new icons. `import_raw.py` prints `PUSH <note>` for notes
   whose title or tags are newer than the last push.

### Query (the user asks something)
1. Find the material with the search index. The `claude-exam-vault` MCP server
   (`.mcp.json`; needs Ollama running for meaning search, keywords work without it)
   has the same commands as tools: `search`, `similar`, `groups`, plus `get_note` (a
   note whole, or only some `sections`), `get_raw` (a question's export as JSON, or only
   some `fields`), `catalog` (chapters, stages, objectives with
   counts: the filter values) and `index_status`. This vault's server may write: reads
   bring the index up to date first, `reindex` does it explicitly (also after a model
   change), and `update_note` records a `rating`, `status` or note the user stated.
   Without the server, use the CLI (from the API repo, `R="uv run --extra rag python
   -m claude_exam.rag"`; each command updates the index first):
   - `$R search "<question or topic>"`: hybrid keyword + meaning search, one hit per note
     (`--kind question|objective|chapter|synthesis`, `--objective`, `--chapter`,
     `--wrong-only`, `--chunks`, `--full`, `--json`);
   - `$R similar "<note title, path or id>"`: the notes nearest to one;
   - `$R groups`: clusters, for analysis across questions. `--level chunk
     --section-kind misconception --min-notes 2` gives misconceptions that recur across
     questions (each wrong answer's belief, embedded alone); `--kind question` groups
     questions by topic across chapters (compare with their objectives); `--level chunk
     --wrong-only` clusters whole wrong options, which finds near-duplicate questions;
     `--stats` shows the similarity spread, to pick `--threshold`.
   Then read the pages and notes it points to. `index.md` is still the map.
2. Answer with links to the notes and pages used.
3. If the answer is worth keeping (a comparison, an explanation that took work, a study
   plan), file it as `Wiki/Synthesis/<Title>.md`, run `build_wiki.py`, and log a `query`.

### Lint (periodically, or when asked to "health-check the wiki")
Report, then fix what is safe to fix:
- question notes no wiki page links to (orphans), and wiki pages with no inbound links;
- questions whose raw `objectives` or `game` is null (the pipeline has not finished them);
- objectives with fewer than 2 questions, and chapters or stages with no questions (gaps
  worth new practice questions);
- notes still titled from a cut-off stem;
- synthesis claims that newer questions contradict, or that cite notes that no longer exist;
- frequent confusion pairs on [[Misconceptions]] with no synthesis page explaining the
  difference;
- question groups (`groups --kind question`) whose members train different objectives
  (a tag may be wrong), misconception groups across questions with no synthesis page,
  and near-duplicate questions (`groups --level chunk --wrong-only --threshold 0.78`);
  the `duplicate-patterns` skill (API repo) covers the last two;
- problem hubs out of step with the clustering: `UNGROUPED` and `STALE` lines from
  `build_wiki.py`, hubs whose members drifted apart, hubs without a `## Synthesis`
  (fix with the `problem-linker` skill).

Log a `lint` entry with the findings.

## What not to do
- Do not edit `raw/`, `Templates/`, `.rag/` or the generated regions. They are overwritten.
- Do not change a question's Question, Answer, Explanation or play-through text in its
  note. `import_raw.py` re-renders them from `raw/`.
- Do not invent ratings or notes for the user. Record them (`update_note`) only when the
  user states them.
