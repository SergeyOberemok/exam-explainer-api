---
name: problem-linker
description: Use when the user wants the study vault's questions grouped or linked by the problem they pose, wants to refresh or regroup the problem hubs or the Obsidian graph view, or after new questions were ingested into the vault (../claude-exam-questions). Clusters the question notes with the claude-exam-vault MCP server (groups, similar, distances), names each recurring problem, curates Wiki/problems.json, and renders one hub page per problem under Wiki/Problems with build_wiki.py, so the questions cluster around their hub in the graph view, then pushes the pass into the database (push_findings.py). Never edits question notes, raw/ or generated regions. For near-duplicates, recurring misconceptions and what sets sibling questions apart, use duplicate-patterns, which follows this one.
---

# Problem linker

The questions in the study vault (`../claude-exam-questions`, layout in its `CLAUDE.md`) are linked to
their chapter and objectives through frontmatter. This skill adds the third axis: **the problem a
question poses**, which cuts across chapters ("a subagent knows only what it is given" comes up in
four chapters). Each problem is a hub page that links its questions, so in Obsidian's graph view the
questions gather around coloured hubs.

Who does what:
- **Claude** decides the grouping and the names. It writes them to `Wiki/problems.json`.
- **`build_wiki.py`** renders `Wiki/Problems/<Title>.md` from that file, between the generated markers. It also adds a `## Problems` section to `index.md`.
- **`scripts/push_findings.py`** stores the finished pass in the database: the problems (with each hub's synthesis) and the questions' titles and tags. `export_raw.py` brings them back into `raw/`, so a vault rebuilt from the database starts from this pass.
- **`.obsidian/graph.json`** (from `scripts/vault_skeleton/`) colours the hubs and hides `index`, `log`, `Misconceptions` and `Problems across questions`, because those pages link to everything.

## `Wiki/problems.json`

```json
{"method": "groups(kind=question, threshold=0.69) ...", "updated": "YYYY-MM-DD",
 "problems": [{"key": "a-subagent-knows-only-what-it-is-given",
               "title": "A subagent knows only what it is given",
               "summary": "One line: what goes wrong, and the kind of fix.",
               "questions": ["<raw id>", "..."],
               "see": ["Subagents start with nothing"]}]}
```

- `key` is the problem's stable id in the database. The first push gives a new problem its key and writes it into this file. Leave it out for a new problem; never change or reuse one. Keep it when you rename a problem, so the database sees a rename rather than a removal and an addition.
- `questions` holds raw `id`s, taken from the note frontmatter or from the `get_note` / `search` results. File names are not used, so a renamed note stays in its problem.
- `see` holds the names of related wiki pages, usually `Wiki/Synthesis/` pages. The hub names them in plain text, not as links.
- **A hub links only its questions.** Its chapters, objectives and `see` pages are plain text. Chapters and objectives each link a quarter of the bank, so links from hubs to them would pull every question into one cluster in the graph.
- A title must follow the vault's title rules:
  - no `\ / : * ? " < > | [ ] # ^`, and it must not end in `.` or `.md`;
  - it may not share a name with a question note or with a wiki page;
  - it names **the problem, not the fix** ("Output that varies in shape or doesn't parse", not "Use few-shot examples"), because the fix is what the questions test.
- A question usually belongs to one problem. It may belong to two only when it truly poses both.

## Steps

1. **Check the index.** Run `index_status`. If it is behind the vault, the server either syncs (the vault's own server) or reports `pending`. In the second case, run `uv run --extra rag python -m claude_exam.rag index` from this repo first.
2. **Cluster the questions.**
   - Run `groups(kind="question", stats_only=true)` and choose a threshold around the 90th percentile of the pairwise similarities. Write the threshold and the spread into `method`.
   - Run `groups(kind="question", threshold=<t>)`.
   - To cross-check, run `groups(level="chunk", section_kind="case", kind="question")`. It clusters the scenarios alone, without the answers. Where the two runs disagree about a question, read it before placing it.
3. **Reconcile with the current `Wiki/problems.json`.** Read the file. If it is missing, start from `Wiki/Synthesis/Problems across questions.md`. Keep the titles stable:
   - When a group mostly matches an existing problem, keep that problem's title and update its members.
   - Place a new question by calling `similar(<its note>, kind="question")` and adding it to the problem its nearest neighbours belong to. If no problem fits, leave it ungrouped.
   - Check the placement with `distances(by="problem", section_kind="case")` (and `"answer"`). `placements` gives each UNGROUPED note its nearest hubs; `no_close_group` means none is close, so leave it ungrouped or start a hub if several share it. `misfits` lists members nearer another hub than their own (with themselves left out of their own): read those with the largest margins (about 0.08 and up) and move them only when reading agrees. `pairs` lists the closest hubs: a merge candidate, or two hubs whose synthesis must say what separates them. Small margins and two-member hubs are noisy; the scores only point at what to read.
   - When a group holds two problems, split it. Read the members with `get_note(ref, sections=["Question","Answer"])` to see where the line falls. The clustering mixes scenario and answers, so the same setting can pull unrelated problems together.
   - When a group gathers questions that train different objectives, check that they really pose one problem. If they do, that is the point of a problem hub: the same problem shows up under several objectives.
   - Drop a problem only when no question is left in it. Its page then shows up as STALE.
4. **Write `Wiki/problems.json`**, with today's date in `updated`.
5. **Render the hubs.** From this repo, run `python -I scripts/build_wiki.py --dry-run`, then `python -I scripts/build_wiki.py`.
   - `ERROR` (an unknown id, a bad title, a title used twice) or a name clash means nothing was written. Fix the file and run it again.
   - `STALE Wiki/Problems/<x>.md` means the mapping no longer names that page. Delete the page if the problem is gone. If it was renamed, move its `## Synthesis` text to the new page, then delete it.
   - `UNGROUPED <note>` lists the questions that are in no problem. Fine for one-offs. Mention them in the overview.
   - `UNMAPPED <title>` lists hubs the capability map (`Wiki/capability_map.json`) places nowhere. Place each new hub under the capability its correct answers use, in one domain (add a capability if none fits), and replace a renamed hub's old title there; a dropped hub must leave the map too, or the build aborts. Run `build_wiki.py` again: the map page's diagrams follow. The full procedure (reviving a lost domain, the page's Open issues, push and the no-op checks) is the `capability-map` skill.
     - `distances(by="domain")` (and `by="capability"`) suggests a domain for each unmapped hub, with placed hubs nearer another domain as `misfits`. A hub flagged `no_close_group` has no fitting domain: propose a new one (a domain the map lost may be in the git history of `capability_map.json`) rather than the nearest wrong one. When the user has left the map to a later iteration, record the suggestions with their scores under Open issues on the map page instead of editing the map.
6. **Write the synthesis.** On each new or changed hub, write the `## Synthesis` section below the generated part. Write the decisive distinction across its members, and what makes the wrong answers tempting there. Base it on the members' Answer and "Why not the others" sections. Name objectives, chapters, synthesis pages and other hubs in plain text, without `[[ ]]`, so the hub keeps linking only its questions. Also update `Wiki/Synthesis/Problems across questions.md`, the overview of the hubs: how they were made, the hub links, what is not grouped, and the open issues. Keep what `duplicate-patterns` wrote: each hub's `### What sets each one apart` block, and the overview's "Same core, different twist" and near-duplicate lines.
7. **Close the step.**
   - Run `build_wiki.py` again; `index.md` lists the synthesis pages.
   - Append `## [YYYY-MM-DD] lint | problem hubs` to `log.md`, with the threshold, the number of hubs, the questions covered and the splits made.
   - Run `uv run --extra rag python -m claude_exam.rag index` so the hubs become searchable.
8. **Push the pass into the database.** After an ingest, run the `duplicate-patterns` skill first, since it adds to the same hubs, and push once when both are done. From this repo:
   1. Run `uv run python scripts/push_findings.py --dry-run` and read the diff: added, changed and removed problems and questions.
   2. Run `uv run python scripts/push_findings.py`. It stores the pass and gives new problems their key in `Wiki/problems.json`. It also appends a `push` entry to `log.md`.
   3. Run `uv run python scripts/export_raw.py`, so `raw/` carries the pass.
   - The push refuses, and writes nothing, when the vault is not consistent: `MISSING` (a hub not built), `STALE`, or a rule broken (a title or tag the vault rules forbid, a title used twice, an unknown question, a capability map naming a hub the pass lacks or placing one twice). Fix it and push again. `UNGROUPED` and `UNMAPPED` are only listed, but place `UNMAPPED` hubs before pushing: the game draws the map from the push.

## Graph view

The vault's `.obsidian/graph.json` carries:
- a search filter: `-path:/^(index|log|CLAUDE|Wiki\/Misconceptions|Wiki\/Synthesis\/Problems across questions)\.md$/ -path:Templates/`;
- colour groups for `Wiki/Problems/`, `Wiki/Objectives/`, `Wiki/Chapters/`, `Wiki/Synthesis/`, `Wiki/Story/`, and one for each `Questions/<Category>/` folder.

A new vault gets the file from `init_vault.py`. In an existing vault, merge `search` and `colorGroups` into it by hand, which keeps its forces and zoom. Obsidian rewrites the file while the graph tab is open, so close the tab first. A category folder added later needs its own colour group.

Useful views to suggest to the user:
- The global graph as is: problem hubs with their questions, linked to the objectives and chapters.
- Filter `path:Wiki/Problems/ OR path:Questions/`: only the problems and their questions.
- The local graph of a hub, depth 2: its questions and what else they share.

## What not to do

- Do not edit question notes. Their frontmatter and body are re-rendered from `raw/`.
- Do not edit the generated region of a hub page. Change `problems.json` and run `build_wiki.py` again.
- Do not invent problems that no clustering or reading supports. Do not force every question into a problem.
