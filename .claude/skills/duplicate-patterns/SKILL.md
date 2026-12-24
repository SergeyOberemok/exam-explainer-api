---
name: duplicate-patterns
description: Use when the user wants to find duplicates, near-duplicate questions, repeated or recurring wrong beliefs (misconceptions), template-shaped answers or other patterns across the study vault (../claude-exam-questions), wants to know what sets sibling questions apart or how to learn from the repeats, wants to know how near or far apart hubs, questions or capability-map domains are, wants links to deleted questions cleaned after a prune, or after new questions were ingested and grouped into problem hubs. Clusters misconceptions, wrong options, answers and cases with the claude-exam-vault MCP server (groups, similar, distances), relinks or drops dead links to deleted questions, writes the "What sets each one apart" block on problem hubs, synthesis pages for belief families and the near-duplicate list, then pushes the pass into the database. Flags duplicates only; never edits or removes questions. For grouping the questions by problem itself, use problem-linker.
---

# Duplicate patterns

A bank repeats itself in useful ways: the same wrong belief under several questions, sibling
questions with the same kind of fix, and now and then two questions that are nearly one. This pass
finds the repeats and turns them into study material by **bringing out what is unique** in each
sibling. It runs after `problem-linker` (which owns the grouping and the hubs) in the study vault
(`../claude-exam-questions`, layout in its `CLAUDE.md`).

**Flag, never fix.** The question bank, `raw/`, the question notes and the generated regions are not
edited, and no question is deleted or held by this skill. Whether to vary or hold a duplicate is the
user's call.

## Before you start

- Every question is in `raw/`, has a note, and is placed in a hub (`problem-linker`).
- `index_status` shows nothing pending. Otherwise run `uv run --extra rag python -m claude_exam.rag index`
  from this repo.
- After questions were deleted (a `--clean` export, `delete_questions.py`), run step 0 **Dead links after a
  prune** first: synthesis and objective pages keep naming the deleted notes, and the belief
  step edits the same pages.
- Read what the last pass left, so you update it instead of writing it again:
  `Wiki/Synthesis/Problems across questions.md` ("Same core, different twist", "Not grouped",
  "Open issues"), the other `Wiki/Synthesis/` pages, the hubs' Synthesis, and the last
  `lint | duplicates and what sets siblings apart` entry in `log.md`.

## Steps

### 0. Dead links after a prune (only after questions were deleted)

Questions deleted from the bank leave links on the pages Claude wrote: objective pages' Synthesis
bullets, `Wiki/Synthesis/` tables, bullets, prose and `sources`, hub synthesis, chapter pages. The
generated regions are rebuilt and need nothing. For each page outside the generated markers:

1. **List them.** A script over `Wiki/**/*.md` and `index.md` that collects every `[[target]]` with
   no note or page of that name (`Questions.base` is a file, not a dead link), by page and line
   shape (table row, bullet, prose, frontmatter).
2. **Recover the deleted notes** from the vault's git history (`git log --diff-filter=D --name-only
   -- Questions/`, then `git show <commit>^:<path>`): their stem, correct answer and wrong options.
3. **Find a successor.** Embed each deleted note's question and answer as a document
   (`OllamaEmbedder.embed_documents`) and compare it with the live question notes' mean vectors
   (`VaultIndex.rows(where_of("question"), vectors=True)`), or `search(mode="vector")` for a few.
   Keep the best live candidates with their scores; read every one above the cutoff.
4. **Relink only when the line's claim holds for the successor**, which is stricter than "same fix":
   - a table row's distractor cell must be an actual wrong option of the successor (check `raw/`,
     `get_raw(ref, ["answers","correct_response"])`); otherwise rewrite the cell or drop the row;
   - an objective-page bullet needs a successor carrying that objective;
   - a bullet or sentence must state a fact the successor's scenario or answer has.
   A successor already named on the same line or row is not added twice.
5. **Drop** every other line, row or source; edit prose by hand so the paragraph still reads. A
   table or list left empty goes with its heading, unless the belief step will refill it.
6. **Check** the scan reports nothing, then `build_wiki.py` (no `ERROR` or `STALE`).

### 1. Cluster four ways

Each run answers a different question. Pass `stats_only=true` first when a threshold gives nothing
or one huge group: the spread differs per `section_kind` and shifts as the bank grows.

| Run | Finds | Reference on 990 questions (2026-12-14) |
| --- | --- | --- |
| `groups(level="chunk", section_kind="misconception", min_notes=2)` | beliefs that recur across questions | pairwise mean 0.479, std 0.073, p95 0.607, p99 0.683; at `threshold=0.70`, 508 groups, the largest 53. A family that big shares phrasing ("X reliably makes Y"), not one belief: read members, and keep families of 5+ notes |
| `groups(level="chunk", wrong_only=true, threshold=0.78, min_notes=2)` | wrong options shared almost word for word | p99 0.689; 149 groups at 0.78 |
| `groups(level="chunk", section_kind="answer", min_notes=2)` | correct answers with the same fix or template | p99 0.688; 181 groups at 0.78 |
| `groups(level="chunk", section_kind="case", kind="question")` | scenarios that read alike, without the answers | p99 0.717; 167 groups at 0.80 |

**Near-duplicate pairs.** Clustering one kind misses pairs that differ in one of them, so compare each pair of
questions on two per-note means at once: the case chunks and the answer chunks (`VaultIndex.rows(vectors=True)`,
mean per note, cosine). A pair is a near-duplicate when both are ≥ 0.82, or one is ≥ 0.88 and the other ≥ 0.78.
On 990 questions that gave 172 pairs (154 within one hub, 18 across hubs); the closest (both ≥ 0.88) go in
"Problems across questions", every cross-hub pair is read for a move (one moved in 2026-12-14).

**Belief families onto synthesis pages.** Page-first, not family-first: for each synthesis page take the
misconception chunks of the questions it links, and score every misconception chunk no page links by the mean
of its 3 nearest among them; keep ≥ 0.79 (2026-12-14: about 230 chunks), read each and route it to the page
whose thesis refutes it (the nearest page is often wrong: a caching belief lands on a context page). Append a
dated `## More wrong answers (<date>)` section of `- [[Title]]: (option) belief.` lines and add the links to
`sources`. A new page only for a coherent leftover of 5+ questions that no thesis covers.

`similar(<note>, kind="question")` and `similar(<note>, wrong_only=true)` check one pair or place one
new question. Read members before judging them:
`get_note(ref, sections=["Question","Answer","Why not the others"])`. A score alone decides nothing.

### 1b. Distances between groups

`distances` (MCP tool; CLI `uv run --extra rag python -m claude_exam.rag distances --by ... [--json]`)
says how near the groups the vault already has are, each member compared with its own group **left
out**. Run it after the clustering:

| Run | Use it for |
| --- | --- |
| `distances(by="problem", section_kind="case")` and `section_kind="answer"` | hubs by the problem posed and by the fix: `misfits` (a question nearer another hub than its own), `pairs` (hubs so close they need a contrast line or a merge), `placements` (where the UNGROUPED notes would go) |
| `distances(by="problem", section_kind="misconception")` | hubs that share wrong beliefs: candidates for one belief-family page (step 4), not for a merge |
| `distances(by="domain")`, `by="capability"` | capability-map placement: where each UNMAPPED hub would go, and placed hubs nearer another domain |
| `distances(by="category")`, `by="objective"` | folders and objectives that overlap; report only (both come from the database) |

Reference on 990 questions (2026-12-14), case chunks by problem: members score a median 0.79 against
their own hub (`own_p10` 0.70), hub centroids a mean 0.72 against each other (p95 0.83); 308 of 980
are nominal misfits, nearly all by a margin under 0.05. By domain, hub-to-domain scores sit around
0.85-0.93 and domain pairs at 0.84-0.93.

Read before acting:
- **Margins.** Look at the largest margins first (about 0.08 and up); a small margin says the hubs
  are neighbours, not that the question is misplaced. Read the question with
  `get_note(ref, sections=["Question","Answer"])` against both hubs' summaries.
- **Size bias.** A big group's centroid is smoother and pulls everything; a small group's left-out
  centroid is noisy. A two-member hub's misfit is often just its other member being different.
- **`no_close_group`.** The best score is below the members' usual own-group score: the right group
  may not exist (a domain the map lacks). Do not place such a hub in the nearest wrong one; propose a
  new group or leave it for the user.
- **Acting.** A move, merge or split goes through `Wiki/problems.json` under problem-linker's rules
  (keys kept, a renamed hub keeps its key) and then `build_wiki.py`. Domain and capability placement
  is the capability map's iteration: record the suggestions (scores and flags) under its Open issues
  unless the user asked for the map to be changed. Close pairs that stay apart get a sentence in
  both hubs' synthesis on what separates them.
- Write the runs, the thresholds and what was moved into the `log.md` entry (step 6).

### 2. Sort each finding

- **Near-duplicate**: two questions with the same chapter, objective **and** fix, similarity about
  0.78 or higher, whose scenarios differ in no fact that changes the answer. They teach little beyond
  each other. Record them (step 5).
- **Siblings**: same fix or hub, but one scenario fact differs. These are the useful repeats (step 3).
- **Shared distractors**: close wrong options with different correct answers (a path-scoped rule
  question and a team CLAUDE.md question reject the same placements). Not a duplicate; it belongs to
  a belief family (step 4).
- **Template-shaped correct answers**: an answer recognisable without reading the scenario
  ("Create a rule file in .claude/rules/ with paths…"). Note it in "Same core, different twist".

### 3. What sets each one apart

Every problem hub with **three or more** questions ends its `## Synthesis` with this block (also a
hub that an ingest just grew to three, and an existing block that gained a member):

```markdown
### What sets each one apart
The decisive fact is **<what to look at in this hub>**:
- [[Question note]]: <the scenario fact that decides it, and how it differs from its sibling>. → <the fix>.

Order of checks: <the questions to ask, in order>.
```

One bullet per member, **in teaching order**: the basic case first, then the cases that add one
twist each, edge cases and near-duplicates last. The order is data, not style: the push stores the
hub's questions in the order this list links them (`qlib.pages.teaching_order`; members it does not link
follow in `problems.json` order), and the game's route round (`walk: "route"`) and the story spec
walk each hub in that order. When an ingest adds a member, put its bullet where a learner should
meet it, not at the end. The bullet names the fact in the scenario, not a paraphrase of the answer.
`Wiki/Problems/A subagent knows only what it is given.md` is a good model. Write below the generated
markers; link only the hub's question notes, and name everything else in plain text. For two members
that are near-duplicates, say so instead of inventing a difference.

### 4. Belief families

Map each recurring misconception family to the `Wiki/Synthesis/` page that explains it.
- A belief with a page: add the new questions to it and to its `sources`.
- Several wrong answers (about five or more) across questions with no page: write one, named for the
  distinction (`Forcing a call is not getting it right`, `What a session carries`). A table works
  best: need or mechanism, what it really guarantees or the correct choice, what the distractor
  claims, the question notes. Then what the correct answers do instead, and a one-line test.
- A narrower family may be a section or table in an existing page (the PreToolUse / PostToolUse table
  in `Prompts suggest, mechanisms enforce`).
- Frontmatter: `type: synthesis`, `summary`, `sources`, `updated`. A page title must not match a
  question note or another wiki page.
- Questions `build_wiki.py` prints as `UNGROUPED` should get a home on a synthesis page where one fits.

### 5. Update the overview

In `Wiki/Synthesis/Problems across questions.md`:
- **Same core, different twist**: the template-shaped answers, and each belief family's page with the
  number of wrong answers it covers.
- **Open issues**: the near-duplicate pairs, one line each, with chapter, what they share, and any
  difference. Drop pairs that no longer hold. Add the page's new `updated` date.

### 6. Close the pass

From this repo:
1. `python -I scripts/build_wiki.py --dry-run`, then without `--dry-run`. No `ERROR` or `STALE`.
2. Append `## [YYYY-MM-DD] lint | duplicates and what sets siblings apart` to the vault's `log.md`:
   the runs and thresholds, the distances runs and what they moved, the dead links relinked and
   dropped, the hubs given a block, the pages written, the near-duplicates found.
3. `uv run --extra rag python -m claude_exam.rag index`.
4. `uv run python scripts/push_findings.py --dry-run`; read the diff; then run it without the flag,
   and `uv run python scripts/export_raw.py`.

Inside the vault's **Ingest** workflow, stop after step 3: that workflow's own last step pushes.

The push stores the hubs' synthesis (so the contrast blocks survive a rebuilt vault), the problems,
titles and tags. **`Wiki/Synthesis/` pages are not pushed**: they exist only in the vault.

## What to tell the user

The near-duplicate pairs (and that they are only flagged), the belief families and the pages added or
changed, the hubs that got or updated a contrast block, what the distances moved or suggest (with
the `no_close_group` hubs), the dead links relinked and dropped, and what the push changed.
