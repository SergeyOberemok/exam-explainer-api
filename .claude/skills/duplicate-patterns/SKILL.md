---
name: duplicate-patterns
description: Use when the user wants to find duplicates, near-duplicate questions, repeated or recurring wrong beliefs (misconceptions), template-shaped answers or other patterns across the study vault (../claude-exam-questions), wants to know what sets sibling questions apart or how to learn from the repeats, or after new questions were ingested and grouped into problem hubs. Clusters misconceptions, wrong options, answers and cases with the claude-exam-vault MCP server (groups, similar), writes the "What sets each one apart" block on problem hubs, synthesis pages for belief families and the near-duplicate list, then pushes the pass into the database. Flags duplicates only; never edits or removes questions. For grouping the questions by problem itself, use problem-linker.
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
- Read what the last pass left, so you update it instead of writing it again:
  `Wiki/Synthesis/Problems across questions.md` ("Same core, different twist", "Not grouped",
  "Open issues"), the other `Wiki/Synthesis/` pages, the hubs' Synthesis, and the last
  `lint | duplicates and what sets siblings apart` entry in `log.md`.

## Steps

### 1. Cluster four ways

Each run answers a different question. Pass `stats_only=true` first when a threshold gives nothing
or one huge group: the spread differs per `section_kind` and shifts as the bank grows.

| Run | Finds | Reference on 60 questions (2026-12-03) |
| --- | --- | --- |
| `groups(level="chunk", section_kind="misconception", min_notes=2)` | beliefs that recur across questions | 31 families, mostly cohesion 0.63-0.70: related, not identical |
| `groups(level="chunk", wrong_only=true, threshold=0.78, min_notes=2)` | wrong options shared almost word for word | 3 groups |
| `groups(level="chunk", section_kind="answer", min_notes=2)` | correct answers with the same fix or template | 19 groups; those from about 0.77 up were templates or near-duplicates |
| `groups(level="chunk", section_kind="case", kind="question")` | scenarios that read alike, without the answers | 17 groups over 48 questions |

`similar(<note>, kind="question")` and `similar(<note>, wrong_only=true)` check one pair or place one
new question. Read members before judging them:
`get_note(ref, sections=["Question","Answer","Why not the others"])`. A score alone decides nothing.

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

One bullet per member. The bullet names the fact in the scenario, not a paraphrase of the answer.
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
   the runs and thresholds, the hubs given a block, the pages written, the near-duplicates found.
3. `uv run --extra rag python -m claude_exam.rag index`.
4. `uv run python scripts/push_findings.py --dry-run`; read the diff; then run it without the flag,
   and `uv run python scripts/export_raw.py`.

Inside the vault's **Ingest** workflow, stop after step 3: that workflow's own last step pushes.

The push stores the hubs' synthesis (so the contrast blocks survive a rebuilt vault), the problems,
titles and tags. **`Wiki/Synthesis/` pages are not pushed**: they exist only in the vault.

## What to tell the user

The near-duplicate pairs (and that they are only flagged), the belief families and the pages added or
changed, the hubs that got or updated a contrast block, and what the push changed.
