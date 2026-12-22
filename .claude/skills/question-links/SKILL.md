---
name: question-links
description: >-
  Use when a section of the question bank (a capability-map domain) has to be connected question to question, so a player can move between related questions after answering. Typical triggers: "connect the questions of <domain>", "make a campaign for <domain>", new questions were added to a domain that has a campaign, or a question of a campaign was edited. It runs ICA over the section: cases (inputs and outputs), links, audit, gaps, main path, campaign texts, and loads the approved result. Not for relations between problem hubs or objectives (relation-linker).
---

# Question links and campaigns

Background and every rule: `.claude/rules/knowledge-graph.md`, **Question links**. The method is the same for every section. If a result is weak, fix the prompt or the gate, not the single record.

Before any ICA run check `/ica/health` and do the `--dry-run`. Ollama must run (embeddings). Everything below is safe to run again: only what is missing or changed is asked.

The commands work on the developer questions; for the architect ones add `--kind architect` to every `write_cases.py`, `link_questions.py` and `draft_campaign.py` call. Domains can run side by side, except where they write one file: the embeddings (warm them first, one domain after another: `link_questions.py --dry-run --limit 1`) and `--finish` (the theme). A campaign's title must differ from every other's (its vault page is named by it; `load_campaign.py` refuses a repeat). Any unapproved text blocks the load of all campaigns, so load a finished batch before finishing the next.

1. **Cases.** `uv run python scripts/write_cases.py --domain KEY --sample 10 --show`, read them, then without `--sample`. Every question needs one.
2. **Links.** `uv run python scripts/link_questions.py --domain KEY`, then `--audit`, then `--settle`. Repeat while `--check` lists gaps and a round still adds links. Then `--relabel`, `--audit`, `--settle` once: it recovers pairs dropped only for a wrong type. Read the lines it prints. A question still cut off that was not compared with everything: `--rounds 6`. What stays unlinked is listed for the user, never forced.
3. **Acts.** `uv run python scripts/draft_campaign.py --domain KEY --compare` ranks the act orders. A hub whose questions need another's topic comes after it. A hub with only a few questions shares an act with the one it is nearest to: `--acts a,b+c` (also with `--compare`). A domain of one hub is a campaign of one act.
4. **Draft.** The user sets the goal and the meter: `--draft --acts ... --goal "..." --meter "..." --out FILE`. A large section that fails its gate: `--attempts 8`. Read it for titles and lines that name a method before its question is answered. **The user approves the acts and texts.**
5. **Finish.** `--finish FILE` writes the path and doors to `data/campaigns/KEY-KIND.json` and the texts into the built-in theme. Read the lines it prints: none may claim that two unrelated cases are related, or hint at the target's answer. When only links changed in a finished campaign, skip 3 and 4: `--refresh` (with `--out FILE` to review first) keeps the acts and texts. Both end with the `joins`, the lines a player needs who picks only some of the domain's problems (`--joins` alone writes only those).
   Then the short texts for such a pick: `uv run python scripts/write_theme.py --key copperline --campaigns KEY-KIND` (`--attempts 8` when the gate keeps refusing) writes them into the theme as `proposed`. The opening and endings must hold for any pick and name no topic; an act's text for an act played alone (`short.acts`) must point at no other act. **The user approves them** (`short.status`).
6. **Load.** `uv run python scripts/load_campaign.py --dry-run`, then without it. No question may be listed as missing.
7. **Check.** Play a `campaign` round through the API: the order is the file's (also for one or two picked `problems`), every answer but an act's last brings the line to the next question, and no door, outro or ending comes before its answers.

8. **Vault.** `uv run python scripts/export_raw.py`, `python -I scripts/build_wiki.py`, `uv run --extra rag python -m claude_exam.rag index`. The links, reasons and audit are then in the `graph` tool (by question) and on the campaign's wiki page.

To find out why a door is wrong, ask `graph` for the question it leaves from.

To tell the campaigns at another company, see `.claude/rules/story.md`, **Themes**: nothing above is run again. A new campaign needs its texts in every other theme: `scripts/write_theme.py --key THEME`.

After an edit or new questions in a section: steps 1, 2 and 4-6 again. An edited question leaves the campaign until its file is finished again; a new one is played at the end of its hub's act, without doors.
