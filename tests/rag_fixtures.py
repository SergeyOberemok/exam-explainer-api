"""A tiny vault in the layout of `../claude-exam-questions`, and a deterministic embedder,
for the vault index tests."""

import hashlib
import math
import re
from pathlib import Path

QUESTION = """---
id: "{id}"
category: "Claude"
chapter: "[[Know the Legacy]]"
stage: "incident"
order: 1002
objectives:
  - "[[{objective}]]"
difficulty: 2
level: "analyze"
correct: [b]
status: new
tags:
  - claude
---

# {title}

> [!abstract] Scenario: Know the Legacy
> You are building developer productivity tools using the Claude Agent SDK.

> [!quote] {beat}

### Question
{question}

- **a.** {a}
- **b.** {b}

### Answer
> [!success]- Show the answer
> **b.** {b}

##### Explanation
{explanation}

### Why not the others
> [!failure]- a — why not
> {why_a}

> [!success]- b — why correct
> {why_b}

**Misconceptions behind the wrong answers**
- **a**: {misconception} · confused with [[Tool descriptions]]

## Play-through
Chapter [[Know the Legacy]] · stage incident · objectives [[{objective}]]

### Briefing
- *context*: {beat}

**Ask:** What should the team change?

```mermaid
flowchart TD
  n1(["start"]) --> n2{{"What should the team change?"}}
```

### Strategies
> [!failure]- a. {a} (failure)
> - *action*: The team tries a.
>
> **Misconception:** {misconception}

> [!success]- b. {b} (success)
> - *action*: The team tries b.

### Resolution
**Rule:** {rule}

> [!success] Win: It works.

##### References
https://docs.anthropic.com/
"""

SUBAGENT = {
    "id": "aaaaaaaaaaaaaaaaaaaaaaa1",
    "title": "Subagent gets PR specifics through the delegation prompt",
    "objective": "Subagent context",
    "beat": "The review subagent ignores the diff the coordinator already read.",
    "question": "A coordinator delegates a code review to a subagent, which re-reads every file. What is the most effective fix?",
    "a": "Put the PR details into the subagent's description field.",
    "b": "Pass the diff and failing tests in the delegation prompt.",
    "explanation": "A subagent starts with a fresh context: only the delegation prompt crosses the boundary.",
    "why_a": "The description decides when to delegate; it does not carry findings.",
    "why_b": "The delegation prompt is the only channel into the subagent's context.",
    "misconception": "The description field forwards the parent's findings to the subagent.",
    "rule": "A subagent sees only its delegation prompt.",
}

TOKEN = {
    "id": "aaaaaaaaaaaaaaaaaaaaaaa2",
    "title": "Drop GITHUB_TOKEN so Claude's commits trigger CI",
    "objective": "Claude Code in CI",
    "beat": "Claude's pushed commits never start the required checks.",
    "question": "The workflow passes GITHUB_TOKEN to the action and CI never runs on Claude's commits. What change should the team make?",
    "a": "Grant id-token: write so the token can trigger workflow runs.",
    "b": "Remove the github_token input so commits come from the GitHub App identity.",
    "explanation": "GitHub does not trigger workflows on commits made with GITHUB_TOKEN.",
    "why_a": "id-token: write enables OIDC; it does not change what the token triggers.",
    "why_b": "App identity commits trigger workflow runs.",
    "misconception": "Granting id-token: write gives GITHUB_TOKEN the scope to trigger runs.",
    "rule": "The token decides who Claude appears to be.",
}

OBJECTIVE = """---
type: "objective"
key: "agents-subagent-context"
section: "Agentic Architecture & Orchestration"
questions: 1
---

# Subagent context

<!-- generated:start (build_wiki.py rewrites this part; write outside it) -->
**Section:** Agentic Architecture & Orchestration

> Pass a subagent the context it needs explicitly, because it does not inherit the conversation

## Questions (1)

### Easy
- [[Subagent gets PR specifics through the delegation prompt]] · easy · [[Guard the Pipeline]]
<!-- generated:end -->

## Synthesis
- The delegation prompt is the only channel; see [[Subagents start with nothing]].
"""

SYNTHESIS = """---
type: synthesis
summary: "A subagent knows only its delegation prompt."
sources:
  - "[[Subagent context]]"
updated: 2026-12-02
---

# Subagents start with nothing

> A subagent knows only its delegation prompt.

## Going in
Whatever the subagent needs must be written into its delegation prompt ([[Subagent gets PR specifics through the delegation prompt]]).

## Coming back
Results come back structured, with their sources.
"""


def question_note(fields: dict, **changes) -> str:
    return QUESTION.format(**(fields | changes))


def make_vault(root: Path) -> Path:
    files = {
        "Questions/Agents and Workflows/" + SUBAGENT["title"] + ".md": question_note(
            SUBAGENT
        ),
        "Questions/Claude/" + TOKEN["title"] + ".md": question_note(TOKEN),
        "Wiki/Objectives/Subagent context.md": OBJECTIVE,
        "Wiki/Synthesis/Subagents start with nothing.md": SYNTHESIS,
        "index.md": "# Index\n\n## Synthesis (written by Claude)\n- [[Subagents start with nothing]]\n",
        # out of scope
        "log.md": "# Log\n",
        "raw/x.md": "# raw\n",
        "Templates/Question_Template.md": "# template\n",
        ".rag/notes.md": "# hidden\n",
    }
    for relpath, text in files.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class FakeEmbedder:
    """Bag-of-words vectors hashed into `dims` buckets: texts that share words are close,
    and the same text always gets the same vector. Records what it was asked."""

    def __init__(self, model: str = "fake", dims: int = 64) -> None:
        self.model = model
        self.dims = dims
        self.documents: list[str] = []
        self.queries: list[str] = []

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9_]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str, task: str = "") -> list[float]:
        self.queries.append(text)
        return self._vector(text)
