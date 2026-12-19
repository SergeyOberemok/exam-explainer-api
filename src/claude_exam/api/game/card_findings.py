"""What the game may see of the vault's findings (`findings/`): each question's problems and
tags, and the questions under a problem or a tag.

Only a whitelist leaves this module: a problem's `key`, `title`, `order` and `colour`,
and a question's `tags`. A problem's `summary`, `synthesis` and `see` pages and a question's vault
`title` name the fix, and the game sends everything it gets before the answer.

The `pattern/*` tags (`scripts/classify_patterns.py`) were chosen by a model that saw the
key ("near-twin" says a wrong option nearly copies a correct one), so they never go on a
card: `patterns` gives them to the round entry, and the answer result sends them once the
question is scored. A round the player asks for by such a tag (`tag` filter) does tell its
questions' shape, by the player's own choice, like the Reveal; `GET /v2/game/tags` counts
them, which says nothing about any one question.

The one exception is the capability map (`load_map`, served by `/v2/game/capability-map`),
which the game shows outside play: it places each problem under the capability that fixes it
and names its principles (the problem's `see` pages, `FindingsIndex.see`), by the user's
decision. A problem's `summary`, `synthesis` and question ids never leave, not even there.
"""

from dataclasses import dataclass, field

from claude_exam.api.findings.repository import (
    CapabilityMapRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.schemas.game import GameCard, GameProblemRef

PATTERN_PREFIX = "pattern/"


def is_pattern(tag: str) -> bool:
    return tag.startswith(PATTERN_PREFIX)


@dataclass
class FindingsIndex:
    """One read of the findings, enough for a request."""

    problems: list[GameProblemRef] = field(default_factory=list)
    question_ids: dict[str, list[str]] = field(default_factory=dict)  # problem key -> ids
    by_question: dict[str, list[GameProblemRef]] = field(default_factory=dict)
    tags: dict[str, list[str]] = field(default_factory=dict)  # question id -> tags
    # problem key -> its `see` pages (principles); only the capability map serves them
    see: dict[str, list[str]] = field(default_factory=dict)

    def enrich(self, card: GameCard) -> GameCard:
        problems = self.by_question.get(card.id, [])
        tags = [t for t in self.tags.get(card.id, []) if not is_pattern(t)]
        if not problems and not tags:
            return card
        return card.model_copy(update={"problems": list(problems), "tags": list(tags)})

    def patterns(self, question_id: str) -> list[str]:
        """The question's `pattern/*` tags: part of the key, never on the card."""
        return [t for t in self.tags.get(question_id, []) if is_pattern(t)]

    def ids_for_problem(self, key: str) -> list[str] | None:
        """The question ids under a problem; None for an unknown key."""
        return self.question_ids.get(key)

    def ids_for_tag(self, tag: str) -> list[str]:
        return sorted(q for q, tags in self.tags.items() if tag in tags)


class CardFindings:
    """Reads the findings through their repositories (the only code touching them)."""

    def __init__(
        self,
        problems: ProblemRepository | None,
        findings: QuestionFindingsRepository | None,
        colours: ProblemColourRepository | None = None,
        capability_map: CapabilityMapRepository | None = None,
    ) -> None:
        self.problems = problems
        self.findings = findings
        self.colours = colours
        self.capability_map = capability_map

    async def load_map(self) -> dict | None:
        """The stored capability map (`CapabilityMapRepository`), None without one."""
        return await self.capability_map.get() if self.capability_map is not None else None

    async def load(self) -> FindingsIndex:
        index = FindingsIndex()
        if self.problems is not None:
            colours = await self.colours.all() if self.colours is not None else {}
            for doc in await self.problems.all():
                key, title = doc.get("key"), doc.get("title")
                if not isinstance(key, str) or not key or not isinstance(title, str) or not title:
                    continue
                ref = GameProblemRef(
                    key=key, title=title, order=int(doc.get("order") or 0), colour=colours.get(key, -1)
                )
                ids = [q for q in doc.get("question_ids") or [] if isinstance(q, str)]
                index.problems.append(ref)
                index.question_ids[key] = ids
                index.see[key] = [s for s in doc.get("see") or [] if isinstance(s, str) and s]
                for qid in ids:
                    index.by_question.setdefault(qid, []).append(ref)
        if self.findings is not None:
            for qid, record in (await self.findings.all()).items():
                tags = [t for t in record.get("tags") or [] if isinstance(t, str) and t]
                if tags:
                    index.tags[qid] = tags
        return index
