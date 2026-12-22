"""What the game may see of the vault's findings (`findings/`): each question's problems and
tags, and the questions under a problem or a tag.

Only a whitelist leaves this module: a problem's `key`, `title`, `order` and `colour`,
and a question's `tags`. A problem's `summary`, `synthesis` and `see` pages and a question's vault
`title` name the fix, and the game sends everything it gets before the answer.

The `pattern/*` tags (`scripts/classify_patterns.py`) were chosen by a model that saw the
key, but they name the question's shape, not its fix ("near-twin": a wrong option nearly
copies a correct one). By the user's decision the card shows them before answering, as the
player's context (like the Reveal): `enrich` moves them out of `tags` into `patterns`, with
the title, icon and generic summary of `pattern_catalog.py`. The classifier ledger's
per-question `options` (wrong letters) and `why` are key and never reach this module.
`patterns` also gives them to the round entry, and the scored answer result repeats them.

The one exception is the capability map (`load_map`, served by `/v2/game/capability-map`),
which the game shows outside play: it places each problem under the capability that fixes it
and names its principles (the problem's `see` pages, `FindingsIndex.see`), by the user's
decision. A problem's `summary`, `synthesis` and question ids never leave, not even there.

The learning tiers (`knowledge/tiers.py`, from the reviewed objective `REQUIRES`
relations) order a story round's questions (`card_repository.story_order`); no relation
or tier is sent with a card. The chapter routes (`/v2/game/routes/{chapter}`,
`knowledge/routes.py`) are the second exception, shown outside play like the map: they
send the reviewed hub relations between a chapter's stations with their `why`, and each
station's tier.
"""

from dataclasses import dataclass, field

from claude_exam.api.findings.repository import (
    CampaignRepository,
    ThemeRepository,
    CapabilityMapRepository,
    KnowledgeRelationRepository,
    ProblemColourRepository,
    ProblemRepository,
    QuestionFindingsRepository,
)
from claude_exam.api.pattern_catalog import (
    BY_KEY,
    is_pattern,
    key_of,
    sort_key,
    title_of,
)
from claude_exam.api.schemas.game import GameCard, GamePattern, GameProblemRef
from claude_exam.knowledge.tiers import objective_tiers


def game_pattern(tag: str) -> GamePattern:
    """A `pattern/*` tag as the card shows it (an unknown one: a title from its key)."""
    key = key_of(tag)
    known = BY_KEY.get(key)
    return GamePattern(
        key=key,
        title=title_of(key),
        icon=known.icon if known else "",
        summary=known.summary if known else "",
    )


@dataclass
class FindingsIndex:
    """One read of the findings, enough for a request."""

    problems: list[GameProblemRef] = field(default_factory=list)
    question_ids: dict[str, list[str]] = field(default_factory=dict)  # problem key -> ids
    by_question: dict[str, list[GameProblemRef]] = field(default_factory=dict)
    tags: dict[str, list[str]] = field(default_factory=dict)  # question id -> tags
    # problem key -> its `see` pages (principles); only the capability map serves them
    see: dict[str, list[str]] = field(default_factory=dict)
    # objective key -> learning tier (reviewed `REQUIRES` only); orders story rounds
    tiers: dict[str, int] = field(default_factory=dict)
    # the stored relations document (`knowledge_relations`), None before a push; only
    # its reviewed hub relations reach the game, in the chapter routes
    relations: dict | None = None

    def enrich(self, card: GameCard) -> GameCard:
        problems = self.by_question.get(card.id, [])
        tags = [t for t in self.tags.get(card.id, []) if not is_pattern(t)]
        patterns = [game_pattern(t) for t in self.patterns(card.id)]
        if not problems and not tags and not patterns:
            return card
        return card.model_copy(
            update={"problems": list(problems), "tags": tags, "patterns": patterns}
        )

    def patterns(self, question_id: str) -> list[str]:
        """The question's `pattern/*` tags, once each, in the catalog's display order."""
        found = {t for t in self.tags.get(question_id, []) if is_pattern(t) and key_of(t)}
        return sorted(found, key=sort_key)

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
        relations: KnowledgeRelationRepository | None = None,
        campaigns: CampaignRepository | None = None,
        theme: ThemeRepository | None = None,
    ) -> None:
        self.problems = problems
        self.findings = findings
        self.colours = colours
        self.capability_map = capability_map
        self.relations = relations
        self.campaigns = campaigns
        self.theme = theme

    async def load_theme(self) -> dict | None:
        """The theme the game shows (`ThemeRepository`), None for the built-in one."""
        return await self.theme.get() if self.theme is not None else None

    async def load_campaign(self, domain: str, kind: str) -> dict | None:
        """The approved campaign of a map domain in one exam (`CampaignRepository`), None
        without one. It holds after-answer texts: `card_service.campaign_view` decides
        what a round may see of it."""
        return await self.campaigns.get(domain, kind) if self.campaigns is not None else None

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
        if self.relations is not None:
            index.relations = await self.relations.get()
            index.tiers = objective_tiers(index.relations)
        return index
