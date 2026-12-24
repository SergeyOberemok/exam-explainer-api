"""A composed document as a card and as a round entry, and what the services read together.

The `public` part of a `game_question` document is sent; its `key` goes into the round entry
and comes back, for the answer given, in the answer result (`results.py`)."""

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.game.card_findings import CardFindings, FindingsIndex
from claude_exam.api.game.card_repository import CardRepository
from claude_exam.api.game.filters import RoundFilters
from claude_exam.api.game.learned_repository import LearnedRepository
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.schemas import (
    GameCard,
    GameCardKey,
    GameGuide,
    GamePart,
)
from claude_exam.api.questions.repository import QuestionRepository


def card_of(doc: dict) -> GameCard:
    """The public card, with the exam the document is filed under (`kind`, which a card
    composed before the field existed lacks until `indexes.ensure_game_kinds` runs)."""
    return GameCard.model_validate({**doc["public"], "kind": kind_of(doc)})


def card_entry(doc: dict, patterns: list[str] | None = None) -> dict:
    """What a round keeps for one question: the fields the round rules read (`correct`,
    `correct_indices`, `count`), the answer key (with the question's `pattern/*` tags,
    `FindingsIndex.patterns`), and the hash of the text and answers the key belongs to."""
    key = GameCardKey.model_validate(doc["key"])
    if patterns:
        key = key.model_copy(update={"patterns": list(patterns)})
    return {
        "correct": key.correct,
        "correct_indices": key.correct_indices or [key.correct],
        "count": doc["count"],
        "key": key.model_dump(),
        "text_hash": doc.get("text_hash") or "",
    }


# Briefing parts whose content a plain explainer's cause, fact and analogy took over.
REPLACED_ROLES = ("background", "analogy")
# The parts its analogy stands before (`compose.BRIEFING_ORDER`).
AFTER_ANALOGY = ("goal",)


def told_by_guide(filters: RoundFilters | dict | None, key: GameCardKey) -> bool:
    """Whether the round's guide says what the background and the analogy of the briefing
    say, so neither they nor the analogy's payoff are shown (the guide's own analogy has
    none)."""
    return bool((filters or {}).get("guide")) and key.explainer.plain


def guided(card: GameCard, filters: RoundFilters, entry: dict) -> GameCard:
    """`card` with its guide when the round asked for guides (`filters.guide`), from the
    key the round holds, so it fits the explainer that comes with the scored answer. Only
    the fields `GameGuide` has are taken: no result, trap or rule can come along. A plain
    explainer replaces the background of the briefing, and its analogy with its own."""
    if not filters.get("guide"):
        return card
    key = GameCardKey.model_validate(entry["key"])
    explainer = key.explainer
    guide = GameGuide(**{name: getattr(explainer, name) for name in GameGuide.model_fields})
    update: dict = {"guide": guide}
    if told_by_guide(filters, key):
        parts = [p for p in card.briefing if p.role not in REPLACED_ROLES]
        if explainer.analogy:
            place = next((i for i, p in enumerate(parts) if p.role in AFTER_ANALOGY), len(parts))
            parts.insert(place, GamePart(role="analogy", text=explainer.analogy))
        update["briefing"] = parts
    return card.model_copy(update=update)


def same_text(entry: dict, doc: dict) -> bool:
    """False when the question's text or answers changed since it entered the round, so
    its card no longer fits the round's key. Unknown (no hash on either side) is True."""
    then, now = entry.get("text_hash"), doc.get("text_hash")
    return not then or not now or then == now


def showable(question_ids: list[str], entries: dict, stored: dict) -> list[str]:
    """The ids of a round's questions whose card can be shown again: still there, not
    held since, and not edited since it entered the round."""
    return [
        i
        for i in question_ids
        if i in stored and i in entries and not stored[i].get("held") and same_text(entries[i], stored[i])
    ]


class GameData:
    """The repositories the game's services read, and what they all need from them.
    `questions` (the bank) is only asked whether a question exists, so adding an unknown
    one is a 404 and an unserved one a 422. `learned` keeps what each player has learned
    (`learned_repository.py`); without it nothing is marked or left out."""

    def __init__(
        self,
        cards: CardRepository,
        rounds: RoundRepository,
        questions: QuestionRepository | None = None,
        findings: CardFindings | None = None,
        learned: LearnedRepository | None = None,
    ) -> None:
        self.cards = cards
        self.rounds = rounds
        self.questions = questions
        self.findings = findings
        self.learned = learned

    async def index(self) -> FindingsIndex:
        """The vault's problems, tags and tiers (empty without findings)."""
        return await self.findings.load() if self.findings is not None else FindingsIndex()

    async def capability_map(self) -> dict | None:
        """The stored capability map (`map_placement` reads it)."""
        return await self.findings.load_map() if self.findings is not None else None

    async def show(self, docs: list[dict]) -> list[GameCard]:
        """The public cards of `docs`, with the problems and tags the vault gives them."""
        index = await self.index()
        return [index.enrich(card_of(d)) for d in docs]
