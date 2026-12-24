"""MongoDB access for `/v2/game`: the composed `game_question` documents (`compose.py`).

A `game_question` document:

    {
      "question_id": str,                     # the examination _id as a string (unique)
      "held": bool,                           # held for manual processing: not served
      "section", "assessment_type", "scenario", "stage": str,
      "kind": str,                            # the exam (`kinds.py`); absent on older
                                              # documents: "architect"
      "order": int,                           # position inside the chapter's stage
      "objectives": [str], "difficulty": int,
      "count": int,                           # number of answers
      "public": GameCard,                     # sent before answering
      "key": GameCardKey,                     # kept in the round entry until answered
      "text_hash", "input_key": str, "updated_at": datetime,
    }

Rounds are the same `game_rounds` documents as v1 (`RoundRepository`); their entries hold
`correct`, `count`, the `key` and the `text_hash` the key belongs to (see
`repository.py`).
"""

import asyncio
from collections.abc import Callable
from typing import NamedTuple

from pymongo.asynchronous.collection import AsyncCollection

from claude_exam.api.catalogs.kinds import DEFAULT_KIND, KINDS
from claude_exam.api.catalogs.scenarios import BY_KEY, STAGE_KEYS
from claude_exam.api.content.records import ICA_ORDER
from claude_exam.api.game.domain import ASSESSMENT_ANY
from claude_exam.api.game.filters import RoundFilters
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS, MULTI_SELECT, game_max_answers
from claude_exam.knowledge.tiers import tier_of

# What every read of a card asks for, by id too: not held. How many answers it may have
# depends on the client (`served_query`'s `max_answers`).
SERVED: dict = {"held": False}


class Scope(NamedTuple):
    """Which served questions a client may get: the `assessment_type` it asks for, the
    exam (`kind`, "" for every exam) and how many answer cards it lays out."""

    assessment_type: str = ""
    kind: str = ""
    max_answers: int = GAME_MAX_ANSWERS
    # Question ids left out (a player's learned questions, for "new only" counts).
    exclude: tuple[str, ...] = ()


def kind_query(kind: str) -> object:
    """The `kind` match for one exam. A document composed before `kind` was stored is an
    architect question (`kinds.DEFAULT_KIND`), so that exam also takes a missing field."""
    if kind == DEFAULT_KIND:
        return {"$in": [kind, None]}
    return kind


def served_query(assessment_type: str = "", kind: str = "", max_answers: int = GAME_MAX_ANSWERS) -> dict:
    """The served documents a request may get.

    - Multi-select questions are opt-in: they are left out unless `assessment_type` asks
      for them, so a client without the discovery play (`GameCard.pick_count` > 1) never
      meets one by chance. `ASSESSMENT_ANY` ("any") serves single and multi-select mixed.
    - `kind` keeps one exam (`kinds.py`); empty (and an unknown one: no such exam) as
      before, every exam.
    - At most `max_answers` answers (`domain.game_max_answers`; 4 for a client that
      doesn't say), since the client has a card for each.

    That covers rounds, batches, browsing, the game search and the counts; a question
    added by its id (adding to a round) is checked against the round's `max_answers`
    only."""
    query = {**SERVED, "count": {"$lte": game_max_answers(max_answers)}}
    if kind in KINDS:
        query["kind"] = kind_query(kind)
    if assessment_type == ASSESSMENT_ANY:
        return query
    query["assessment_type"] = assessment_type if assessment_type else {"$ne": MULTI_SELECT}
    return query


def scope_query(scope: Scope) -> dict:
    query = served_query(scope.assessment_type, scope.kind, scope.max_answers)
    if scope.exclude:
        query["question_id"] = {"$nin": list(scope.exclude)}
    return query


# What a card query never needs to read back.
_NO_KEY = {"key": 0}


def _position(keys: tuple[str, ...], key: object) -> int:
    return keys.index(key) if key in keys else len(keys)


def story_order(doc: dict, tiers: dict[str, int] | None = None) -> tuple:
    """Where a document stands in the story: chapter, stage, then the hand-placed (seed)
    ones in their `order`, then the model-placed ones (`order` `ICA_ORDER` plus the
    difficulty) by the learning tier of their main objective (`knowledge/tiers.py`;
    0 without `tiers`) and `order`, then question id so the order is stable."""
    order = doc.get("order") or 0
    placed = order >= ICA_ORDER
    return (
        _position(tuple(BY_KEY), doc.get("scenario")),
        _position(STAGE_KEYS, doc.get("stage")),
        placed,
        tier_of(doc.get("objectives"), tiers or {}) if placed else 0,
        order,
        str(doc.get("question_id")),
    )


def card_query(filters: RoundFilters, exclude: list[str] = ()) -> dict:
    """The served documents a round's filters allow (empty strings mean "any"; `ids`, when
    present, is the only question ids allowed), leaving out the question ids in `exclude`.
    An `empty` round's filters allow none: its questions are only the ones added."""
    query = served_query(
        filters.get("assessment_type") or "",
        filters.get("kind") or "",
        filters.get("max_answers") or GAME_MAX_ANSWERS,
    )
    for field in ("section", "scenario", "stage"):
        if filters.get(field):
            query[field] = filters[field]
    if filters.get("objective"):
        query["objectives"] = filters["objective"]
    ids: dict = {}
    # A problem or tag round stores the question ids it resolved to (`RoundService`).
    if filters.get("empty"):
        ids["$in"] = []
    elif filters.get("ids") is not None:
        ids["$in"] = list(filters["ids"])
    if exclude:
        ids["$nin"] = list(exclude)
    if ids:
        query["question_id"] = ids
    return query


class CardRepository:
    """Reads `game_question` (the pipeline writes it: `pipeline.records.GameQuestionRepository`)."""

    def __init__(self, cards: AsyncCollection) -> None:
        self.cards = cards

    async def _fetch(self, query: dict, size: int, shuffle: bool, key: bool) -> list[dict]:
        pipeline: list[dict] = [{"$match": query}]
        if shuffle:
            pipeline.append({"$sample": {"size": size}})
        else:
            pipeline += [{"$sort": {"question_id": 1}}, {"$limit": size}]
        if not key:
            pipeline.append({"$project": _NO_KEY})
        cursor = await self.cards.aggregate(pipeline)
        return await cursor.to_list()

    async def sample(self, query: dict, size: int) -> list[dict]:
        """Up to `size` random documents, with their keys (for a round)."""
        return await self._fetch(query, size, shuffle=True, key=True)

    async def in_story_order(
        self,
        query: dict,
        tiers: dict[str, int] | None = None,
        key: Callable[[dict], tuple] | None = None,
    ) -> list[dict]:
        """Every matching document in story order (a story round's pool is one chapter or
        stage), learning tiers first inside a stage (`story_order`), or by `key` (a route
        walk) when given."""
        docs = await self.cards.find(query).to_list()
        return sorted(docs, key=key or (lambda d: story_order(d, tiers)))

    async def browse(self, query: dict, size: int, shuffle: bool) -> tuple[list[dict], int]:
        """Up to `size` documents without their keys, and how many match in all."""
        return await asyncio.gather(
            self._fetch(query, size, shuffle, key=False), self.cards.count_documents(query)
        )

    async def count(self, query: dict) -> int:
        return await self.cards.count_documents(query)

    async def get(self, question_id: str, max_answers: int = GAME_MAX_ANSWERS) -> dict | None:
        """A served document with at most `max_answers` answers (any exam, any assessment)."""
        query = {"question_id": question_id, **served_query(ASSESSMENT_ANY, "", max_answers)}
        return await self.cards.find_one(query)

    async def get_many(self, question_ids: list[str]) -> dict[str, dict]:
        """Documents by question id, served or not; the caller decides what to show."""
        if not question_ids:
            return {}
        cursor = self.cards.find({"question_id": {"$in": list(question_ids)}}, _NO_KEY)
        return {d["question_id"]: d for d in await cursor.to_list()}

    async def with_keys(self, question_ids: list[str]) -> dict[str, dict]:
        """Whole documents by question id, served or not, with their answer key: for the
        study routes, never for a game response."""
        if not question_ids:
            return {}
        cursor = self.cards.find({"question_id": {"$in": list(question_ids)}})
        return {d["question_id"]: d for d in await cursor.to_list()}

    async def texts(self, question_ids: list[str]) -> dict[str, str]:
        """Each existing document's `text_hash` ("" without one), served or not."""
        if not question_ids:
            return {}
        cursor = self.cards.find(
            {"question_id": {"$in": list(question_ids)}}, {"_id": 0, "question_id": 1, "text_hash": 1}
        )
        return {str(d["question_id"]): d.get("text_hash") or "" for d in await cursor.to_list()}

    async def highlights(self, question_id: str) -> dict | None:
        """A document's `text_hash`, keywords (`key.highlights`) and `public` (what the
        keywords a player may see before answering are checked against), served or not."""
        return await self.cards.find_one(
            {"question_id": question_id},
            {"_id": 0, "text_hash": 1, "key.highlights": 1, "public": 1},
        )

    async def is_held(self, question_id: str) -> bool:
        """True for a document that exists and is held."""
        query = {"question_id": question_id, "held": True}
        return await self.cards.find_one(query, {"_id": 1}) is not None

    async def served_ids(self, scope: Scope = Scope()) -> list[str]:
        """The question ids `scope` allows."""
        return [str(i) for i in await self.cards.distinct("question_id", scope_query(scope))]

    async def sections(self, scope: Scope = Scope()) -> list[str]:
        return await self.cards.distinct("section", scope_query(scope))

    async def summaries(self, scope: Scope = Scope()) -> list[dict]:
        """The filter fields of every document `scope` allows (for the objective and story
        counts)."""
        cursor = self.cards.find(
            scope_query(scope),
            {"question_id": 1, "objectives": 1, "scenario": 1, "stage": 1},
        )
        return await cursor.to_list()
