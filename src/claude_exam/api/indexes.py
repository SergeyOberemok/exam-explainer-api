"""Indexes the API relies on, created at startup.

Creating an index that already exists with the same spec is a no-op. An index whose options
changed (e.g. new text weights) makes MongoDB refuse with IndexOptionsConflict /
IndexKeySpecsConflict; that is logged instead of stopping the app, and the old index keeps
serving until it is dropped by hand (`db.examination.dropIndex("examination_text")`) and
the app restarts.
"""

import logging

from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError, OperationFailure

from claude_exam.api.catalogs.kinds import DEFAULT_KIND, kind_of
from claude_exam.api.catalogs.scenarios import text_hash
from claude_exam.api.core import collections
from claude_exam.api.core.clock import utc_now
from claude_exam.api.game.domain import ROUND_TTL_SECONDS
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.api.questions.search import (
    TEXT_INDEX_KEYS,
    TEXT_INDEX_NAME,
    TEXT_INDEX_WEIGHTS,
)

logger = logging.getLogger(__name__)

# Case-insensitive comparison for the unique title indexes.
TITLE_COLLATION = {"locale": "en", "strength": 2}


async def ensure_text_hashes(db: AsyncDatabase) -> int:
    """Give every stored question its `text_hash` (questions imported before the import
    stored one have none), so an import can tell what the bank already holds. Returns
    how many were filled in."""
    questions = QuestionRepository(db[collections.EXAMINATION])
    filled = 0
    async for doc in questions.without_text_hash():
        try:
            await questions.set_text_hash(doc["_id"], text_hash(doc))
        except DuplicateKeyError:
            # The bank already holds this question under another id: leave this copy
            # without a hash (the unique sparse index ignores it) and say so, instead
            # of failing startup.
            logger.warning("question %s duplicates a stored question; text_hash not set", doc["_id"])
            continue
        filled += 1
    if filled:
        logger.info("text_hash added to %d stored questions", filled)
    return filled


async def ensure_kinds(db: AsyncDatabase) -> int:
    """Store `kind` on every question imported before the discriminator existed
    (`kinds.py`): all of them are architect questions, which is also what a missing
    field reads as, so this only makes the stored data say so. Returns how many."""
    filled = await QuestionRepository(db[collections.EXAMINATION]).set_missing_kinds(DEFAULT_KIND)
    if filled:
        logger.info("kind %r added to %d stored questions", DEFAULT_KIND, filled)
    return filled


async def ensure_game_kinds(db: AsyncDatabase) -> int:
    """Store `kind` on every game document composed before compose wrote it, copied from
    its question (`/v2/game` filters by it: `card_repository.served_query`). A document
    whose question is gone, or has no kind, reads as `DEFAULT_KIND`. Returns how many."""
    cards = db[collections.GAME_QUESTION]
    ids = [str(i) for i in await cards.distinct("question_id", {"kind": {"$exists": False}})]
    if not ids:
        return 0
    by_kind: dict[str, list[str]] = {}
    oids = [ObjectId(i) for i in ids if ObjectId.is_valid(i)]
    async for doc in db[collections.EXAMINATION].find({"_id": {"$in": oids}}, {"kind": 1}):
        by_kind.setdefault(kind_of(doc), []).append(str(doc["_id"]))
    known = {i for group in by_kind.values() for i in group}
    by_kind.setdefault(DEFAULT_KIND, []).extend(i for i in ids if i not in known)
    filled = 0
    for kind, group in by_kind.items():
        result = await cards.update_many(
            {"question_id": {"$in": group}, "kind": {"$exists": False}}, {"$set": {"kind": kind}}
        )
        filled += result.modified_count
    if filled:
        logger.info("kind added to %d game documents", filled)
    return filled


async def retire_round_creation_ttl(db: AsyncDatabase) -> None:
    """Rounds used to expire a fixed time after `created_at`. They now expire after
    `touched_at`: give older rounds one, and drop the old index, which would otherwise
    go on deleting rounds still being played. Safe to run at every start. It assumes
    the old process has stopped (as when the container is recreated): a round an old one
    makes after this has no `touched_at` and would not expire before the next start."""
    rounds = db[collections.ROUNDS]
    await rounds.update_many({"touched_at": {"$exists": False}}, {"$set": {"touched_at": utc_now()}})
    try:
        await rounds.drop_index("created_at_1")
    except OperationFailure as exc:
        code = exc.details.get("codeName") if exc.details else None
        if code not in ("IndexNotFound", "NamespaceNotFound"):
            logger.error("Old round expiry index not dropped (%s); drop created_at_1 by hand.", code or exc)


async def ensure_indexes(db: AsyncDatabase) -> None:
    await ensure_text_hashes(db)
    await ensure_kinds(db)
    await ensure_game_kinds(db)
    await retire_round_creation_ttl(db)
    specs = [
        # One stored question per text: the import's duplicate check, made race-safe.
        # Not created while the bank holds the same question twice (logged below).
        (collections.EXAMINATION, "text_hash", {"unique": True, "sparse": True}),
        # One objectives record per question; makes the tagging upsert race-safe.
        (collections.OBJECTIVES, "question_id", {"unique": True}),
        # A round filtered by objective looks questions up by key.
        (collections.OBJECTIVES, "objectives", {}),
        # One story record per question; makes the story upsert race-safe.
        (collections.STORY, "question_id", {"unique": True}),
        # A story round reads a chapter's stage in order.
        (collections.STORY, [("scenario", 1), ("stage", 1), ("order", 1)], {}),
        # One decomposition record per question; makes its upsert race-safe.
        (collections.DECOMPOSITION, "question_id", {"unique": True}),
        # One case record per question; makes its upsert race-safe.
        (collections.CASE, "question_id", {"unique": True}),
        # One explainer record per question; makes its upsert race-safe.
        (collections.EXPLAINER, "question_id", {"unique": True}),
        (collections.EVIDENCE, "question_id", {"unique": True}),
        (collections.NEEDS, "question_id", {"unique": True}),
        (collections.QUALITY, "question_id", {"unique": True}),
        # One campaign per map domain and exam (`scripts/load_campaign.py`).
        (collections.CAMPAIGNS, [("domain", 1), ("kind", 1)], {"unique": True}),
        # One reply per question, direction and round (`scripts/link_questions.py`).
        (collections.QUESTION_LINKS, [("question_id", 1), ("direction", 1), ("round", 1)], {"unique": True}),
        # Game endpoints filter by these fields; avoids collection scans.
        (collections.EXAMINATION, [("section", 1), ("assessment_type", 1)], {}),
        # Weighted text index behind /search (a collection allows only one).
        (
            collections.EXAMINATION,
            TEXT_INDEX_KEYS,
            {"name": TEXT_INDEX_NAME, "weights": TEXT_INDEX_WEIGHTS, "default_language": "english"},
        ),
        # One game document per question (`compose.py`); makes its upsert race-safe.
        (collections.GAME_QUESTION, "question_id", {"unique": True}),
        # /v2/game rounds filter served documents by these, and read a story in order.
        (collections.GAME_QUESTION, [("held", 1), ("section", 1), ("assessment_type", 1)], {}),
        (collections.GAME_QUESTION, [("held", 1), ("scenario", 1), ("stage", 1), ("order", 1)], {}),
        (collections.GAME_QUESTION, "objectives", {}),
        # /v2/game serves one exam at a time (`kind`).
        (collections.GAME_QUESTION, [("held", 1), ("kind", 1), ("count", 1)], {}),
        # The vault's findings (`findings/repository.py`): one record per question and a
        # stable key per problem; titles are page names, which Obsidian compares without
        # case, so they are unique without case too.
        (collections.QUESTION_FINDINGS, "question_id", {"unique": True}),
        (
            collections.QUESTION_FINDINGS,
            "title",
            {
                "name": "title_unique",
                "unique": True,
                "collation": TITLE_COLLATION,
                "partialFilterExpression": {"title": {"$type": "string"}},
            },
        ),
        (collections.PROBLEMS, "key", {"unique": True}),
        (
            collections.PROBLEMS,
            "title",
            {
                "name": "title_unique",
                "unique": True,
                "collation": TITLE_COLLATION,
                # Partial, so a push can free the titles of the problems it renames first.
                "partialFilterExpression": {"title": {"$type": "string"}},
            },
        ),
        (collections.PROBLEMS, "question_ids", {}),
        # A slot is one problem's, and a problem has one.
        (collections.PROBLEM_COLOURS, "key", {"unique": True}),
        (collections.PROBLEM_COLOURS, "colour", {"unique": True}),
        # One capability map (`key` "claude").
        (collections.CAPABILITY_MAP, "key", {"unique": True}),
        # One entity catalog (`key` "claude").
        (collections.ENTITY_CATALOG, "key", {"unique": True}),
        # One set of curated relations (`key` "claude").
        (collections.KNOWLEDGE_RELATIONS, "key", {"unique": True}),
        # One record per player and question; makes marking a question learned race-safe.
        (collections.LEARNED, [("player_id", 1), ("question_id", 1)], {"unique": True}),
        # One reset time per player and exam.
        (collections.LEARNED_RESETS, [("player_id", 1), ("kind", 1)], {"unique": True}),
        # One mark per player and question (`game/flag_repository.py`).
        (collections.QUESTION_FLAGS, [("player_id", 1), ("question_id", 1)], {"unique": True}),
        # Rounds are kept while a game may be resumed; Mongo drops one left untouched.
        (collections.ROUNDS, "touched_at", {"expireAfterSeconds": ROUND_TTL_SECONDS}),
        # A player's saved rounds, the most recently saved first (`saved_for_player`).
        (collections.ROUNDS, [("filters.player", 1), ("device_saved_at", -1)], {}),
    ]
    for collection, keys, options in specs:
        try:
            await db[collection].create_index(keys, **options)
        except OperationFailure as exc:
            logger.error(
                "Index %s on %s not created (%s); drop the old index to apply the new spec.",
                options.get("name", keys),
                collection,
                exc.details.get("codeName") if exc.details else exc,
            )
