"""Rounds of `/v2/game`, over the composed `game_question` documents (`compose.py`).

A round holds at most `MAX_ROUND_QUESTIONS`, and batches come in order and never repeat a
question. A question is one stored document, already shaped for the game and already checked
to be complete. Answering is `answers.py`."""

from bson import ObjectId

from claude_exam.api.game import errors
from claude_exam.api.game.browse import map_placement
from claude_exam.api.game.campaigns import Campaigns, campaign_places, campaign_view
from claude_exam.api.game.card_findings import FindingsIndex
from claude_exam.api.game.card_repository import card_query
from claude_exam.api.game.cards import GameData, card_entry, card_of, guided, same_text, showable
from claude_exam.api.game.domain import (
    FIFTY_FIFTY_CHARGES,
    MAX_ROUND_QUESTIONS,
    pick_secrets,
    spread_secrets,
)
from claude_exam.api.game.filters import RoundFilters, filters_of, is_route_walk
from claude_exam.api.game.players import PlayerService
from claude_exam.api.game.results import card_answer_result
from claude_exam.api.game.round_rules import (
    last_answer,
    revealed_of,
)
from claude_exam.api.game.schemas import (
    GameCampaign,
    GameCard,
    GameCardBatch,
    GameCardRound,
    GameCardRoundQuestion,
    GameRoundEliminated,
    GameRoundRequest,
    GameRoundRevealed,
    GameRoundState,
)
from claude_exam.api.game.walks import Walks, walk_steps
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS


def round_entries(
    docs: list[dict], stations: dict[str, str], index: FindingsIndex, campaign: dict | None = None
) -> dict:
    """The round entries of `docs`, with the station of a route walk's question and,
    in a campaign, its doors (sent with the scored answer, `open_doors`)."""
    entries = {}
    doors = (campaign or {}).get("doors") or {}
    for d in docs:
        entry = card_entry(d, index.patterns(d["question_id"]))
        if d["question_id"] in stations:
            entry["station"] = stations[d["question_id"]]
        if doors.get(d["question_id"]):
            entry["doors"] = doors[d["question_id"]]
        entries[d["question_id"]] = entry
    return entries


def new_cards(docs: list[dict], entries: dict, filters: RoundFilters, index: FindingsIndex) -> list[GameCard]:
    """The cards of questions that just entered a round, with their guides if it has them."""
    return [guided(index.enrich(card_of(d)), filters, entries[d["question_id"]]) for d in docs]


def allowed_ids(problems: list[str], tag: str, index: FindingsIndex) -> list[str]:
    """The questions under any of `problems` that have `tag` (either may be empty). A key no
    problem has is skipped; `NoQuestions` when none is left."""
    allowed: set[str] | None = None
    if problems:
        found = [ids for key in problems if (ids := index.ids_for_problem(key)) is not None]
        if not found:
            raise errors.NoQuestions()
        allowed = set().union(*found)
    if tag:
        tagged = set(index.ids_for_tag(tag))
        allowed = tagged if allowed is None else allowed & tagged
    return sorted(allowed or ())


class RoundService:
    def __init__(self, data: GameData) -> None:
        self.data = data
        self.cards = data.cards
        self.rounds = data.rounds
        self.players = PlayerService(data)
        self.campaigns = Campaigns(data)
        self.walks = Walks(data)

    async def _round_cards(
        self, ids: list[str], stored: dict, entries: dict, filters: RoundFilters
    ) -> list[GameCard]:
        """The cards of a round's questions, read back, with their guides if it has them."""
        cards = await self.data.show([stored[i] for i in ids])
        return [guided(card, filters, entries[i]) for i, card in zip(ids, cards)]

    async def create(self, body: GameRoundRequest) -> GameCardRound:
        """Starts a round; `NoQuestions` when nothing matches. With `empty` (the game's
        freeflow) it has no questions: the client adds each one it plays with
        `add_question`, from either exam, and it serves no batches. A player's correct
        answers in it are learned too."""
        filters = filters_of(body)
        if body.empty:
            round_id = await self.rounds.create(filters, {})
            return GameCardRound(
                round_id=round_id, items=[], total=0, fifty_fifty_charges=FIFTY_FIFTY_CHARGES
            )
        index = await self.data.index()
        await self._resolve(filters, body, index)
        left_out = await self.players.left_out(filters, [])
        if is_route_walk(filters):
            # The whole walk, so its secrets can come along all of it, not batch 0 only.
            walked, stations = await self.walks.order(filters, left_out, index)
            docs = walked[: body.count]
        else:
            walked = None
            docs, stations = await self.walks.pick(filters, left_out, body.count, index)
        if not docs:
            raise errors.NoQuestions()
        total = await self.cards.count(card_query(filters, left_out))
        # The board can't hold more crates than the round can serve, so a client can't
        # ask for more secrets than its questions earn.
        if walked is not None:
            # A client that sends no board size gets the first batch's, as on other rounds.
            secrets = spread_secrets(walked, min(body.board_size, len(walked)) or len(docs))
        else:
            secrets = pick_secrets(docs, min(body.board_size, max(total, len(docs))))
        campaign = await self.campaigns.of_round(filters, index)
        entries = round_entries(docs, stations, index, campaign)
        round_id = await self.rounds.create(filters, entries, secrets)
        ids = list(entries)
        return GameCardRound(
            round_id=round_id,
            items=new_cards(docs, entries, filters, index),
            total=total,
            fifty_fifty_charges=FIFTY_FIFTY_CHARGES,
            secret_ids=secrets,
            walk=walk_steps(ids, entries, {d["question_id"]: d for d in docs}, index)
            if is_route_walk(filters)
            else [],
            campaign=campaign_view(
                campaign, {i: stations.get(i, "") for i in ids}, ids, set(ids), set(), False
            ),
        )

    async def _resolve(self, filters: RoundFilters, body: GameRoundRequest, index: FindingsIndex) -> None:
        """Adds to `filters` what the request's problems, domain, tag and campaign stand for
        in the vault's findings now. Resolved once and kept with the round, so its batches
        draw from the same set."""
        keys = [k for k in dict.fromkeys([body.problem, *body.problems]) if k]
        if body.domain:
            here = await self._problems_of(body.domain, index)
            if body.campaign and keys:
                # A part of the domain: the problems picked are all there is to play.
                keys = filters["picked"] = [k for k in here if k in keys]
                if not keys:
                    raise errors.NoQuestions()
            else:
                keys += [k for k in here if k not in keys]
        if body.campaign and body.ordered and body.walk == "route" and body.domain and body.kind:
            # Kept with the round only when the domain has one.
            playing: RoundFilters = {**filters, "campaign": True, "board_size": body.board_size}
            if await self.campaigns.of_round(playing, index) is not None:
                filters.update(playing)
        if keys or body.tag:
            filters["ids"] = allowed_ids(keys, body.tag, index)
        if body.ordered and keys:
            # An ordered round of problems walks them, by chapter.
            filters["walk_problems"] = keys

    async def _problems_of(self, domain: str, index: FindingsIndex) -> list[str]:
        """The problems the capability map places under `domain` (`NoQuestions` without any)."""
        for placed, capabilities in map_placement(await self.data.capability_map(), index):
            if placed["key"] == domain:
                return [key for _, keys in capabilities for key in keys]
        raise errors.NoQuestions()

    async def next_batch(self, round_id: ObjectId, batch_index: int, count: int) -> GameCardBatch:
        layout = await self.rounds.get_layout(round_id)
        if layout is None:
            raise errors.RoundNotFound()
        batches = layout.get("batches") or []
        filters = layout.get("filters") or {}
        in_round = list(layout.get("question_ids") or [])
        if batch_index < len(batches):
            entries = await self.rounds.get_entries(round_id, batches[batch_index])
            if entries is None:
                raise errors.RoundNotFound()
            stored = await self.cards.get_many(batches[batch_index])
            kept = showable(batches[batch_index], entries, stored)
            return GameCardBatch(
                batch_index=batch_index,
                items=await self._round_cards(kept, stored, entries, filters),
                remaining=await self.cards.count(
                    card_query(filters, await self.players.left_out(filters, in_round))
                ),
                walk=walk_steps(kept, entries, stored, await self.data.index())
                if is_route_walk(filters)
                else [],
            )
        if batch_index > len(batches):
            raise errors.BatchOutOfOrder()

        room = MAX_ROUND_QUESTIONS - len(in_round)
        if room <= 0:
            raise errors.RoundFull()
        left_out = await self.players.left_out(filters, in_round)
        index = await self.data.index()
        docs, stations = await self.walks.pick(filters, left_out, min(count, room), index)
        if not docs:
            return GameCardBatch(batch_index=batch_index, items=[], remaining=0)
        entries = round_entries(docs, stations, index, await self.campaigns.of_round(filters, index))
        if not await self.rounds.add_batch(round_id, batch_index, entries):
            raise errors.RoundChanged()
        return GameCardBatch(
            batch_index=batch_index,
            items=new_cards(docs, entries, filters, index),
            remaining=await self.cards.count(card_query(filters, left_out + list(entries))),
            walk=walk_steps(list(entries), entries, {d["question_id"]: d for d in docs}, index)
            if is_route_walk(filters)
            else [],
        )

    async def add_question(self, round_id: ObjectId, question_id: str) -> GameCardRoundQuestion:
        """Adds a served question (a search result) to the round; adding one it already
        has changes nothing and returns it again, unless it was edited since: the round
        keeps the old text's key, so the new card must not be played with it."""
        layout = await self.rounds.get_layout(round_id)
        if layout is None:
            raise errors.RoundNotFound()
        # Any exam, but no more answers than the round's client lays out.
        max_answers = (layout.get("filters") or {}).get("max_answers") or GAME_MAX_ANSWERS
        doc = await self.cards.get(question_id, max_answers)
        if doc is None:
            if self.data.questions is not None and await self.data.questions.exists(question_id):
                raise errors.QuestionNotPlayable()
            raise errors.QuestionNotFound()
        index = await self.data.index()
        # In a campaign it gets its act and doors, as in a batch.
        campaign = await self.campaigns.of_round(layout.get("filters") or {}, index)
        stations = {question_id: campaign_places(campaign, index)(doc)[1]} if campaign else {}
        entry = round_entries([doc], stations, index, campaign)[question_id]
        if not await self.rounds.add_question(round_id, question_id, entry):
            stored = await self.rounds.get_entries(round_id, [question_id])
            if stored is None:
                raise errors.RoundNotFound()
            entry = stored.get(question_id)
            if entry is None:
                raise errors.RoundFull()
            if not same_text(entry, doc):
                raise errors.QuestionChanged()
        return GameCardRoundQuestion(
            item=guided(index.enrich(card_of(doc)), layout.get("filters") or {}, entry)
        )

    async def round_state(self, round_id: ObjectId) -> GameRoundState:
        """The round as it stands, for a client that comes back to it: its cards in the
        order added, the result of each answered question (the only keys sent), what the
        50/50 removed, and the charges and streak. A question that is gone, or was held
        or edited since, is left out. Reading it counts as playing, so the round doesn't expire."""
        doc = await self.rounds.resume(round_id)
        if doc is None:
            raise errors.RoundNotFound()
        ids = list(doc.get("question_ids") or [])
        entries = doc.get("questions") or {}
        stored = await self.cards.get_many(ids)
        kept = showable(ids, entries, stored)
        answers = doc.get("answers") or {}
        eliminated = doc.get("eliminated") or {}
        last = {i: last_answer(doc, i, entries[i]) for i in kept}
        filters = doc.get("filters") or {}
        remaining = await self.cards.count(card_query(filters, await self.players.left_out(filters, ids)))
        return GameRoundState(
            round_id=str(round_id),
            items=await self._round_cards(kept, stored, entries, filters),
            answers=[card_answer_result(i, last[i], entries[i], doc) for i in kept if i in answers],
            picks=[
                card_answer_result(i, last[i], entries[i], doc)
                for i in kept
                if i not in answers and last[i] is not None
            ],
            eliminated=[
                GameRoundEliminated(question_id=i, eliminated_indices=eliminated[i])
                for i in kept
                if i in eliminated
            ],
            fifty_fifty_remaining=doc.get("fifty_fifty_remaining", 0),
            correct_streak=doc.get("correct_streak", 0),
            batch_count=len(doc.get("batches") or []),
            secret_ids=[i for i in doc.get("secrets") or [] if i in kept],
            revealed=[
                GameRoundRevealed(question_id=i, revealed_index=revealed_of(doc, i))
                for i in kept
                if revealed_of(doc, i) is not None
            ],
            reveal_remaining=doc.get("reveal_remaining", 0),
            remaining=remaining,
            campaign=await self.campaigns.state(doc, kept, remaining),
            walk=walk_steps(kept, entries, stored, await self.data.index())
            if is_route_walk(doc.get("filters") or {})
            else [],
        )

    async def campaign(self, round_id: ObjectId, board: int = 0) -> GameCampaign:
        """`board`: how many of the round's first questions the client plays. They alone
        then decide what is finished: a batch the client never got, a question new to the
        bank or a reset of the learned ones can't hold the ending back."""
        doc = await self.rounds.resume(round_id)
        if doc is None:
            raise errors.RoundNotFound()
        filters = doc.get("filters") or {}
        if not filters.get("campaign"):
            return GameCampaign()
        ids = list(doc.get("question_ids") or [])
        if board:
            ids = ids[:board]
            doc = {**doc, "question_ids": ids}
        stored = await self.cards.get_many(ids)
        remaining = (
            0
            if board
            else await self.cards.count(card_query(filters, await self.players.left_out(filters, ids)))
        )
        return await self.campaigns.state(doc, showable(ids, doc.get("questions") or {}, stored), remaining)
