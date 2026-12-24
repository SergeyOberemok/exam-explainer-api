"""Round rules for `/v2/game`, over the composed `game_question` documents (`compose.py`).

A round holds at most `MAX_ROUND_QUESTIONS`, batches come in order and never repeat a
question, an answer counts once, the 50/50 is used once per question (`RoundRules`). A
question is one stored document, already shaped for the game and already checked to be
complete. Its `public` part is sent; its `key` goes into the
round entry and comes back, for the answer given, in the answer result.
"""

import logging
from collections.abc import Callable
from dataclasses import replace

from bson import ObjectId

from claude_exam.api.catalogs.kinds import kind_of
from claude_exam.api.catalogs.objectives import OBJECTIVES
from claude_exam.api.catalogs.patterns import is_pattern
from claude_exam.api.catalogs.scenarios import BY_KEY, SCENARIOS, STAGES
from claude_exam.api.catalogs.themes import ShownTheme, shown
from claude_exam.api.core.clock import iso_utc
from claude_exam.api.findings.schemas import MAP_ROOT
from claude_exam.api.game import errors
from claude_exam.api.game.card_findings import CardFindings, FindingsIndex, game_pattern
from claude_exam.api.game.card_repository import CardRepository, Scope, card_query, story_order
from claude_exam.api.game.domain import (
    ASSESSMENT_ANY,
    FIFTY_FIFTY_CHARGES,
    MAX_ROUND_QUESTIONS,
    OVERSAMPLE_FACTOR,
    context_phrases,
    dedupe,
    pick_secrets,
    spread_secrets,
)
from claude_exam.api.game.learned_repository import LearnedRepository, current_learned
from claude_exam.api.game.repository import RoundRepository
from claude_exam.api.game.schemas import (
    SCOPE_CONTEXT,
    SCOPE_FULL,
    GameCampaign,
    GameCampaignAct,
    GameCampaignEndings,
    GameCampaignMeter,
    GameCapability,
    GameCapabilityDomain,
    GameCapabilityMap,
    GameCard,
    GameCardAnswerResult,
    GameCardBatch,
    GameCardKey,
    GameCardList,
    GameCardRound,
    GameCardRoundQuestion,
    GameChapter,
    GameChapterRoute,
    GameDomainRelation,
    GameDoor,
    GameFiftyFiftyResult,
    GameGuide,
    GameHighlights,
    GameLearned,
    GameListedProblem,
    GameMapProblem,
    GameObjective,
    GameObjectiveList,
    GameOutcome,
    GamePrincipleLink,
    GameProblemList,
    GameRevealResult,
    GameReview,
    GameRoundEliminated,
    GameRoundRevealed,
    GameRoundSaveResult,
    GameRoundState,
    GameRouteLink,
    GameRoutePassage,
    GameRouteStation,
    GameSavedRound,
    GameSavedRoundList,
    GameSharedProblems,
    GameStage,
    GameStory,
    GameTag,
    GameTagList,
    GameWalkStep,
)
from claude_exam.api.game.service import (
    RoundRules,
    correct_set,
    last_answer,
    picks_needed,
    picks_of,
    revealed_of,
)
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS, GAME_MAX_ANSWERS_LIMIT, game_max_answers
from claude_exam.api.questions.repository import QuestionRepository
from claude_exam.knowledge.campaign import short_campaign
from claude_exam.knowledge.routes import Route, Station, chapter_routes

logger = logging.getLogger(__name__)


def map_placement(
    stored: dict | None, index: FindingsIndex
) -> list[tuple[dict, list[tuple[str, list[str]]]]]:
    """Where the stored capability map places each pushed problem: per stored domain (in
    map order) its capabilities' titles and problem keys. A problem goes under the first
    capability that lists it; a key no problem has any more is left out, and so is a
    capability or a domain left empty. The map route and a `domain` round both use it, so a
    domain board holds exactly the problems its node shows."""
    known = {p.key for p in index.problems}
    placed: set[str] = set()
    domains = []
    for d in sorted((stored or {}).get("domains") or [], key=lambda d: d.get("order", 0)):
        capabilities, here = [], set()
        for c in d.get("capabilities") or []:
            keys = [
                k
                for k in dict.fromkeys(c.get("problem_keys") or [])
                if k in known and k not in placed and k not in here
            ]
            if keys:
                here.update(keys)
                capabilities.append((c.get("title", ""), keys))
        if d.get("key") and capabilities:
            placed |= here
            domains.append((d, capabilities))
    return domains


def card_of(doc: dict) -> GameCard:
    """The public card, with the exam the document is filed under (`kind`, which a card
    composed before the field existed lacks until `indexes.ensure_game_kinds` runs)."""
    return GameCard.model_validate({**doc["public"], "kind": kind_of(doc)})


def game_tag(key: str, count: int) -> GameTag:
    """A tag with its count; a `pattern/*` one also with its title and icon."""
    if not is_pattern(key):
        return GameTag(key=key, count=count)
    pattern = game_pattern(key)
    return GameTag(key=key, count=count, title=pattern.title, icon=pattern.icon)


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


def guided(card: GameCard, filters: dict, entry: dict) -> GameCard:
    """`card` with its guide when the round asked for guides (`filters.guide`), from the
    key the round holds, so it fits the explainer that comes with the scored answer. Only
    the fields `GameGuide` has are taken: no result, trap or rule can come along."""
    if not filters.get("guide"):
        return card
    explainer = GameCardKey.model_validate(entry["key"]).explainer
    guide = GameGuide(**{name: getattr(explainer, name) for name in GameGuide.model_fields})
    return card.model_copy(update={"guide": guide})


def is_route_walk(filters: dict) -> bool:
    """True for a round that walks chapter routes (`ordered`, `walk: "route"`, and a
    chapter or problems to walk): its entries hold each question's station."""
    return bool(
        filters.get("ordered")
        and filters.get("walk") == "route"
        and (filters.get("scenario") or filters.get("walk_problems"))
    )


def is_ordered(filters: dict) -> bool:
    """True for a round served in story order rather than at random."""
    return bool(
        filters.get("ordered")
        and (filters.get("scenario") or filters.get("stage") or filters.get("walk_problems"))
    )


def walk_steps(
    question_ids: list[str], entries: dict, docs: dict, index: FindingsIndex
) -> list[GameWalkStep]:
    """Each question's place in a route walk, as its round entry stored it (a question
    whose entry has no station, from a round stored before, gets none)."""
    titles = {p.key: p.title for p in index.problems}
    steps = []
    for qid in question_ids:
        station = (entries.get(qid) or {}).get("station") or ""
        doc = docs.get(qid) or {}
        steps.append(
            GameWalkStep(
                question_id=qid,
                chapter=doc.get("scenario") or "",
                station=station,
                station_title=titles.get(station, ""),
            )
        )
    return steps


def open_doors(entry: dict, picks: list[int]) -> list[GameDoor]:
    """Where a scored question of a campaign leads: the doors of its round entry but the
    REPAIRS ones about a wrong answer the player did not give. A question is offered once:
    the line about the mistake just made takes the place of any other to the same one."""
    found: dict[str, GameDoor] = {}
    for d in entry.get("doors") or []:
        mistake = d.get("answer") is not None
        if mistake and d["answer"] not in picks:
            continue
        if mistake or d["target"] not in found:
            found[d["target"]] = GameDoor(question_id=d["target"], type=d["type"], line=d["line"])
    return list(found.values())


def current_campaign(campaign: dict, texts: dict[str, str]) -> dict:
    """The campaign without the questions that are gone or were edited since it was
    written (`texts`: each existing question's text hash now), and without the doors from
    and to them: their lines were checked against the old answers. One stored without
    `hashes`, or a question without a hash, is taken as it is."""
    hashes = campaign.get("hashes") or {}
    gone = {i for i, h in hashes.items() if i not in texts or (texts[i] and texts[i] != h)}
    if not gone:
        return campaign
    return {
        **campaign,
        "acts": [
            {**a, "question_ids": [i for i in a["question_ids"] if i not in gone]} for a in campaign["acts"]
        ],
        **{
            steps: {
                i: [d for d in doors if d["target"] not in gone]
                for i, doors in (campaign.get(steps) or {}).items()
                if i not in gone
            }
            for steps in ("doors", "joins")
        },
    }


def campaign_view(
    campaign: dict | None,
    in_round: dict[str, str],
    batched: list[str],
    playable: set[str],
    answered: set[str],
    complete: bool,
) -> GameCampaign:
    """What a round may see of its campaign. `in_round` gives each question of the round
    its station, so one the campaign does not list (newer, or edited since) counts in the
    act it is played in. An act is finished when each of its questions in the round is
    scored (one no longer playable does not count) and the round holds all of the act: a
    later act's question came in a batch (`batched`; batches come in path order, a question
    added by its id says nothing), or it is `complete`, no more questions to come."""
    if not campaign:
        return GameCampaign()
    acts, bridges = campaign["acts"], campaign.get("bridges") or []
    listed = {i: a["hub"] for a in acts for i in a["question_ids"]}
    held = [[i for i, s in in_round.items() if (s or listed.get(i)) == a["hub"]] for a in acts]
    last = max((n for n, ids in enumerate(held) if any(i in batched for i in ids)), default=-1)
    views, open_ = [], True
    for n, (a, ids) in enumerate(zip(acts, held)):
        loaded = n < last or (n == last and complete)
        finished = loaded and all(i in answered for i in ids if i in playable)
        views.append(
            GameCampaignAct(
                station=a["hub"],
                title=a["title"],
                intro=a["intro"] if open_ else "",
                finished=finished,
                outro=a["outro"] if finished else "",
                bridge=bridges[n] if finished and n < len(bridges) else "",
            )
        )
        open_ = finished
    done = complete and bool(in_round) and all(i in answered for i in in_round if i in playable)
    return GameCampaign(
        key=campaign["domain"],
        title=campaign["title"],
        goal=campaign["goal"],
        opening=campaign["opening"],
        meter=GameCampaignMeter(**campaign["meter"]),
        acts=views,
        finished=done,
        endings=GameCampaignEndings(**campaign["endings"]) if done else GameCampaignEndings(),
    )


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


def held_back(outcome: GameOutcome) -> GameOutcome:
    """An outcome as a multi-select pick shows it before the question is scored: only
    what the play-out's spoiler gate covers (the rest may name another correct card)."""
    return GameOutcome(
        index=outcome.index,
        verdict=outcome.verdict,
        impact=outcome.impact,
        beats=list(outcome.beats),
        finding=outcome.finding,
        next_move=outcome.next_move,
    )


def card_answer_result(
    question_id: str, answer_index: int, entry: dict, round_doc: dict
) -> GameCardAnswerResult:
    """The result of `answer_index` as the round stands. On a multi-select question it
    is partial (key held back) until the question is scored and the whole key from then
    on, also for a repeated earlier pick: a retry never takes a scored question back."""
    key = GameCardKey.model_validate(entry["key"])
    correct = correct_set(entry)
    needed = len(correct)
    picks = picks_of(round_doc, question_id) if needed > 1 else []
    if needed == 1:
        picks = [answer_index]
    elif answer_index not in picks:
        picks = [*picks, answer_index]
    scored = len(picks) >= needed
    found = [i for i in picks if i in correct]
    common = {
        "question_id": question_id,
        "answer_index": answer_index,
        "picked": picks,
        "found": found,
        "needed": needed,
        "scored": scored,
        "solved": set(correct) <= set(picks),
        "fifty_fifty_remaining": round_doc.get("fifty_fifty_remaining", 0),
        "correct_streak": round_doc.get("correct_streak", 0),
        "reveal_remaining": round_doc.get("reveal_remaining", 0),
        "skill_earned": question_id in (round_doc.get("secrets_earned") or []),
    }
    if not scored:
        return GameCardAnswerResult(
            **common,
            is_correct=answer_index in correct,
            correct_index=-1,
            outcome=held_back(key.outcomes[answer_index]),
            outcomes=[held_back(key.outcomes[i]) for i in picks],
            review=GameReview(),
        )
    is_correct = set(picks[:needed]) == set(correct)
    return GameCardAnswerResult(
        **common,
        is_correct=is_correct,
        correct_index=key.correct,
        correct_indices=correct,
        outcome=key.outcomes[answer_index],
        outcomes=key.outcomes,
        story_line=key.win if is_correct else key.fail,
        review=key.review,
        rule=key.rule,
        answer_requirements=key.answer_requirements,
        resolution_flow=key.resolution_flow,
        analogy=key.analogy,
        explainer=key.explainer,
        patterns=list(key.patterns),
        doors=open_doors(entry, picks[:needed]),
    )


class CardService(RoundRules):
    """`questions` (the bank) is only asked whether a question exists, so adding an
    unknown one is a 404 and an unserved one a 422. `learned` keeps what each player has
    learned (`learned_repository.py`); without it nothing is marked or left out."""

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

    async def _findings(self) -> FindingsIndex:
        return await self.findings.load() if self.findings is not None else FindingsIndex()

    async def _cards(self, docs: list[dict]) -> list[GameCard]:
        """The public cards of `docs`, with the problems and tags the vault gives them."""
        index = await self._findings()
        return [index.enrich(card_of(d)) for d in docs]

    async def _round_cards(
        self, ids: list[str], stored: dict, entries: dict, filters: dict
    ) -> list[GameCard]:
        """The cards of a round's questions, read back, with their guides if it has them."""
        cards = await self._cards([stored[i] for i in ids])
        return [guided(card, filters, entries[i]) for i, card in zip(ids, cards)]

    def _result(
        self, question_id: str, answer_index: int, entry: dict, round_doc: dict
    ) -> GameCardAnswerResult:
        return card_answer_result(question_id, answer_index, entry, round_doc)

    # ---------- learned questions ----------

    async def _current_learned(self, player_id: str) -> dict[str, str]:
        """Question id -> exam of the marks of `player_id` that still count (the text they
        were learned on is the question's text; `current_learned`); {} without a player
        or a store."""
        if not player_id or self.learned is None:
            return {}
        return await current_learned(self.learned, self.cards, player_id)

    async def learned_ids(self, player_id: str) -> list[str]:
        """The questions `player_id` has learned, as they read now ([] without a player
        or a store)."""
        return list(await self._current_learned(player_id))

    async def _left_out(self, filters: dict, in_round: list[str]) -> list[str]:
        """What a round's picks and counts leave out: its own questions, and for a "new
        only" round the ones its player has learned, read afresh each time (so a question
        learned during the round is never served again)."""
        if not filters.get("new_only"):
            return list(in_round)
        learned = await self.learned_ids(filters.get("player") or "")
        return list(dict.fromkeys([*in_round, *learned]))

    async def scope_for(self, scope: Scope, player_id: str, new_only: bool) -> Scope:
        """`scope` without the player's learned questions when the counts are "new only"."""
        if not new_only:
            return scope
        return scope._replace(exclude=tuple(await self.learned_ids(player_id)))

    async def learned_counts(self, player_id: str) -> GameLearned:
        """How many questions the player has learned that the game serves now (any kind of
        question, the most answer cards a client lays out), per exam: the questions the
        count routes count, so this never exceeds what the map shows. A mark of a question
        held, withdrawn or edited since stays stored and counts again when it is back."""
        marks = await self._current_learned(player_id)
        served = set(await self.cards.served_ids(Scope(ASSESSMENT_ANY, "", GAME_MAX_ANSWERS_LIMIT)))
        counts = dict.fromkeys(("architect", "developer"), 0)
        for question_id, kind in marks.items():
            if question_id in served and kind in counts:
                counts[kind] += 1
        return GameLearned(total=sum(counts.values()), **counts)

    async def reset_learned(self, player_id: str, kind: str = "") -> GameLearned:
        """Forgets what the player learned (one exam, or every exam with `kind` ""), so
        "new only" rounds serve those questions again. Returns what is still learned."""
        if self.learned is not None:
            await self.learned.clear(player_id, kind)
        return await self.learned_counts(player_id)

    async def _mark_learned(self, round_id: ObjectId, result: GameCardAnswerResult, repeat: bool) -> None:
        """A correct scored answer in a player's round: the question is learned. Marking is
        idempotent, so a `repeat` (a retry's or read-back's result, whose first response or
        mark may have been lost) marks it too, unless the player reset that exam since the
        round began: the answer was then given before the reset, which forgot it. A failed
        mark is logged, never the answer's failure: the round has recorded it."""
        if self.learned is None or not result.scored or not result.is_correct:
            return
        try:
            layout = await self.rounds.get_layout(round_id) or {}
            filters = layout.get("filters") or {}
            player = filters.get("player") or ""
            # The player was shown the answer: a revealed question is never learned.
            if not player or revealed_of(layout, result.question_id) is not None:
                return
            stored = await self.cards.get_many([result.question_id])
            doc = stored.get(result.question_id)
            # The card's exam, else the round's (a card withdrawn meanwhile); without either
            # the mark would count in no exam and no exam's reset would clear it.
            kind = (kind_of(doc) if doc else "") or filters.get("kind") or ""
            if not kind:
                logger.warning("question %s not marked learned: no exam", result.question_id)
                return
            if repeat:
                reset = await self.learned.last_reset(player, kind)
                created = layout.get("created_at")
                if reset is not None and (created is None or created <= reset):
                    return
            # Learned on the text the round holds its key for (an older round's entry has
            # no hash: the card's text).
            entries = await self.rounds.get_entries(round_id, [result.question_id]) or {}
            entry = entries.get(result.question_id) or {}
            text = entry.get("text_hash") or (doc or {}).get("text_hash") or ""
            await self.learned.mark(player, result.question_id, kind, text)
        except Exception:
            logger.exception("question %s not marked learned", result.question_id)

    # ---------- device saves ----------

    async def save_device(self, round_id: ObjectId, progress: str) -> GameRoundSaveResult:
        """Keeps the device's board save on the round. 404 `round_not_found`."""
        saved = await self.rounds.save_device(round_id, progress)
        if saved is None:
            raise errors.RoundNotFound()
        return GameRoundSaveResult(round_id=str(round_id), saved_at=iso_utc(saved))

    async def forget_device(self, round_id: ObjectId) -> None:
        """Drops the device's board save of the round. 404 `round_not_found`."""
        if not await self.rounds.forget_device(round_id):
            raise errors.RoundNotFound()

    async def saved_rounds(self, player_id: str, limit: int) -> GameSavedRoundList:
        """The player's rounds with the device's last save of each, the most recently
        saved first (none for a player nobody has seen). A round that expired is gone."""
        docs = await self.rounds.saved_for_player(player_id, limit)
        return GameSavedRoundList(
            items=[
                GameSavedRound(
                    round_id=str(d["_id"]),
                    saved_at=iso_utc(d.get("device_saved_at")),
                    progress=d.get("device") or "",
                )
                for d in docs
                if d.get("device")
            ]
        )

    # ---------- rounds ----------

    async def _route_places(self, filters: dict, index: FindingsIndex) -> Callable[[dict], tuple[tuple, str]]:
        """Where a route walk (`walk: "route"`) puts a document: its sort key and the
        station it is walked under. Chapters come in play order (one chapter for a
        `scenario` round); inside one, the question's first station on that chapter's
        route among the round's problems (`walk_problems`, every station for a chapter
        round), then its place in that problem's question list (the vault's teaching
        order), then story order. A question with no station there (no chapter, or in no
        hub) comes after its chapter's stations, by its first problem in vault order."""
        campaign = await self._campaign(filters, index)
        if campaign:
            return self._campaign_places(campaign, index)
        scope = Scope(filters.get("assessment_type") or "", filters.get("kind") or "", GAME_MAX_ANSWERS_LIMIT)
        routes = await self._routes(scope, index)
        picked = set(filters.get("walk_problems") or ())
        chapters = {key: n for n, key in enumerate(BY_KEY)}
        place: dict[tuple[str, str], tuple[int, int, str]] = {}
        for chapter, route in routes.items():
            walked = [s for s in route.stations if not picked or s.key in picked]
            for i, station in enumerate(walked):
                for j, qid in enumerate(index.question_ids.get(station.key, [])):
                    place.setdefault((chapter, qid), (i, j, station.key))
        last = len(index.problems) + MAX_ROUND_QUESTIONS
        apart: dict[str, tuple[int, int, str]] = {}
        for n, problem in enumerate(index.problems):
            if picked and problem.key not in picked:
                continue
            for j, qid in enumerate(index.question_ids.get(problem.key, [])):
                apart.setdefault(qid, (last + n, j, problem.key))

        def locate(doc: dict) -> tuple[tuple, str]:
            qid = str(doc.get("question_id"))
            chapter = doc.get("scenario") or ""
            station, teaching, key = place.get((chapter, qid)) or apart.get(qid) or (2 * last, 0, "")
            return (
                chapters.get(chapter, len(chapters)),
                station,
                teaching,
                story_order(doc, index.tiers),
            ), key

        return locate

    async def _campaign(self, filters: dict, index: FindingsIndex | None = None) -> dict | None:
        """The campaign a round plays, as far as it still fits the bank
        (`current_campaign`), cut to the problems the player picked (`short_campaign`);
        None for any other round."""
        if not filters.get("campaign") or self.findings is None:
            return None
        stored = await self.findings.load_campaign(filters.get("domain") or "", filters.get("kind") or "")
        if not stored:
            return None
        campaign = current_campaign(stored, await self.cards.texts(list(stored.get("hashes") or {})))
        if not filters.get("picked"):
            return campaign
        index = index or await self._findings()
        return short_campaign(campaign, filters["picked"], index.question_ids)

    @staticmethod
    def _campaign_places(campaign: dict, index: FindingsIndex) -> Callable[[dict], tuple[tuple, str]]:
        """The campaign's own order, act by act. A question newer than the campaign comes
        at the end of the act whose problems (`hubs`, else its one `hub`) it is in."""
        path = {
            qid: (n, i, a["hub"])
            for n, a in enumerate(campaign["acts"])
            for i, qid in enumerate(a["question_ids"])
        }
        late = {
            qid: (n, MAX_ROUND_QUESTIONS, a["hub"])
            for n, a in reversed(list(enumerate(campaign["acts"])))
            for hub in a.get("hubs") or [a["hub"]]
            for qid in index.question_ids.get(hub, [])
        }

        def locate(doc: dict) -> tuple[tuple, str]:
            qid = str(doc.get("question_id"))
            act, at, hub = path.get(qid) or late.get(qid) or (len(campaign["acts"]), 0, "")
            return (act, at, story_order(doc, index.tiers)), hub

        return locate

    async def _campaign_state(self, doc: dict, playable: list[str], remaining: int) -> GameCampaign:
        """The campaign of a whole round document (`campaign_view`)."""
        filters = doc.get("filters") or {}
        ids = list(doc.get("question_ids") or [])
        board = filters.get("board_size") or 0
        entries = doc.get("questions") or {}
        # A question added by its id is no crate of the board.
        served = {i for batch in doc.get("batches") or [] for i in batch}
        batched = [i for i in ids if i in served]
        return campaign_view(
            await self._campaign(filters),
            {i: (entries.get(i) or {}).get("station") or "" for i in ids},
            batched,
            set(playable),
            set(doc.get("answers") or {}),
            remaining == 0 or 0 < board <= len(batched),
        )

    async def round_campaign(self, round_id: ObjectId, board: int = 0) -> GameCampaign:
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
            0 if board else await self.cards.count(card_query(filters, await self._left_out(filters, ids)))
        )
        return await self._campaign_state(doc, showable(ids, doc.get("questions") or {}, stored), remaining)

    async def _route_key(self, filters: dict, index: FindingsIndex) -> Callable[[dict], tuple]:
        """The order of a route walk (`_route_places`)."""
        locate = await self._route_places(filters, index)
        return lambda d: locate(d)[0]

    async def route_walk(self, chapter: str, scope: Scope) -> tuple[list[Station], list[dict]]:
        """A chapter's stations and every document `scope` serves in it, in the order a
        route round (`walk: "route"`) plays them, keys included: for the study spec
        (`scripts/story_spec.py`), never for a game response."""
        index = await self._findings()
        filters = {
            "assessment_type": scope.assessment_type,
            "kind": scope.kind,
            "max_answers": scope.max_answers,
            "scenario": chapter,
        }
        key = await self._route_key(filters, index)
        docs = await self.cards.in_story_order(card_query(filters), index.tiers, key)
        return await self.walk(chapter, scope, index), docs

    async def _pick(
        self, filters: dict, exclude: list[str], count: int, index: FindingsIndex
    ) -> tuple[list[dict], dict[str, str]]:
        """Up to `count` documents the filters allow and `exclude` does not hold: the next
        ones in story order (inside a stage, by learning tier) for an ordered story round,
        or along the chapter routes for a route walk, else a random pick. With them, the
        station each is walked under (a route walk only; else {})."""
        query = card_query(filters, exclude)
        if is_ordered(filters):
            if is_route_walk(filters):
                docs, stations = await self._walk_order(filters, exclude, index)
                docs = docs[:count]
                return docs, {d["question_id"]: stations[d["question_id"]] for d in docs}
            return (await self.cards.in_story_order(query, index.tiers))[:count], {}
        docs = await self.cards.sample(query, count * OVERSAMPLE_FACTOR)
        return dedupe(docs, "question_id")[:count], {}

    async def _walk_order(
        self, filters: dict, exclude: list[str], index: FindingsIndex
    ) -> tuple[list[dict], dict[str, str]]:
        """Every document a route walk still has (not in `exclude`), in walk order, and
        the station each is walked under."""
        locate = await self._route_places(filters, index)
        docs = await self.cards.in_story_order(
            card_query(filters, exclude), index.tiers, lambda d: locate(d)[0]
        )
        return docs, {d["question_id"]: locate(d)[1] for d in docs}

    @staticmethod
    def _entries(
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

    async def create_round(
        self,
        count: int,
        section: str,
        assessment_type: str,
        objective: str = "",
        scenario: str = "",
        stage: str = "",
        ordered: bool = False,
        problem: str = "",
        tag: str = "",
        kind: str = "",
        max_answers: int = GAME_MAX_ANSWERS,
        player_id: str = "",
        new_only: bool = False,
        problems: list[str] | None = None,
        domain: str = "",
        board_size: int = 0,
        walk: str = "",
        campaign: bool = False,
        guide: bool = False,
    ) -> GameCardRound:
        filters = {
            "section": section or "",
            "assessment_type": assessment_type or "",
            "objective": objective or "",
            "scenario": scenario or "",
            "stage": stage or "",
            "ordered": bool(ordered),
            "walk": "route" if walk == "route" else "story",
            "problem": problem or "",
            "problems": [k for k in problems or [] if k],
            "domain": domain or "",
            "tag": tag or "",
            # Kept with the round, so its batches stay in one exam and fit the client.
            "kind": kind or "",
            "max_answers": game_max_answers(max_answers),
            # Whose round it is (their correct answers are learned), and whether it
            # leaves out what they learned before.
            "player": player_id or "",
            "new_only": bool(new_only and player_id),
            "guide": bool(guide),
        }
        index = await self._findings()
        keys = [k for k in dict.fromkeys([problem, *(problems or [])]) if k]
        if domain:
            stored = await self.findings.load_map() if self.findings is not None else None
            placed = next((caps for d, caps in map_placement(stored, index) if d["key"] == domain), None)
            if not placed:
                raise errors.NoQuestions()
            here = [k for _, ks in placed for k in ks]
            if campaign and keys:
                # A part of the domain: the problems picked are all there is to play.
                keys = [k for k in here if k in keys]
                if not keys:
                    raise errors.NoQuestions()
                filters["picked"] = keys
            else:
                keys += [k for k in here if k not in keys]
        if campaign and ordered and walk == "route" and domain and kind:
            # Kept with the round only when the domain has one.
            filters.update(campaign=True, board_size=board_size)
            if await self._campaign(filters, index) is None:
                del filters["campaign"], filters["board_size"]
        if keys or tag:
            # Resolved once and kept with the round, so its batches draw from the same set.
            allowed: set[str] | None = None
            if keys:
                # The union of the problems' questions; a key no problem has is skipped.
                found = [index.ids_for_problem(k) for k in keys]
                if all(ids is None for ids in found):
                    raise errors.NoQuestions()
                allowed = set().union(*(ids or () for ids in found))
            if tag:
                tagged = set(index.ids_for_tag(tag))
                allowed = tagged if allowed is None else allowed & tagged
            filters["ids"] = sorted(allowed or ())
        if ordered and keys:
            # Kept with the round: an ordered round of problems walks them, by chapter.
            filters["walk_problems"] = keys
        left_out = await self._left_out(filters, [])
        walked: list[dict] | None = None
        if is_route_walk(filters):
            # The whole walk, so its secrets can come along all of it, not batch 0 only.
            walked, stations = await self._walk_order(filters, left_out, index)
            docs = walked[:count]
            stations = {d["question_id"]: stations[d["question_id"]] for d in docs}
        else:
            docs, stations = await self._pick(filters, left_out, count, index)
        if not docs:
            raise errors.NoQuestions()
        total = await self.cards.count(card_query(filters, left_out))
        # The board can't hold more crates than the round can serve, so a client can't
        # ask for more secrets than its questions earn.
        if walked is not None:
            # A client that sends no board size gets the first batch's, as on other rounds.
            secrets = spread_secrets(walked, min(board_size, len(walked)) or len(docs))
        else:
            secrets = pick_secrets(docs, min(board_size, max(total, len(docs))))
        story = await self._campaign(filters, index)
        entries = self._entries(docs, stations, index, story)
        round_id = await self.rounds.create(filters, entries, secrets)
        ids = [d["question_id"] for d in docs]
        return GameCardRound(
            round_id=round_id,
            items=[guided(index.enrich(card_of(d)), filters, entries[d["question_id"]]) for d in docs],
            total=total,
            fifty_fifty_charges=FIFTY_FIFTY_CHARGES,
            secret_ids=secrets,
            walk=walk_steps(ids, entries, {d["question_id"]: d for d in docs}, index)
            if is_route_walk(filters)
            else [],
            campaign=campaign_view(story, {i: stations.get(i, "") for i in ids}, ids, set(ids), set(), False),
        )

    async def create_empty_round(
        self, max_answers: int = GAME_MAX_ANSWERS, player_id: str = "", guide: bool = False
    ) -> GameCardRound:
        """A round with no questions (the game's freeflow): the client adds each one it
        plays with `add_question`, from either exam. It serves no batches. A player's
        correct answers in it are learned too."""
        filters = {
            "empty": True,
            "kind": "",
            "max_answers": game_max_answers(max_answers),
            "player": player_id or "",
            "guide": bool(guide),
        }
        round_id = await self.rounds.create(filters, {})
        return GameCardRound(round_id=round_id, items=[], total=0, fifty_fifty_charges=FIFTY_FIFTY_CHARGES)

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
                    card_query(filters, await self._left_out(filters, in_round))
                ),
                walk=walk_steps(kept, entries, stored, await self._findings())
                if is_route_walk(filters)
                else [],
            )
        if batch_index > len(batches):
            raise errors.BatchOutOfOrder()

        room = MAX_ROUND_QUESTIONS - len(in_round)
        if room <= 0:
            raise errors.RoundFull()
        left_out = await self._left_out(filters, in_round)
        index = await self._findings()
        docs, stations = await self._pick(filters, left_out, min(count, room), index)
        if not docs:
            return GameCardBatch(batch_index=batch_index, items=[], remaining=0)
        entries = self._entries(docs, stations, index, await self._campaign(filters, index))
        if not await self.rounds.add_batch(round_id, batch_index, entries):
            raise errors.RoundChanged()
        return GameCardBatch(
            batch_index=batch_index,
            items=[guided(index.enrich(card_of(d)), filters, entries[d["question_id"]]) for d in docs],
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
            if self.questions is not None and await self.questions.exists(question_id):
                raise errors.QuestionNotPlayable()
            raise errors.QuestionNotFound()
        index = await self._findings()
        # In a campaign it gets its act and doors, as in a batch.
        campaign = await self._campaign(layout.get("filters") or {}, index)
        stations = {question_id: self._campaign_places(campaign, index)(doc)[1]} if campaign else {}
        entry = self._entries([doc], stations, index, campaign)[question_id]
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
        remaining = await self.cards.count(card_query(filters, await self._left_out(filters, ids)))
        return GameRoundState(
            round_id=str(round_id),
            items=await self._round_cards(kept, stored, entries, filters),
            answers=[self._result(i, last[i], entries[i], doc) for i in kept if i in answers],
            picks=[
                self._result(i, last[i], entries[i], doc)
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
            campaign=await self._campaign_state(doc, kept, remaining),
            walk=walk_steps(kept, entries, stored, await self._findings())
            if is_route_walk(doc.get("filters") or {})
            else [],
        )

    # A question held after it entered a round is not played on: no new answer or 50/50.
    # What the round recorded before stays readable (and a retry repeats it). One that is
    # merely gone still plays, since the round's key fits the card the client has.

    async def answer(self, round_id: ObjectId, question_id: str, answer_index: int) -> GameCardAnswerResult:
        def recorded(doc: dict) -> bool:
            # A held question takes no new answer or pick; a repeat of a recorded one
            # still gets its result (a different single answer is then `AlreadyAnswered`).
            if picks_needed(doc["questions"][question_id]) > 1:
                return answer_index in picks_of(doc, question_id)
            return question_id in (doc.get("answers") or {})

        await self._refuse_held(round_id, question_id, recorded)
        # Scored before this request: its result repeats what the round recorded.
        before = await self.rounds.get_for_question(round_id, question_id)
        repeat = question_id in ((before or {}).get("answers") or {})
        result = await super().answer(round_id, question_id, answer_index)
        await self._mark_learned(round_id, result, repeat=repeat)
        return result

    async def recorded_answer(self, round_id: ObjectId, question_id: str) -> GameCardAnswerResult:
        """The recorded answer, read back by a client whose own answer was refused (409
        `already_answered`): it marks the question learned too, should the first one not have."""
        result = await super().recorded_answer(round_id, question_id)
        await self._mark_learned(round_id, result, repeat=True)
        return result

    async def highlights(self, round_id: ObjectId, question_id: str) -> GameHighlights:
        """The keywords of a question in the round, at any time: the game decides when
        to show them (a power, say). Before the round scored it (a multi-select
        question: before its scoring pick), only those that give context and never the
        answer (`domain.context_phrases`, `scope` "context"); once scored, all of them
        (`scope` "full"). 404 `round_not_found`, `question_not_in_round`. They come from
        the question's current document while its text is the one the round holds,
        else from the round's own key (and then none before scoring: the card shown is
        not the one they would be checked against)."""
        doc = await self.rounds.get_for_question(round_id, question_id)
        if doc is None:
            raise errors.RoundNotFound()
        entry = (doc.get("questions") or {}).get(question_id)
        if entry is None:
            raise errors.QuestionNotInRound()
        current = await self.cards.highlights(question_id)
        fits = current is not None and same_text(entry, current)
        source = current if fits else entry
        phrases = list(((source or {}).get("key") or {}).get("highlights") or [])
        if question_id in (doc.get("answers") or {}):
            return GameHighlights(question_id=question_id, phrases=phrases, scope=SCOPE_FULL)
        shown = context_phrases(phrases, (current or {}).get("public") or {}) if fits else []
        return GameHighlights(question_id=question_id, phrases=shown, scope=SCOPE_CONTEXT)

    async def fifty_fifty(self, round_id: ObjectId, question_id: str) -> GameFiftyFiftyResult:
        await self._refuse_held(
            round_id, question_id, lambda doc: question_id in (doc.get("eliminated") or {})
        )
        return await super().fifty_fifty(round_id, question_id)

    async def reveal(self, round_id: ObjectId, question_id: str) -> GameRevealResult:
        await self._refuse_held(round_id, question_id, lambda doc: revealed_of(doc, question_id) is not None)
        return await super().reveal(round_id, question_id)

    async def _refuse_held(
        self, round_id: ObjectId, question_id: str, recorded: Callable[[dict], bool]
    ) -> None:
        """422 for a held question unless `recorded(round)` says the request repeats what
        the round already holds for it. An unknown round or question is left for the
        round rules to report."""
        if not await self.cards.is_held(question_id):
            return
        doc = await self.rounds.get_for_question(round_id, question_id)
        if doc is None or question_id not in (doc.get("questions") or {}):
            return
        if not recorded(doc):
            raise errors.QuestionNotPlayable()

    # ---------- browsing, without answer keys ----------

    async def list_questions(
        self,
        count: int,
        section: str | None,
        assessment_type: str | None,
        shuffle: bool,
        kind: str = "",
        max_answers: int = GAME_MAX_ANSWERS,
    ) -> GameCardList:
        filters = {
            "section": section,
            "assessment_type": assessment_type,
            "kind": kind,
            "max_answers": max_answers,
        }
        query = card_query(filters)
        docs, total = await self.cards.browse(query, count, shuffle)
        return GameCardList(items=await self._cards(dedupe(docs, "question_id")), total=total)

    async def get_question(self, question_id: str, max_answers: int = GAME_MAX_ANSWERS) -> GameCard:
        doc = await self.cards.get(question_id, max_answers)
        if doc is None:
            raise errors.QuestionNotFound()
        return (await self._cards([doc]))[0]

    async def sections(self, scope: Scope = Scope()) -> list[str]:
        return sorted(s for s in await self.cards.sections(scope) if s)

    # The counts below are of the questions a round with the same scope (assessment type,
    # exam and answer limit) would serve (`card_repository.served_query`).

    async def objectives(self, scope: Scope = Scope()) -> GameObjectiveList:
        counts: dict[str, int] = {}
        for doc in await self.cards.summaries(scope):
            for key in set(doc.get("objectives") or []):
                counts[key] = counts.get(key, 0) + 1
        return GameObjectiveList(
            items=[
                GameObjective(
                    key=o.key,
                    section=o.section,
                    title=o.title,
                    statement=o.statement,
                    count=counts.get(o.key, 0),
                )
                for o in OBJECTIVES
            ]
        )

    async def problems(self, scope: Scope = Scope()) -> GameProblemList:
        """The vault's problems in its order, with how many served questions each lists."""
        index = await self._findings()
        served = set(await self.cards.served_ids(scope))
        stored = await self.findings.load_map() if self.findings is not None else None
        domains = {
            k: d["key"] for d, placed in map_placement(stored, index) for _, keys in placed for k in keys
        }
        return GameProblemList(
            items=[
                GameListedProblem(
                    key=p.key,
                    title=p.title,
                    order=p.order,
                    colour=p.colour,
                    count=sum(1 for q in set(index.question_ids.get(p.key, [])) if q in served),
                    domain=domains.get(p.key, ""),
                )
                for p in index.problems
            ]
        )

    async def capability_map(self, scope: Scope = Scope()) -> GameCapabilityMap:
        """The vault's capability map with each problem's crate colour, served questions and
        principles, the principles per domain and the served questions two problems on the
        map share. A problem the map names that is no longer pushed is left out, and so is a
        capability, a domain or a relation left empty by it; without a pushed map the lists
        are empty."""
        stored = await self.findings.load_map() if self.findings is not None else None
        if not stored:
            return GameCapabilityMap()
        index = await self._findings()
        served = set(await self.cards.served_ids(scope))
        refs = {p.key: p for p in index.problems}
        ids = {k: {q for q in index.question_ids.get(k, []) if q in served} for k in refs}

        domains, principles, on_map = [], [], []
        for d, placed in map_placement(stored, index):
            domain_key = d["key"]
            capabilities = [
                GameCapability(
                    title=title,
                    problems=[
                        GameMapProblem(
                            **refs[k].model_dump(), count=len(ids[k]), principles=list(index.see.get(k, []))
                        )
                        for k in keys
                    ],
                )
                for title, keys in placed
            ]
            keys = [k for _, ks in placed for k in ks]
            per_principle: dict[str, int] = {}
            for k in keys:
                for s in index.see.get(k, []):
                    per_principle[s] = per_principle.get(s, 0) + 1
            principles += [
                GamePrincipleLink(domain=domain_key, principle=s, count=n)
                for s, n in sorted(per_principle.items())
            ]
            on_map += keys
            domains.append(
                GameCapabilityDomain(
                    key=domain_key,
                    title=d.get("title", ""),
                    summary=d.get("summary", ""),
                    order=int(d.get("order") or 0),
                    problem_count=len(keys),
                    question_count=len(set().union(*(ids[k] for k in keys))),
                    capabilities=capabilities,
                )
            )
        shown = {d.key for d in domains}
        shared = []
        for i, a in enumerate(on_map):
            for b in on_map[i + 1 :]:
                n = len(ids[a] & ids[b])
                if n:
                    shared.append(GameSharedProblems(source=a, target=b, count=n))
        return GameCapabilityMap(
            root=stored.get("root") or MAP_ROOT,
            domains=domains,
            relations=[
                GameDomainRelation(
                    source=r.get("source", ""), target=r.get("target", ""), label=r.get("label", "")
                )
                for r in stored.get("relations") or []
                if r.get("source") in shown and r.get("target") in shown
            ],
            principles=principles,
            shared=shared,
        )

    async def _routes(self, scope: Scope, index: FindingsIndex) -> dict[str, Route]:
        """Every chapter's route (`knowledge/routes.py`) over the questions `scope` serves."""
        places, objectives = {}, {}
        for doc in await self.cards.summaries(scope):
            qid = doc.get("question_id")
            if isinstance(qid, str):
                places[qid] = (doc.get("scenario") or "", doc.get("stage") or "")
                objectives[qid] = list(doc.get("objectives") or [])
        return chapter_routes(
            places,
            objectives,
            [(p.key, index.question_ids.get(p.key, [])) for p in index.problems],
            index.relations,
            [s.key for s in STAGES],
            [s.key for s in SCENARIOS],
        )

    async def walk(self, chapter: str, scope: Scope, index: FindingsIndex) -> list[Station]:
        """A chapter's stations in walk order, the same for every client of `scope`'s exam
        and assessment: built over the widest answer limit and without a player's learned
        questions, so a 4-answer client or a "new only" count does not reorder them."""
        wide = Scope(scope.assessment_type, scope.kind, GAME_MAX_ANSWERS_LIMIT)
        return (await self._routes(wide, index))[chapter].stations

    async def route(self, chapter: str, scope: Scope = Scope()) -> GameChapterRoute:
        """A chapter's route through its problems (`knowledge/routes.py`). The walk, each
        station's tier and stage come from `walk` (stable across clients); the counts,
        passages and links from the questions `scope` serves, and a station with none of
        them is left out. 404 `chapter_not_found` for a key no chapter has; a chapter
        without served questions has no stations."""
        if chapter not in BY_KEY:
            raise errors.ChapterNotFound()
        index = await self._findings()
        route = (await self._routes(scope, index))[chapter]
        counts = {s.key: s.count for s in route.stations}
        stations = [
            replace(s, count=counts[s.key]) for s in await self.walk(chapter, scope, index) if s.key in counts
        ]
        position = {s.key: i for i, s in enumerate(stations)}
        route.passages.sort(key=lambda p: position[p.problem])
        route.stations = stations
        refs = {p.key: p for p in index.problems}
        text = (await self._theme()).chapters[chapter]
        return GameChapterRoute(
            chapter=chapter,
            title=text.title,
            district=text.district,
            stations=[
                GameRouteStation(**refs[s.key].model_dump(), count=s.count, tier=s.tier, stage=s.stage)
                for s in route.stations
            ],
            links=[
                GameRouteLink(source=x["source"], target=x["target"], type=x["type"], why=x["why"])
                for x in route.links
            ],
            passages=[
                GameRoutePassage(problem=p.problem, chapter=p.chapter, count=p.count) for p in route.passages
            ],
            unplaced=route.unplaced,
        )

    async def tags(self, scope: Scope = Scope()) -> GameTagList:
        """Every vault tag of a served question, with how many served questions have it."""
        index = await self._findings()
        served = set(await self.cards.served_ids(scope))
        counts: dict[str, int] = {}
        for qid, tags in index.tags.items():
            if qid in served:
                for t in set(tags):
                    counts[t] = counts.get(t, 0) + 1
        return GameTagList(items=[game_tag(k, counts[k]) for k in sorted(counts)])

    async def _theme(self) -> ShownTheme:
        """The company and chapter texts to show (`themes.shown`)."""
        return shown(await self.findings.load_theme() if self.findings is not None else None)

    async def story(self, scope: Scope = Scope()) -> GameStory:
        counts: dict[tuple, int] = {}
        docs = await self.cards.summaries(scope)
        for doc in docs:
            key = (doc.get("scenario"), doc.get("stage"))
            counts[key] = counts.get(key, 0) + 1
        theme = await self._theme()
        chapters = []
        for scenario in SCENARIOS:
            text = theme.chapters[scenario.key]
            stages = [
                GameStage(key=s.key, title=s.title, count=counts.get((scenario.key, s.key), 0))
                for s in STAGES
            ]
            chapters.append(
                GameChapter(
                    key=scenario.key,
                    title=text.title,
                    district=text.district,
                    intro=text.intro,
                    outro=text.outro,
                    count=sum(s.count for s in stages),
                    stages=stages,
                )
            )
        return GameStory(company=theme.company, intro=theme.intro, chapters=chapters, total=len(docs))
