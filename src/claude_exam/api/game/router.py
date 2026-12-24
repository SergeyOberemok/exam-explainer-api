"""`/v2/game` and `/v2/search/game-questions`: the game over composed questions.

Each question is one `game_question` document, put together by the pipeline's last step
(`compose.py`), so these routes only read it. A `GameCard` is what a player meets before
answering, in order: the beat, the briefing item by item, the ask, the tools (the
answers, each with what it proposes and the cast members it is made of) and the map
(the pre-answer flow). Answering returns the `GameOutcome` of the answer given: its
impact (`success`, `partial`, `failure`) and the story consequence, with the review and
the resolved flow.

Flat, null-free responses with lists in `items` (JsonUtility), the answer key only after
answering, once (`round_rules.RoundRules`).
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query

from claude_exam.api.core.ids import OBJECT_ID_PATTERN
from claude_exam.api.core.security import round_rate_limit, search_rate_limit
from claude_exam.api.game.card_repository import Scope
from claude_exam.api.game.dependencies import (
    AnswerServiceDep,
    BrowseServiceDep,
    CardSearchDep,
    FlagServiceDep,
    PlayerServiceDep,
    RoundObjectIdDep,
    RoundServiceDep,
)
from claude_exam.api.game.schemas import (
    PLAYER_ID_PATTERN,
    SAVED_ROUNDS_LIMIT,
    GameAnswerRequest,
    GameCampaign,
    GameCapabilityMap,
    GameCard,
    GameCardAnswerResult,
    GameCardBatch,
    GameCardList,
    GameCardRound,
    GameCardRoundQuestion,
    GameChapterRoute,
    GameFiftyFiftyRequest,
    GameFiftyFiftyResult,
    GameFlag,
    GameFlagRequest,
    GameHighlights,
    GameLearned,
    GameLearnedResetRequest,
    GameObjectiveList,
    GameProblemList,
    GameRevealRequest,
    GameRevealResult,
    GameRoundBatchRequest,
    GameRoundQuestionRequest,
    GameRoundRequest,
    GameRoundSaveRequest,
    GameRoundSaveResult,
    GameRoundState,
    GameSavedRoundList,
    GameSearchRequest,
    GameSectionList,
    GameStory,
    GameTagList,
)
from claude_exam.api.questions.schemas import SEARCH_TEXT_MAX

router = APIRouter(prefix="/game", tags=["game v2"])
search_router = APIRouter(prefix="/search", tags=["game v2"], dependencies=[Depends(search_rate_limit)])

QuestionIdPath = Annotated[str, Path(pattern=OBJECT_ID_PATTERN)]
Count = Annotated[int, Query(ge=1, le=50)]
Section = Annotated[str | None, Query(max_length=200)]
AssessmentType = Annotated[str | None, Query(max_length=100)]
SearchText = Annotated[str, Query(min_length=2, max_length=SEARCH_TEXT_MAX)]
Limit = Annotated[int, Query(ge=1, le=50)]
# One exam ("" for both) and the client's answer limit (`GameRoundRequest`).
Kind = Annotated[Literal["", "architect", "developer"], Query()]
MaxAnswers = Annotated[int, Query(ge=2, le=6)]
# The game's anonymous player id ("" for none), and whether counts leave out what they
# learned (`GameRoundRequest.new_only`).
PlayerIdQuery = Annotated[str, Query(pattern=r"^$|" + PLAYER_ID_PATTERN)]
PlayerIdPath = Annotated[str, Path(pattern=PLAYER_ID_PATTERN)]


@router.post("/rounds", status_code=201, dependencies=[Depends(round_rate_limit)])
async def create_round(body: GameRoundRequest, service: RoundServiceDep) -> GameCardRound:
    """Start a round of composed questions (random, or in story order with `ordered`). 404
    `no_questions` when nothing matches. With `empty` the round starts with no questions
    and serves no batches: the client adds each one with `/questions`."""
    return await service.create(body)


@router.get("/rounds/{round_id}/campaign", dependencies=[Depends(round_rate_limit)])
async def get_round_campaign(
    round_oid: RoundObjectIdDep,
    service: RoundServiceDep,
    board: Annotated[
        int, Query(ge=0, le=500, description="Crates on the client's board; 0: the whole round")
    ] = 0,
) -> GameCampaign:
    """The campaign of a round as far as it has come: ask again when an act's last
    question is scored, for what the act taught and the line into the next. `board` says
    how many of the round's first questions the client plays, when that is all it will
    play: only those then decide what is finished. An empty
    `key` for a round without a campaign. 404 `round_not_found`."""
    return await service.campaign(round_oid, board)


@router.get("/rounds/{round_id}", dependencies=[Depends(round_rate_limit)])
async def get_round_state(round_oid: RoundObjectIdDep, service: RoundServiceDep) -> GameRoundState:
    """Read a round back to play on, e.g. after the game was closed: its cards, the results
    of the answered questions (never the key of an open one), the 50/50s used and the
    charges and streak. Restarts the round's expiry. 404 `round_not_found`."""
    return await service.round_state(round_oid)


@router.put("/rounds/{round_id}/device")
async def save_round_device(
    body: GameRoundSaveRequest, round_oid: RoundObjectIdDep, service: PlayerServiceDep
) -> GameRoundSaveResult:
    """Keep the device's save of the board (its `BoardProgress` JSON, stored as it comes)
    on the round, so a reinstalled game finds it under its player
    (`GET /players/{player_id}/rounds`). Replaces the last save and restarts the round's
    expiry. 404 `round_not_found`."""
    return await service.save_device(round_oid, body.progress)


@router.delete("/rounds/{round_id}/device", status_code=204)
async def forget_round_device(round_oid: RoundObjectIdDep, service: PlayerServiceDep) -> None:
    """Drop the device's save of the board (a game finished or deleted on the device), so
    a reinstalled game doesn't list it. The round stays; 404 `round_not_found`."""
    await service.forget_device(round_oid)


@router.post("/rounds/{round_id}/batches")
async def next_round_batch(
    body: GameRoundBatchRequest, round_oid: RoundObjectIdDep, service: RoundServiceDep
) -> GameCardBatch:
    """The round's next questions, none already in it; asking for an existing batch
    returns it again, without a question held or edited since."""
    return await service.next_batch(round_oid, body.batch_index, body.count)


@router.post("/rounds/{round_id}/answers")
async def answer_round_question(
    body: GameAnswerRequest, round_oid: RoundObjectIdDep, service: AnswerServiceDep
) -> GameCardAnswerResult:
    """Answer one question of a round, once: the outcome of that answer, the review and
    the resolved flow. The same answer again repeats the result; another one is 409
    `already_answered`; a question held since it entered the round is 422
    `question_not_playable`."""
    return await service.answer(round_oid, body.question_id, body.answer_index)


@router.get("/rounds/{round_id}/answers/{question_id}")
async def get_round_answer(
    question_id: QuestionIdPath, round_oid: RoundObjectIdDep, service: AnswerServiceDep
) -> GameCardAnswerResult:
    """The answer the round recorded for a question (404 `question_not_answered`). Like
    the answer itself, it makes up what a lost response may have left undone: it marks the
    question learned and grants a secret crate's Reveal charge (both idempotent)."""
    return await service.recorded_answer(round_oid, question_id)


@router.get("/rounds/{round_id}/highlights/{question_id}")
async def get_round_highlights(
    question_id: QuestionIdPath, round_oid: RoundObjectIdDep, service: AnswerServiceDep
) -> GameHighlights:
    """The keywords of a question in this round, at any time (the game decides when to
    show them): phrases the client finds and highlights in what it shows, by the rule
    `GameHighlights` describes. Before the round scored the question (a multi-select
    question: before its scoring pick) `scope` is `context`: only phrases that add
    context and never point at the correct answer. Once scored it is `full`, every
    keyword. 404 `round_not_found`, `question_not_in_round`."""
    return await service.highlights(round_oid, question_id)


@router.post("/rounds/{round_id}/fifty-fifty")
async def use_round_fifty_fifty(
    body: GameFiftyFiftyRequest, round_oid: RoundObjectIdDep, service: AnswerServiceDep
) -> GameFiftyFiftyResult:
    """Remove two random wrong answers (tools) from an unanswered question; 422
    `question_not_playable` for one held since it entered the round."""
    return await service.fifty_fifty(round_oid, body.question_id)


@router.post("/rounds/{round_id}/reveal")
async def use_round_reveal(
    body: GameRevealRequest, round_oid: RoundObjectIdDep, service: AnswerServiceDep
) -> GameRevealResult:
    """Show one correct answer of a question not scored yet (one not picked yet on a
    multi-select question) and use a Reveal charge, which a correct answer on a secret
    crate earns. Asking again repeats the result. 409 `no_reveal_charges` without a
    charge, `already_answered` once scored; 422 `question_not_playable` for one held
    since it entered the round. A revealed question is never learned and leaves the
    streak as it is."""
    return await service.reveal(round_oid, body.question_id)


@router.post("/rounds/{round_id}/questions")
async def add_round_question(
    body: GameRoundQuestionRequest, round_oid: RoundObjectIdDep, service: RoundServiceDep
) -> GameCardRoundQuestion:
    """Add a served question (a search result) to the round. 404 `question_not_found`
    for an unknown id, 422 `question_not_playable` for one the game does not serve, 409
    `question_changed` for one the round has from before it was edited."""
    return await service.add_question(round_oid, body.question_id)


@router.get("/questions")
async def list_questions(
    service: BrowseServiceDep,
    count: Count = 10,
    section: Section = None,
    assessment_type: AssessmentType = None,
    shuffle: bool = True,
    kind: Kind = "",
    max_answers: MaxAnswers = 4,
) -> GameCardList:
    """Served questions without their answer keys. To play, start a round."""
    return await service.list_questions(count, section, assessment_type, shuffle, kind, max_answers)


@router.get("/questions/{question_id}")
async def get_question(
    question_id: QuestionIdPath, service: BrowseServiceDep, max_answers: MaxAnswers = 4
) -> GameCard:
    return await service.get_question(question_id, max_answers)


# The counts below take the round's `assessment_type`, `kind`, `max_answers`, `player_id`
# and `new_only`: a question is counted only where a round with the same fields would
# serve it.


async def get_scope(
    service: PlayerServiceDep,
    assessment_type: AssessmentType = None,
    kind: Kind = "",
    max_answers: MaxAnswers = 4,
    player_id: PlayerIdQuery = "",
    new_only: bool = False,
) -> Scope:
    """The served questions a count route counts: the round fields from the query."""
    scope = Scope(assessment_type or "", kind, max_answers)
    return await service.scope_for(scope, player_id, new_only)


ScopeDep = Annotated[Scope, Depends(get_scope)]


@router.put("/questions/{question_id}/flag", dependencies=[Depends(round_rate_limit)])
async def flag_question(
    question_id: QuestionIdPath, body: GameFlagRequest, service: FlagServiceDep
) -> GameFlag:
    """Mark what the game shows for a question as needing a review (unclear, doubtful) or an
    update (wrong, outdated), with the parts it is about and a note. A player has one mark
    per question; a new one replaces it. 404 `question_not_found`."""
    return await service.put(question_id, body)


@router.delete("/questions/{question_id}/flag", status_code=204, dependencies=[Depends(round_rate_limit)])
async def unflag_question(
    question_id: QuestionIdPath,
    service: FlagServiceDep,
    player_id: Annotated[str, Query(pattern=PLAYER_ID_PATTERN)],
) -> None:
    """Take the player's mark back; nothing happens without one."""
    await service.remove(question_id, player_id)


@router.get("/sections")
async def list_sections(service: BrowseServiceDep, scope: ScopeDep) -> GameSectionList:
    return GameSectionList(items=await service.sections(scope))


@router.get("/objectives")
async def list_objectives(service: BrowseServiceDep, scope: ScopeDep) -> GameObjectiveList:
    """The objective catalog with how many served questions each objective has."""
    return await service.objectives(scope)


@router.get("/problems")
async def list_problems(service: BrowseServiceDep, scope: ScopeDep) -> GameProblemList:
    """The vault's problem groups in its order, with how many served questions each lists:
    key, title, order, crate colour and the map domain that places it (a problem's summary
    and synthesis name the fix). Send a key as `problem` to start a round of them, with the
    domain and `campaign` for its part of the domain's campaign."""
    return await service.problems(scope)


@router.get("/capability-map")
async def get_capability_map(service: BrowseServiceDep, scope: ScopeDep) -> GameCapabilityMap:
    """The capability map of the vault: domains, their capabilities with the problems
    under each (crate colour and served questions, counted like `/problems`), how the
    domains depend on each other, the principles the problems rest on and the questions two
    problems share. It places each problem under the capability that fixes it, so show it
    outside play, never while a question it covers is unanswered. Empty lists before the
    first push of a map."""
    return await service.capability_map(scope)


@router.get("/routes/{chapter}")
async def get_chapter_route(
    chapter: Annotated[str, Path(max_length=64)], service: BrowseServiceDep, scope: ScopeDep
) -> GameChapterRoute:
    """A chapter's route through its problems (a chapter key of `/story`): the stations
    (problems with served questions in the chapter, counted like `/problems`) in walking
    order, the reviewed relations between them with their `why`, and the passages to the
    same problems in other chapters. The relations name fixes, so show the route outside
    play, like the capability map. 404 `chapter_not_found` for an unknown key."""
    return await service.route(chapter, scope)


@router.get("/tags")
async def list_tags(service: BrowseServiceDep, scope: ScopeDep) -> GameTagList:
    """The vault's tags of served questions, with counts. Send one as `tag` to start a
    round of them."""
    return await service.tags(scope)


@router.get("/story")
async def get_story(service: BrowseServiceDep, scope: ScopeDep) -> GameStory:
    """The company, its chapters and stages with their served question counts. The
    developer exam has no chapters, so its counts are all 0."""
    return await service.story(scope)


@router.get("/players/{player_id}/learned", dependencies=[Depends(round_rate_limit)])
async def get_learned(player_id: PlayerIdPath, service: PlayerServiceDep) -> GameLearned:
    """How many questions the player has learned (a correct scored answer in one of their
    rounds), in all and per exam. A player nobody has seen has learned none."""
    return await service.learned_counts(player_id)


@router.get("/players/{player_id}/rounds", dependencies=[Depends(round_rate_limit)])
async def list_saved_rounds(
    player_id: PlayerIdPath,
    service: PlayerServiceDep,
    limit: Annotated[int, Query(ge=1, le=SAVED_ROUNDS_LIMIT)] = 20,
) -> GameSavedRoundList:
    """The player's rounds a device saved, with the last save of each, the most recently
    saved first: how a reinstalled game takes its boards up again (then
    `GET /rounds/{round_id}` reads each back). Rounds expire as always, 30 days after they
    were last played."""
    return await service.saved_rounds(player_id, limit)


@router.post("/players/{player_id}/learned/reset", dependencies=[Depends(round_rate_limit)])
async def reset_learned(
    player_id: PlayerIdPath, body: GameLearnedResetRequest, service: PlayerServiceDep
) -> GameLearned:
    """Forget what the player learned, of one exam (`kind`) or every exam, so "new only"
    rounds serve those questions again. Returns what is still learned."""
    return await service.reset_learned(player_id, body.kind)


@search_router.get("/game-questions")
async def search_cards(
    service: CardSearchDep,
    q: SearchText,
    section: Annotated[str, Query(max_length=200)] = "",
    assessment_type: Annotated[str, Query(max_length=100)] = "",
    limit: Limit = 5,
    kind: Kind = "",
    max_answers: MaxAnswers = 4,
) -> GameCardList:
    """Served questions matching `q`, best first, without their answer key. To play one,
    add it to a round with `POST /v2/game/rounds/{round_id}/questions`."""
    return await service.search(
        q,
        section=section,
        assessment_type=assessment_type,
        limit=limit,
        kind=kind,
        max_answers=max_answers,
    )


@search_router.post("/game-questions")
async def search_cards_by_body(service: CardSearchDep, body: GameSearchRequest) -> GameCardList:
    """`GET /v2/search/game-questions` with the fields in a JSON body."""
    return await service.search(
        body.q,
        section=body.section,
        assessment_type=body.assessment_type,
        limit=body.limit,
        kind=body.kind,
        max_answers=body.max_answers,
        player_id=body.player_id,
    )
