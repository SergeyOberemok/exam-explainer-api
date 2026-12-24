"""What a round keeps of the request that started it (`filters` on the round document), so
its later batches, counts and campaign draw from the same questions."""

from typing import TypedDict

from claude_exam.api.game.schemas import GameRoundRequest
from claude_exam.api.questions.domain import game_max_answers


class RoundFilters(TypedDict, total=False):
    """As stored: a round of an older version lacks the fields added since, so each is read
    with `.get`. Empty strings mean "any"."""

    section: str
    assessment_type: str
    objective: str
    scenario: str
    stage: str
    ordered: bool
    # "route" or "story" (`walks.is_route_walk`).
    walk: str
    problem: str
    problems: list[str]
    domain: str
    tag: str
    # One exam and the client's answer limit, so the batches stay in both.
    kind: str
    max_answers: int
    # Whose round it is (their correct answers are learned), and whether it leaves out
    # what they learned before.
    player: str
    new_only: bool
    guide: bool
    # A round with no questions of its own (the game's freeflow).
    empty: bool
    # Resolved when the round starts, from the vault's findings as they stood then:
    # the only question ids allowed (a problem, domain or tag round),
    ids: list[str]
    # the problems an ordered round walks,
    walk_problems: list[str]
    # the problems picked for a short campaign,
    picked: list[str]
    # and, when the domain has one, that it is a campaign, on a board of this size.
    campaign: bool
    board_size: int


def stored_filters(round_doc: dict) -> RoundFilters:
    """The filters a stored round (or its layout) keeps."""
    return round_doc.get("filters") or {}


def filters_of(body: GameRoundRequest) -> RoundFilters:
    """The filters a request asks for, before anything is resolved (`RoundService`)."""
    if body.empty:
        return {
            "empty": True,
            "kind": "",
            "max_answers": game_max_answers(body.max_answers),
            "player": body.player_id,
            "guide": body.guide,
        }
    return {
        "section": body.section,
        "assessment_type": body.assessment_type,
        "objective": body.objective,
        "scenario": body.scenario,
        "stage": body.stage,
        "ordered": body.ordered,
        "walk": "route" if body.walk == "route" else "story",
        "problem": body.problem,
        "problems": [key for key in body.problems if key],
        "domain": body.domain,
        "tag": body.tag,
        "kind": body.kind,
        "max_answers": game_max_answers(body.max_answers),
        "player": body.player_id,
        "new_only": bool(body.new_only and body.player_id),
        "guide": body.guide,
    }


def is_route_walk(filters: RoundFilters) -> bool:
    """True for a round that walks chapter routes (`ordered`, `walk: "route"`, and a
    chapter or problems to walk): its entries hold each question's station."""
    return bool(
        filters.get("ordered")
        and filters.get("walk") == "route"
        and (filters.get("scenario") or filters.get("walk_problems"))
    )


def is_ordered(filters: RoundFilters) -> bool:
    """True for a round served in story order rather than at random."""
    return bool(
        filters.get("ordered")
        and (filters.get("scenario") or filters.get("stage") or filters.get("walk_problems"))
    )
