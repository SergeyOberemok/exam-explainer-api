"""The order a round serves its questions in: at random, in story order, along the chapter
routes or along a campaign."""

from collections.abc import Callable

from claude_exam.api.catalogs.scenarios import BY_KEY, SCENARIOS, STAGES
from claude_exam.api.game.campaigns import Campaigns, campaign_places
from claude_exam.api.game.card_findings import FindingsIndex
from claude_exam.api.game.card_repository import Scope, card_query, story_order
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.domain import (
    MAX_ROUND_QUESTIONS,
    OVERSAMPLE_FACTOR,
    dedupe,
)
from claude_exam.api.game.filters import RoundFilters, is_ordered, is_route_walk
from claude_exam.api.game.schemas import (
    GameWalkStep,
)
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS_LIMIT
from claude_exam.knowledge.routes import Route, Station, chapter_routes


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


class Walks:
    def __init__(self, data: GameData) -> None:
        self.data = data
        self.cards = data.cards
        self.campaigns = Campaigns(data)

    async def routes(self, scope: Scope, index: FindingsIndex) -> dict[str, Route]:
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

    async def stations(self, chapter: str, scope: Scope, index: FindingsIndex) -> list[Station]:
        """A chapter's stations in walk order, the same for every client of `scope`'s exam
        and assessment: built over the widest answer limit and without a player's learned
        questions, so a 4-answer client or a "new only" count does not reorder them."""
        wide = Scope(scope.assessment_type, scope.kind, GAME_MAX_ANSWERS_LIMIT)
        return (await self.routes(wide, index))[chapter].stations

    async def places(
        self, filters: RoundFilters, index: FindingsIndex
    ) -> Callable[[dict], tuple[tuple, str]]:
        """Where a route walk (`walk: "route"`) puts a document: its sort key and the
        station it is walked under. Chapters come in play order (one chapter for a
        `scenario` round); inside one, the question's first station on that chapter's
        route among the round's problems (`walk_problems`, every station for a chapter
        round), then its place in that problem's question list (the vault's teaching
        order), then story order. A question with no station there (no chapter, or in no
        hub) comes after its chapter's stations, by its first problem in vault order."""
        campaign = await self.campaigns.of_round(filters, index)
        if campaign:
            return campaign_places(campaign, index)
        scope = Scope(filters.get("assessment_type") or "", filters.get("kind") or "", GAME_MAX_ANSWERS_LIMIT)
        routes = await self.routes(scope, index)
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

    async def order(
        self, filters: RoundFilters, exclude: list[str], index: FindingsIndex
    ) -> tuple[list[dict], dict[str, str]]:
        """Every document a route walk still has (not in `exclude`), in walk order, and
        the station each is walked under."""
        locate = await self.places(filters, index)
        docs = await self.cards.in_story_order(
            card_query(filters, exclude), index.tiers, lambda d: locate(d)[0]
        )
        return docs, {d["question_id"]: locate(d)[1] for d in docs}

    async def pick(
        self, filters: RoundFilters, exclude: list[str], count: int, index: FindingsIndex
    ) -> tuple[list[dict], dict[str, str]]:
        """Up to `count` documents the filters allow and `exclude` does not hold: the next
        ones in story order (inside a stage, by learning tier) for an ordered story round,
        or along the chapter routes for a route walk, else a random pick. With them, the
        station each is walked under (a route walk only; else {})."""
        query = card_query(filters, exclude)
        if is_ordered(filters):
            if is_route_walk(filters):
                docs, stations = await self.order(filters, exclude, index)
                docs = docs[:count]
                return docs, {d["question_id"]: stations[d["question_id"]] for d in docs}
            return (await self.cards.in_story_order(query, index.tiers))[:count], {}
        docs = await self.cards.sample(query, count * OVERSAMPLE_FACTOR)
        return dedupe(docs, "question_id")[:count], {}

    async def _route_key(self, filters: RoundFilters, index: FindingsIndex) -> Callable[[dict], tuple]:
        """The order of a route walk (`_route_places`)."""
        locate = await self.places(filters, index)
        return lambda d: locate(d)[0]

    async def route_walk(self, chapter: str, scope: Scope) -> tuple[list[Station], list[dict]]:
        """A chapter's stations and every document `scope` serves in it, in the order a
        route round (`walk: "route"`) plays them, keys included: for the study spec
        (`scripts/story_spec.py`), never for a game response."""
        index = await self.data.index()
        filters = {
            "assessment_type": scope.assessment_type,
            "kind": scope.kind,
            "max_answers": scope.max_answers,
            "scenario": chapter,
        }
        key = await self._route_key(filters, index)
        docs = await self.cards.in_story_order(card_query(filters), index.tiers, key)
        return await self.stations(chapter, scope, index), docs
