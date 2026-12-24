"""What the game shows outside a round, without answer keys: cards, and the counts of what a
round with the same scope (assessment type, exam and answer limit) would serve
(`card_repository.served_query`)."""

from dataclasses import replace

from claude_exam.api.catalogs.objectives import OBJECTIVES
from claude_exam.api.catalogs.patterns import is_pattern
from claude_exam.api.catalogs.scenarios import BY_KEY, SCENARIOS, STAGES
from claude_exam.api.catalogs.themes import ShownTheme, shown
from claude_exam.api.findings.schemas import MAP_ROOT
from claude_exam.api.game import errors
from claude_exam.api.game.card_findings import FindingsIndex, game_pattern
from claude_exam.api.game.card_repository import Scope, card_query
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.domain import (
    dedupe,
)
from claude_exam.api.game.schemas import (
    GameCapability,
    GameCapabilityDomain,
    GameCapabilityMap,
    GameCard,
    GameCardList,
    GameChapter,
    GameChapterRoute,
    GameDomainRelation,
    GameListedProblem,
    GameMapProblem,
    GameObjective,
    GameObjectiveList,
    GamePrincipleLink,
    GameProblemList,
    GameRouteLink,
    GameRoutePassage,
    GameRouteStation,
    GameSharedProblems,
    GameStage,
    GameStory,
    GameTag,
    GameTagList,
)
from claude_exam.api.game.walks import Walks
from claude_exam.api.questions.domain import GAME_MAX_ANSWERS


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


def game_tag(key: str, count: int) -> GameTag:
    """A tag with its count; a `pattern/*` one also with its title and icon."""
    if not is_pattern(key):
        return GameTag(key=key, count=count)
    pattern = game_pattern(key)
    return GameTag(key=key, count=count, title=pattern.title, icon=pattern.icon)


class BrowseService:
    def __init__(self, data: GameData) -> None:
        self.data = data
        self.cards = data.cards
        self.walks = Walks(data)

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
        return GameCardList(items=await self.data.show(dedupe(docs, "question_id")), total=total)

    async def get_question(self, question_id: str, max_answers: int = GAME_MAX_ANSWERS) -> GameCard:
        doc = await self.cards.get(question_id, max_answers)
        if doc is None:
            raise errors.QuestionNotFound()
        return (await self.data.show([doc]))[0]

    async def sections(self, scope: Scope = Scope()) -> list[str]:
        return sorted(s for s in await self.cards.sections(scope) if s)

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
        index = await self.data.index()
        served = set(await self.cards.served_ids(scope))
        stored = await self.data.capability_map()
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
        stored = await self.data.capability_map()
        if not stored:
            return GameCapabilityMap()
        index = await self.data.index()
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

    async def route(self, chapter: str, scope: Scope = Scope()) -> GameChapterRoute:
        """A chapter's route through its problems (`knowledge/routes.py`). The walk, each
        station's tier and stage come from `walk` (stable across clients); the counts,
        passages and links from the questions `scope` serves, and a station with none of
        them is left out. 404 `chapter_not_found` for a key no chapter has; a chapter
        without served questions has no stations."""
        if chapter not in BY_KEY:
            raise errors.ChapterNotFound()
        index = await self.data.index()
        route = (await self.walks.routes(scope, index))[chapter]
        counts = {s.key: s.count for s in route.stations}
        stations = [
            replace(s, count=counts[s.key])
            for s in await self.walks.stations(chapter, scope, index)
            if s.key in counts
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
        index = await self.data.index()
        served = set(await self.cards.served_ids(scope))
        counts: dict[str, int] = {}
        for qid, tags in index.tags.items():
            if qid in served:
                for t in set(tags):
                    counts[t] = counts.get(t, 0) + 1
        return GameTagList(items=[game_tag(k, counts[k]) for k in sorted(counts)])

    async def _theme(self) -> ShownTheme:
        """The company and chapter texts to show (`themes.shown`)."""
        return shown(await self.data.findings.load_theme() if self.data.findings is not None else None)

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
