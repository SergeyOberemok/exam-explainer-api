"""A round played as a campaign: which one, how far it has come, and what it may tell so far."""

from collections.abc import Callable

from claude_exam.api.game.card_findings import FindingsIndex
from claude_exam.api.game.card_repository import story_order
from claude_exam.api.game.cards import GameData
from claude_exam.api.game.domain import (
    MAX_ROUND_QUESTIONS,
)
from claude_exam.api.game.filters import RoundFilters, stored_filters
from claude_exam.api.game.schemas import (
    GameCampaign,
    GameCampaignAct,
    GameCampaignEndings,
    GameCampaignMeter,
)
from claude_exam.knowledge.campaign import short_campaign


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


def campaign_places(campaign: dict, index: FindingsIndex) -> Callable[[dict], tuple[tuple, str]]:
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


class Campaigns:
    def __init__(self, data: GameData) -> None:
        self.data = data
        self.cards = data.cards

    async def of_round(self, filters: RoundFilters, index: FindingsIndex | None = None) -> dict | None:
        """The campaign a round plays, as far as it still fits the bank
        (`current_campaign`), cut to the problems the player picked (`short_campaign`);
        None for any other round."""
        if not filters.get("campaign") or self.data.findings is None:
            return None
        stored = await self.data.findings.load_campaign(
            filters.get("domain") or "", filters.get("kind") or ""
        )
        if not stored:
            return None
        campaign = current_campaign(stored, await self.cards.texts(list(stored.get("hashes") or {})))
        if not filters.get("picked"):
            return campaign
        index = index or await self.data.index()
        return short_campaign(campaign, filters["picked"], index.question_ids)

    async def state(self, doc: dict, playable: list[str], remaining: int) -> GameCampaign:
        """The campaign of a whole round document (`campaign_view`)."""
        filters = stored_filters(doc)
        ids = list(doc.get("question_ids") or [])
        board = filters.get("board_size") or 0
        entries = doc.get("questions") or {}
        # A question added by its id is no crate of the board.
        served = {i for batch in doc.get("batches") or [] for i in batch}
        batched = [i for i in ids if i in served]
        return campaign_view(
            await self.of_round(filters),
            {i: (entries.get(i) or {}).get("station") or "" for i in ids},
            batched,
            set(playable),
            set(doc.get("answers") or {}),
            remaining == 0 or 0 < board <= len(batched),
        )
