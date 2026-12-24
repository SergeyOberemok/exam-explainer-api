"""The game's themes: every text that names the company the story is set in, one JSON file
per theme beside this module, so the setting can be swapped without touching the game.

A theme (`Theme`) holds the company, each chapter's text (`scenario_catalog.CHAPTERS` has
the structure) and, per campaign, the frame texts around its questions. What a campaign
plays (path, doors, question hashes) is in `data/campaigns/<domain>-<kind>.json` and names
no company. An act's texts are kept by the act's key (its first problem hub), so they
cannot slip to another act when the order of the acts changes.

`DEFAULT` is the built-in theme: `scenario_catalog` reads `COMPANY` and `SKIN` from it, the
study vault is written with it, and the game shows it until another one is loaded.
`scripts/write_theme.py` drafts a theme with ICA, `scripts/load_campaign.py --theme KEY`
makes it the one the game shows. This module imports nothing of the app.
"""

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

FOLDER = Path(__file__).resolve().parent
DEFAULT = "copperline"
KEY = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChapterTexts(_Strict):
    title: str
    district: str
    intro: str
    outro: str


class ActTexts(_Strict):
    title: str
    intro: str
    outro: str


class AloneTexts(_Strict):
    intro: str
    outro: str


class MeterTexts(_Strict):
    name: str
    # From best to worst.
    levels: list[str]


class Endings(_Strict):
    good: str
    mixed: str
    bad: str


class ShortTexts(_Strict):
    """The texts of a campaign played in part (`knowledge.campaign.short_campaign`), true
    whichever of its problems the player picked."""

    status: Literal["proposed", "approved"] = "proposed"
    opening: str
    endings: Endings
    # By problem key: for each problem that shares an act, its own act texts.
    parts: dict[str, ActTexts] = {}
    # By act key: the texts of an act played whole but without its neighbours.
    acts: dict[str, AloneTexts] = {}
    ica: dict | None = None
    # The model call that wrote `acts`.
    acts_ica: dict | None = None


class CampaignTexts(_Strict):
    status: Literal["proposed", "approved"] = "proposed"
    title: str
    goal: str
    opening: str
    meter: MeterTexts
    # By act key.
    acts: dict[str, ActTexts]
    # The line read after an act, on the way to the next; by the key of the act it closes.
    bridges: dict[str, str]
    endings: Endings
    # None only for a campaign of one problem, which can't be played in part.
    short: ShortTexts | None = None
    # The model call that wrote it.
    ica: dict | None = None


class Theme(_Strict):
    key: str
    status: Literal["proposed", "approved"] = "proposed"
    company: str
    intro: str
    chapters: dict[str, ChapterTexts]
    # By `campaign_key`.
    campaigns: dict[str, CampaignTexts] = {}


def campaign_key(domain: str, kind: str) -> str:
    return f"{domain}-{kind}"


def path_of(key: str) -> Path:
    if not KEY.fullmatch(key):
        raise ValueError(f"a theme key is kebab-case, not {key!r}")
    return FOLDER / f"{key}.json"


def theme_keys() -> list[str]:
    return sorted(p.stem for p in FOLDER.glob("*.json"))


def load_theme(key: str = DEFAULT) -> Theme:
    """The theme of a file. ValueError for a bad key or file, FileNotFoundError without one."""
    theme = Theme.model_validate_json(path_of(key).read_text(encoding="utf-8"))
    if theme.key != key:
        raise ValueError(f"{key}.json holds the theme {theme.key!r}")
    return theme


def save_theme(theme: Theme, path: Path | None = None) -> Path:
    path = path or path_of(theme.key)
    text = theme.model_dump_json(indent=2, exclude_none=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


class ShownTheme(BaseModel):
    """What `game_theme` holds: a theme without its campaign texts, which are in the
    stored campaigns."""

    key: str
    company: str
    intro: str
    chapters: dict[str, ChapterTexts]


def shown(stored: dict | None) -> ShownTheme:
    """The theme to show for a stored `game_theme` document (None: the built-in one). A
    chapter added since the theme was loaded has the built-in theme's text."""
    built_in = _built_in()
    if not stored:
        return built_in
    theme = ShownTheme.model_validate(stored)
    return theme.model_copy(update={"chapters": {**built_in.chapters, **theme.chapters}})


@lru_cache
def _built_in() -> ShownTheme:
    return ShownTheme.model_validate(load_theme(DEFAULT).model_dump())


def _texts(value: object, where: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _texts(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for n, v in enumerate(value, 1):
            yield from _texts(v, f"{where}.{n}")


def names_of(text: str, companies: Iterable[str]) -> list[str]:
    return [c for c in companies if c and re.search(rf"\b{re.escape(c)}\b", text, re.IGNORECASE)]


def theme_errors(
    theme: Theme,
    chapters: Iterable[str],
    campaigns: Mapping[str, list[str]],
    other_companies: Iterable[str] = (),
    parts: Mapping[str, list[str]] | None = None,
) -> list[str]:
    """What keeps a theme from being played (empty when it is complete). `campaigns`: the
    act keys, in play order, of every campaign the game has, by `campaign_key`. `parts`:
    the problems that share an act, of every campaign that can be played in part."""
    errors = []
    wanted = set(chapters)
    if missing := wanted - set(theme.chapters):
        errors.append(f"no text for the chapters {', '.join(sorted(missing))}")
    if unknown := set(theme.chapters) - wanted:
        errors.append(f"unknown chapters {', '.join(sorted(unknown))}")
    for key, acts in campaigns.items():
        texts = theme.campaigns.get(key)
        if texts is None:
            errors.append(f"no texts for the campaign {key}")
            continue
        if set(texts.acts) != set(acts):
            errors.append(
                f"{key}: its acts are {', '.join(acts)}, the theme has texts for {', '.join(texts.acts) or 'none'}"
            )
        # Written on the way to one particular act, so a new order needs new lines.
        if list(texts.bridges) != list(acts[:-1]):
            errors.append(f"{key}: needs one bridge after each act but the last, in play order")
    for key, hubs in (parts or {}).items():
        texts = theme.campaigns.get(key)
        if texts is None:
            continue
        if texts.short is None:
            errors.append(f"{key}: no short texts, for a player who picks some of its problems")
        elif set(texts.short.parts) != set(hubs):
            errors.append(f"{key}: its short texts need parts for {', '.join(hubs) or 'no problem'}")
        if texts.short is not None and set(texts.short.acts) != set(campaigns[key]):
            errors.append(f"{key}: its short texts need every act alone: {', '.join(campaigns[key])}")
    if unknown := set(theme.campaigns) - set(campaigns):
        errors.append(f"texts for unknown campaigns {', '.join(sorted(unknown))}")
    skip = {"key", "status"}
    data = theme.model_dump(
        exclude={
            "campaigns": {"__all__": {"ica": True, "status": True, "short": {"ica", "acts_ica", "status"}}}
        }
    )
    for where, text in _texts({k: v for k, v in data.items() if k not in skip}):
        if not text.strip():
            errors.append(f"{where} is empty")
        if named := names_of(text, other_companies):
            errors.append(f"{where} names another theme's company ({', '.join(named)})")
    return errors
