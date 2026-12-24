"""The vault's entity catalog and a question's links to it, as stored (`content/entity_catalog.py`
draws the icons from them)."""

from typing import Literal

from pydantic import BaseModel

EntityKind = Literal["claude", "scene", "action"]


class CatalogEntity(BaseModel):
    """One entity of the vault's entity catalog (`Wiki/entities.json`).

    `claude`: a Claude, Claude API, Claude Code, Agent SDK or MCP thing, drawn with
    `icons[0]` in every question. `scene`: a generic scenario class (a report, a ticket,
    a customer); its `icons` are tried in order, so in a card it gives way to an icon a
    Claude entity holds. `action`: a verb class for the scenario's events."""

    key: str
    name: str
    kind: EntityKind
    # The decomposition type it usually has (`DecompEntityType`; "" for an action).
    type: str = ""
    icons: list[str]
    # Every other name it goes by, matched whole after `text.normalize`.
    aliases: list[str] = []
    summary: str = ""


class EntityCatalog(BaseModel):
    """The vault's entity catalog, whole (`entity_catalog`, one document)."""

    entities: list[CatalogEntity] = []


class EntityLink(BaseModel):
    """A question's cast member (`e*`) or event (`ev*`) linked to a catalog entity.
    `name` is the decomposition name the link was made for: a link whose ref now names
    something else (the question was decomposed again) is ignored."""

    ref: str
    name: str
    key: str
