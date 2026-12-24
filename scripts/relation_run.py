"""What `propose_relations.py` and `propose_prerequisites.py` do the same way with
`Wiki/relations.json`: read it, ask the model about many things at once, take up the new
edges and write the file."""

import asyncio
import datetime
import os
from collections.abc import Awaitable, Callable, Sequence

from claude_exam.api.llm.service import InterrogationService
from claude_exam.cli.session import open_llm
from claude_exam.knowledge import relations as kr
from qlib.relations import RELATIONS_REL, load_relations, write_relations_file


def read_relations(vault: str) -> dict | None:
    """The vault's relations (empty ones without a file); None, with the reasons printed,
    for a file that does not read."""
    current, errors = load_relations(vault)
    if errors:
        print("\n".join(errors))
        return None
    return current or {"hubs": [], "objectives": [], "extra": {}}


async def ask_each[T, R](
    items: Sequence[T], ask: Callable[[InterrogationService, T], Awaitable[R]], concurrency: int
) -> list[R | BaseException]:
    """`ask(llm, item)` for every item, at most `concurrency` at once: the results in order,
    an exception in the place of one that failed."""
    gate = asyncio.Semaphore(concurrency)

    async def one(llm: InterrogationService, item: T) -> R:
        async with gate:
            return await ask(llm, item)

    async with open_llm() as llm:
        return await asyncio.gather(*(one(llm, item) for item in items), return_exceptions=True)


def take_up(
    existing: list[dict], proposed: list[dict], name: Callable[[dict], str], redundant: Callable[[dict], str]
) -> list[dict]:
    """`existing` with the `proposed` edges that keep the rules (`relations.merge`); says
    which were dropped (`name`) and which a longer path implies (`redundant`)."""
    merged, dropped = kr.merge(existing, proposed)
    for e, why in dropped:
        print(f"DROPPED  {name(e)}: {why}")
    for e in kr.redundant_requires(merged):
        print(f"REDUNDANT {redundant(e)} (a longer path implies it; consider deleting it)")
    return merged


def write_side(vault: str, current: dict, side: str, merged: list[dict], write: bool, **extra) -> None:
    """Stores `merged` as one `side` of the file ("hubs" or "objectives"), with `extra` top
    keys, when `write`."""
    if not write:
        print("nothing written (add --write)")
        return
    current[side] = [{**e, "extra": e.get("extra", {})} for e in merged]
    current["extra"] = {**current["extra"], "updated": datetime.date.today().isoformat(), **extra}
    write_relations_file(os.path.join(vault, RELATIONS_REL), current)
    print(f"written: {RELATIONS_REL} (review the proposed ones, then build_wiki.py and push_findings.py)")
