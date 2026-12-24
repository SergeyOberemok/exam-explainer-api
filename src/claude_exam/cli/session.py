"""The connections of a script, closed when it is done, and how it starts."""

import asyncio
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

from pymongo import AsyncMongoClient, MongoClient
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.database import Database

from claude_exam.api.core.config import database_url, get_settings
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.service import InterrogationService


@asynccontextmanager
async def open_database(url: str | None = None) -> AsyncGenerator[AsyncDatabase]:
    """The database of `url` (None: `DATABASE_URL`, else `.env`)."""
    client: AsyncMongoClient = AsyncMongoClient(database_url(url))
    try:
        yield client.get_default_database()
    finally:
        await client.close()


def sync_database(url: str | None = None) -> Database:
    """The same for a script without `async`; the process's end closes it."""
    return MongoClient(database_url(url)).get_default_database()


@asynccontextmanager
async def open_llm() -> AsyncGenerator[InterrogationService]:
    """The configured model provider."""
    llm = build_llm(get_settings())
    try:
        yield llm
    finally:
        await llm.aclose()


def run(main: Callable[[list[str]], Awaitable[int] | int]) -> None:
    """Runs a script's `main(argv)` and exits with its code. Its output is UTF-8 also in a
    Windows console, whose own encoding lacks many characters of the questions."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    code = main(sys.argv[1:])
    sys.exit(code if isinstance(code, int) else asyncio.run(code))
