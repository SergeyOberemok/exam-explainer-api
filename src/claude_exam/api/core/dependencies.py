"""What every feature's dependencies start from: the settings and the database.

The dependencies are `async` though most await nothing: FastAPI sends a sync one through
the thread pool, on every request.
"""

from typing import Annotated

from fastapi import Depends, Request
from pymongo.asynchronous.database import AsyncDatabase

from claude_exam.api.core.config import Settings, get_settings

SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_database(request: Request) -> AsyncDatabase:
    """The app's database (`main.lifespan` opens the one client). Every repository of a
    request is built over it, so tests replace this one dependency."""
    return request.app.state.async_mongo_client.get_default_database()


DatabaseDep = Annotated[AsyncDatabase, Depends(get_database)]
