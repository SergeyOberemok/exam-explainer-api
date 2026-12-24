import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pymongo import AsyncMongoClient

from claude_exam.api.core.config import get_settings
from claude_exam.api.core.errors import install_error_handlers
from claude_exam.api.core.logging_config import configure_logging
from claude_exam.api.evaluation.router import router as evaluate_router
from claude_exam.api.findings.router import router as findings_router
from claude_exam.api.game.flag_router import router as flag_router
from claude_exam.api.game.router import router as game_v2_router
from claude_exam.api.game.router import search_router as search_v2_router
from claude_exam.api.indexes import ensure_indexes
from claude_exam.api.ingest.router import router as ingest_router
from claude_exam.api.llm.providers import build_llm
from claude_exam.api.llm.providers.ica.router import router as ica_router
from claude_exam.api.llm.providers.ica.service import IcaInterrogationService
from claude_exam.api.pipeline.jobs import JobRepository
from claude_exam.api.pipeline.router import router as examination_router
from claude_exam.api.questions.router import router as questions_router
from claude_exam.api.questions.search_router import router as search_router

API_VERSION_PREFIX = "/v1"
# /v2/game serves the composed questions (`compose.py`). /v1 is left with the study search
# (`/v1/search/questions`), which the vault skills call.
API_V2_PREFIX = "/v2"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    app.state.api_key = settings.api_key
    mongo: AsyncMongoClient = AsyncMongoClient(settings.database_url)
    llm = build_llm(settings)
    try:
        app.state.async_mongo_client = mongo
        db = mongo.get_default_database()
        await ensure_indexes(db)
        # Background jobs die with their process: fail those whose heartbeat went quiet.
        await JobRepository.from_db(db).fail_stale()
        # Serializes simplification jobs within this process (limits ICA 429s).
        app.state.simplification_lock = asyncio.Semaphore(1)
        app.state.pipeline_concurrency = settings.pipeline_concurrency
        app.state.llm = llm
        # The `/ica` routes reach the same client directly (assistants and agents).
        app.state.ica_client = llm.client if isinstance(llm, IcaInterrogationService) else None
        yield
    finally:
        await llm.aclose()
        await mongo.close()


app = FastAPI(lifespan=lifespan)
install_error_handlers(app)

# The game and search routes are versioned: a shipped Unity build can't be updated, so a
# breaking change gets a new prefix.
app.include_router(search_router, prefix=API_VERSION_PREFIX)
app.include_router(game_v2_router, prefix=API_V2_PREFIX)
app.include_router(search_v2_router, prefix=API_V2_PREFIX)
# Before the routes with an id in the place of "flags".
app.include_router(flag_router)
app.include_router(ingest_router)
app.include_router(examination_router)
app.include_router(evaluate_router)
app.include_router(ica_router)
app.include_router(questions_router)
app.include_router(findings_router)

# The prompt evaluation page over the /evaluate routes: the build of `frontend/` (not tracked;
# `npm run build`). The directory is created when missing so the API starts, and the page
# answers 404 instead of failing, on a checkout without a build.
EVALUATE_UI = Path(__file__).parent / "static" / "evaluate"
EVALUATE_UI.mkdir(parents=True, exist_ok=True)
app.frontend("/evaluate/ui", directory=EVALUATE_UI)
