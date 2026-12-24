import pytest

from claude_exam.api.core.dependencies import get_database
from claude_exam.api.core.security import ALL_RATE_LIMITS
from claude_exam.api.main import app
from claude_exam.api.pipeline import switches
from fakes import DB


@pytest.fixture(autouse=True)
def every_step_on(monkeypatch):
    """Tests run every pipeline step, whatever `PIPELINE_DISABLED_STEPS` the machine sets;
    a test of the switch sets `switches.DISABLED` itself."""
    monkeypatch.setattr(switches, "DISABLED", frozenset())


@pytest.fixture(autouse=True)
def fresh_app_state():
    """Rate-limit counters and the API key live on module/app state; reset them per test.
    The database is empty unless a test supplies a collection (`DB[collections.X]`)."""
    for limiter in ALL_RATE_LIMITS:
        limiter.reset()
    app.state.api_key = None
    DB.clear()
    app.dependency_overrides[get_database] = lambda: DB
    yield
    app.state.api_key = None
    app.dependency_overrides.clear()
