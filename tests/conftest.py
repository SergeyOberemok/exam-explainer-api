import pytest
from fakes import FakeCollection, FakeStore

from claude_exam.api.dependencies import (
    get_async_campaigns_collection,
    get_async_capability_map_collection,
    get_async_case_collection,
    get_async_explainer_collection,
    get_async_decomposition_collection,
    get_async_entity_catalog_collection,
    get_async_game_question_collection,
    get_async_game_theme_collection,
    get_async_knowledge_relations_collection,
    get_async_learned_collection,
    get_async_learned_resets_collection,
    get_async_objectives_collection,
    get_async_problem_colours_collection,
    get_async_problems_collection,
    get_async_question_findings_collection,
    get_async_story_collection,
)
from claude_exam.api.main import app
from claude_exam.api.pipeline import hold
from claude_exam.api.security import ALL_RATE_LIMITS


@pytest.fixture(autouse=True)
def every_step_on(monkeypatch):
    """Tests run every pipeline step, whatever `PIPELINE_DISABLED_STEPS` the machine sets;
    a test of the switch sets `hold.DISABLED` itself."""
    monkeypatch.setattr(hold, "DISABLED", frozenset())


@pytest.fixture(autouse=True)
def fresh_app_state():
    """Rate-limit counters and the API key live on module/app state; reset them per test.
    No question is tagged with objectives or has a story record unless a test supplies
    the collection, and the vault has pushed no findings (nor relations)."""
    for limiter in ALL_RATE_LIMITS:
        limiter.reset()
    app.state.api_key = None
    app.dependency_overrides[get_async_objectives_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_story_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_decomposition_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_game_question_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_problems_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_problem_colours_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_question_findings_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_capability_map_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_campaigns_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_game_theme_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_case_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_explainer_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_entity_catalog_collection] = lambda: FakeCollection([])
    app.dependency_overrides[get_async_knowledge_relations_collection] = lambda: FakeCollection([])
    # Nobody has learned anything; a test that plays as a player supplies one store.
    app.dependency_overrides[get_async_learned_collection] = lambda: FakeStore()
    app.dependency_overrides[get_async_learned_resets_collection] = lambda: FakeStore()
    yield
    app.state.api_key = None
    app.dependency_overrides.clear()
