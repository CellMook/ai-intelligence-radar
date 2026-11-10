"""Keep tests hermetic with respect to a developer's local `.env`.

Settings load from `.env` by design, so a machine that has a real model endpoint
configured must not leak it into tests (that would cause live HTTP calls).
Individual tests override what they need after this fixture runs.
"""

import pytest

from app.config import get_settings
from app.graph.workflow import clear_graph_cache

HERMETIC_ENV = {
    "LLM_ENABLED": "false",
    "EMBEDDING_ENABLED": "false",
    "EMBEDDING_MODEL": "",
    "GITHUB_TOKEN": "",
}


@pytest.fixture(autouse=True)
def hermetic_settings(tmp_path, monkeypatch):
    for key, value in HERMETIC_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    clear_graph_cache()
    get_settings.cache_clear()
    yield
    clear_graph_cache()
    get_settings.cache_clear()
