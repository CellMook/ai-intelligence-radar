"""Keep tests hermetic with respect to a developer's local `.env`.

Settings load from `.env` by design, so a machine that has a real model endpoint
(or a real API token, or a non-loopback bind) configured must not leak it into
tests. The autouse fixture disables dotenv loading entirely for the test run;
the explicit env overrides remain as a second line of defense, and individual
tests override what they need after this fixture runs.
"""

import pytest

from app.config import Settings, get_settings
from app.graph.workflow import clear_graph_cache

HERMETIC_ENV = {
    "AIHOT_ENABLED": "false",
    "LLM_ENABLED": "false",
    "EMBEDDING_ENABLED": "false",
    "EMBEDDING_MODEL": "",
    "GITHUB_TOKEN": "",
    "API_TOKEN": "",
    "FETCH_PROXY": "",
}


@pytest.fixture(autouse=True)
def hermetic_settings(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # no test ever reads .env
    for key, value in HERMETIC_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    # A production configs/users.yaml would hand real tokens to tests.
    monkeypatch.setenv("USERS_CONFIG", str(tmp_path / "no-users.yaml"))
    clear_graph_cache()
    get_settings.cache_clear()
    yield
    clear_graph_cache()
    get_settings.cache_clear()
