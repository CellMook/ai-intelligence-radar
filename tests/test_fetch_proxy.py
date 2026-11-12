"""FETCH_PROXY plumbing: one setting, applied to source traffic only.

The proxy value itself is deployment-side (any local client exposing HTTP or
SOCKS5). What these tests pin down is the wiring: the setting reaches every
source's httpx client, empty means direct, and the model/embedding endpoints
stay off the proxy — they talk to a local server, and routing localhost
through an overseas exit is a bug, not a feature.
"""

from pathlib import Path

import httpx
import pytest

from app.config import get_settings
from app.sources.client import source_client, source_client_kwargs
from app.sources.hackernews import HackerNewsSource


@pytest.fixture()
def clean_env(monkeypatch):
    monkeypatch.delenv("FETCH_PROXY", raising=False)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_direct_by_default(clean_env):
    assert "proxy" not in source_client_kwargs(timeout=5)


def test_configured_proxy_is_trimmed_and_passed_through(clean_env):
    clean_env.setenv("FETCH_PROXY", "  http://127.0.0.1:7890  ")
    get_settings.cache_clear()
    assert source_client_kwargs(timeout=5)["proxy"] == "http://127.0.0.1:7890"


def test_socks_proxy_scheme_is_accepted(clean_env):
    clean_env.setenv("FETCH_PROXY", "socks5://127.0.0.1:1080")
    get_settings.cache_clear()
    # socksio is a declared dependency; constructing a SOCKS client must not raise.
    client = source_client(timeout=5)
    assert client is not None


async def test_source_fetch_actually_builds_its_client_with_the_proxy(clean_env, monkeypatch):
    """End-to-end: env var -> source_client -> the client a real source uses.

    The spy records the kwargs every source asks for and swaps in a
    MockTransport client, so nothing hits the network while the wiring is
    still exercised through the real source code path.
    """
    clean_env.setenv("FETCH_PROXY", "http://127.0.0.1:7890")
    get_settings.cache_clear()

    seen: list[dict] = []
    real_init = httpx.AsyncClient

    class SpyClient(real_init):
        def __init__(self, *args, **kwargs):
            seen.append(dict(kwargs))
            kwargs = {k: v for k, v in kwargs.items() if k != "proxy"}
            kwargs.setdefault("transport", httpx.MockTransport(lambda request: httpx.Response(200, json={"hits": []})))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("app.sources.client.httpx.AsyncClient", SpyClient)

    articles = await HackerNewsSource(query="llm", max_results=5).fetch()
    assert articles == []  # parsed from the mocked empty hit list
    assert seen and all(row.get("proxy") == "http://127.0.0.1:7890" for row in seen)


def test_only_source_traffic_can_be_proxied():
    """Static invariant: nothing outside app/sources/* touches source_client.

    app/llm.py and app/embeddings.py build their own clients against a local
    model server; if someone "unifies" them onto source_client, local model
    calls start going through the deployment's proxy.
    """
    root = Path(__file__).resolve().parent.parent
    for path in (root / "app").rglob("*.py"):
        if "sources" in path.parts:
            continue
        assert "source_client" not in path.read_text(encoding="utf-8"), f"{path} must not use source_client"
