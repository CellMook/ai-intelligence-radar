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
from app.security import UnsafeURL, ensure_public_http_url
from app.sources.client import fetch_proxy_configured, source_client, source_client_kwargs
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


# ------------------------------------------------------- SSRF guard vs proxy ---


async def test_proxy_mode_never_resolves_hostnames_locally(clean_env):
    """Poisoned local DNS (reddit.com -> fake 2001::1 on some networks) must not
    block feeds the proxy exits reach fine: with a proxy, hostname resolution is
    the exit's job, and local DNS proves nothing."""
    clean_env.setenv("FETCH_PROXY", "http://127.0.0.1:7890")
    get_settings.cache_clear()
    assert fetch_proxy_configured()
    # localhost resolves to a non-public address locally — through a proxy the exit decides.
    await ensure_public_http_url("http://localhost/feed.xml", resolve_dns=False)


async def test_guard_resolves_hostnames_without_a_proxy(clean_env):
    """Direct mode keeps the full check: a hostname resolving to a private
    address is rejected before any request (DNS-rebinding pivot guard)."""
    assert not fetch_proxy_configured()
    with pytest.raises(UnsafeURL, match="non-public"):
        await ensure_public_http_url("http://localhost/feed.xml")


async def test_literal_private_ip_hosts_stay_rejected_with_a_proxy(clean_env):
    """A proxy changes *where names resolve*, not the rule that literal private
    addresses are never fetch targets."""
    clean_env.setenv("FETCH_PROXY", "http://127.0.0.1:7890")
    get_settings.cache_clear()
    for url in ("http://10.8.0.5/feed", "http://127.0.0.1:8080/x", "http://[::1]/feed"):
        with pytest.raises(UnsafeURL, match="non-public"):
            await ensure_public_http_url(url, resolve_dns=False)


async def test_proxy_mode_still_enforces_scheme_and_host(clean_env):
    clean_env.setenv("FETCH_PROXY", "http://127.0.0.1:7890")
    get_settings.cache_clear()
    with pytest.raises(UnsafeURL, match="scheme not allowed"):
        await ensure_public_http_url("file:///etc/passwd", resolve_dns=False)
    with pytest.raises(UnsafeURL, match="no host"):
        await ensure_public_http_url("http:///feed", resolve_dns=False)
