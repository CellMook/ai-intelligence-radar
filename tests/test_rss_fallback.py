"""Per-source RSS fallback URLs: one dead address must not lose the whole source.

An operator can list alternative addresses for a feed (mirrors, a moved host).
The primary URL is always tried first; only when it fails does the next URL get
its chance, and every candidate still passes the per-hop SSRF revalidation.
IP literals keep ``ensure_public_http_url`` DNS-free; only HTTP is mocked.
"""

from types import SimpleNamespace

import httpx
import pytest
import yaml

from app.config import get_settings
from app.graph.nodes import build_sources, collect_node
from app.sources.limiter import HostRateLimiter
from app.sources.rss import FeedUnavailable, RSSSource

PRIMARY = "http://8.8.8.8/feed"
FALLBACK = "http://1.1.1.1/feed"

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Demo</title>
  <item><title>Open weights model released</title>
        <link>https://blog.example.com/open-weights</link>
        <guid>blog-1</guid>
        <description>A new large language model with open weights.</description>
        <pubDate>Mon, 09 Nov 2026 08:00:00 GMT</pubDate></item>
</channel></rss>
"""


def _patch_transport(monkeypatch, handler) -> list[str]:
    requests: list[str] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return handler(request)

    transport = httpx.MockTransport(recording_handler)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)
    return requests


def _source(**kwargs) -> RSSSource:
    kwargs.setdefault("url", PRIMARY)
    return RSSSource(
        source_id="feed",
        source_name="Feed",
        host_min_interval=0,
        limiter=HostRateLimiter(),
        **kwargs,
    )


# ------------------------------------------------------------------ happy paths


async def test_primary_success_never_touches_the_fallback(monkeypatch):
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=RSS_XML))

    articles = await _source(fallback_urls=[FALLBACK]).fetch()

    assert requests == [PRIMARY]
    assert len(articles) == 1


async def test_retry_round_revisits_candidates_after_transient_failures(monkeypatch):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(404)
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    articles = await _source(fallback_urls=[FALLBACK], retry_rounds=2).fetch()

    assert requests == [PRIMARY, FALLBACK, PRIMARY]
    assert len(articles) == 1


def test_x_sources_get_all_transport_mirrors_and_a_retry_round():
    settings = SimpleNamespace(
        request_timeout=20,
        rss_max_redirects=5,
        rss_host_min_interval=6,
        ssrf_guard=True,
    )
    config = {
        "rss": [
            {
                "id": "x_follow_example",
                "name": "X example",
                "url": "https://fxtwitter.com/example/feed.xml?count=8",
            },
            {
                "id": "regular_feed",
                "name": "Regular",
                "url": "https://example.com/feed.xml",
            },
            {
                "id": "retrying_feed",
                "name": "Retrying",
                "url": "https://retry.example.com/feed.xml",
                "retry_rounds": 2,
            },
        ]
    }

    sources = {source.source_id: source for source in build_sources(settings, config, [])}
    x_source = sources["x_follow_example"]

    assert x_source.retry_rounds == 2
    assert x_source.fallback_urls == [
        "https://twittpr.com/example/feed.xml?count=8",
        "https://fixupx.com/example/feed.xml?count=8",
    ]
    assert sources["regular_feed"].retry_rounds == 1
    assert sources["regular_feed"].fallback_urls == []
    assert sources["retrying_feed"].retry_rounds == 2


async def test_http_200_html_uses_fallback_but_valid_empty_feed_counts_as_success(monkeypatch):
    empty = "<rss version='2.0'><channel><title>Demo</title></channel></rss>"
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(
        200, text="<html>Sign in</html>" if str(request.url) == PRIMARY else empty,
    ))
    source = _source(fallback_urls=[FALLBACK])
    assert await source.fetch() == []
    assert requests == [PRIMARY, FALLBACK]
    assert source.last_used_url == FALLBACK


async def test_primary_http_error_falls_back_to_the_next_url(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == PRIMARY:
            return httpx.Response(500)
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    source = _source(fallback_urls=[FALLBACK])
    articles = await source.fetch()

    assert requests == [PRIMARY, FALLBACK]
    assert len(articles) == 1
    # Identity stays pinned to the configured URL so article IDs do not churn
    # when traffic silently moves to a mirror.
    assert articles[0].metadata["feed_url"] == PRIMARY
    assert source.last_final_url == FALLBACK


async def test_primary_connect_error_falls_back(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == PRIMARY:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    articles = await _source(fallback_urls=[FALLBACK]).fetch()

    assert requests == [PRIMARY, FALLBACK]
    assert len(articles) == 1


# ---------------------------------------------------------------- failure paths


async def test_all_urls_failing_names_every_candidate(monkeypatch):
    _patch_transport(monkeypatch, lambda request: httpx.Response(500))

    with pytest.raises(FeedUnavailable) as excinfo:
        await _source(fallback_urls=[FALLBACK]).fetch()

    message = str(excinfo.value)
    assert "all feed URLs failed for feed" in message
    assert PRIMARY in message and FALLBACK in message


async def test_private_fallback_is_rejected_without_a_request(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == PRIMARY:
            return httpx.Response(500)
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    with pytest.raises(FeedUnavailable, match="UnsafeURL"):
        await _source(fallback_urls=["http://127.0.0.1/feed"]).fetch()

    # The private mirror never reached the network; the guard runs before the GET.
    assert requests == [PRIMARY]


async def test_fallback_same_as_primary_behaves_like_no_fallback(monkeypatch):
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(500))

    # Deduplicated to one candidate, so the original exception propagates
    # unchanged instead of being repackaged as FeedUnavailable.
    with pytest.raises(httpx.HTTPStatusError):
        await _source(fallback_urls=[PRIMARY, "  "]).fetch()

    assert requests == [PRIMARY]


# ------------------------------------------------------- collect node wiring


async def test_malformed_fallback_urls_is_logged_as_config_error(tmp_path, monkeypatch):
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [
                    {
                        "id": "feed-a",
                        "name": "A",
                        "url": "https://feeds.example.com/a.xml",
                        "fallback_urls": "https://feeds.example.com/a-mirror.xml",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()

    seen: list[list[str]] = []

    async def fake_fetch(self):
        seen.append(list(self.fallback_urls))
        return []

    monkeypatch.setattr(RSSSource, "fetch", fake_fetch)

    result = await collect_node({"articles": [], "errors": [], "stats": {}})

    assert {"source": "feed-a", "error": "fallback_urls must be a list of URLs"} in result["errors"]
    # The source itself still runs, just without fallbacks.
    assert seen == [[]]
    assert result["stats"]["sources_configured"] == 1
