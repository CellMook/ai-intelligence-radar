"""RSS transport hardening: manual redirects, per-hop revalidation, per-host spacing.

The redirect loop is the security boundary: with httpx's own redirect support the
``Location`` target is fetched before this application can check it, which turns a
public feed URL into an SSRF pivot. These tests use public IP literals so the real
``ensure_public_http_url`` runs without DNS; only the final HTTP exchange is mocked.
"""

import httpx
import pytest

from app.security import UnsafeURL
from app.sources.limiter import HostRateLimiter
from app.sources.rss import RSSSource

FEED = "http://8.8.8.8/feed"

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Demo</title>
  <item><title>New embedding model beats benchmarks</title>
        <link>https://blog.example.com/embedding-model</link>
        <guid>blog-1</guid>
        <description>A new large language model embedding release.</description>
        <pubDate>Mon, 09 Nov 2026 08:00:00 GMT</pubDate></item>
</channel></rss>
"""


class FakeClock:
    """Monotonic clock whose sleep advances time, so limiter waits are deterministic."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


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


def _source(clock: FakeClock | None = None, **kwargs) -> RSSSource:
    clock = clock or FakeClock()
    limiter = HostRateLimiter(clock=clock, sleep=clock.sleep)
    kwargs.setdefault("url", FEED)
    kwargs.setdefault("host_min_interval", 0)
    return RSSSource(
        source_id="feed",
        source_name="Feed",
        limiter=limiter,
        **kwargs,
    )


# ------------------------------------------------------------------ redirects


async def test_feed_without_redirect_still_parses(monkeypatch):
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=RSS_XML))

    articles = await _source().fetch()

    assert requests == [FEED]
    assert len(articles) == 1
    assert articles[0].title == "New embedding model beats benchmarks"
    assert articles[0].publisher_domain == "example.com"  # registrable domain, not host
    assert articles[0].metadata["feed_url"] == FEED


async def test_relative_redirect_is_resolved_and_followed(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/feed":
            return httpx.Response(302, headers={"location": "/feed.xml"})
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    articles = await _source().fetch()

    assert requests == [FEED, "http://8.8.8.8/feed.xml"]
    assert len(articles) == 1


async def test_absolute_redirect_to_another_public_host_is_followed(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == FEED:
            return httpx.Response(301, headers={"location": "http://1.1.1.1/feed.xml"})
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    articles = await _source().fetch()

    assert requests == [FEED, "http://1.1.1.1/feed.xml"]
    assert len(articles) == 1


async def test_private_initial_url_is_rejected_before_any_request(monkeypatch):
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=RSS_XML))

    with pytest.raises(UnsafeURL, match="non-public"):
        await _source(url="http://127.0.0.1/feed").fetch()

    assert requests == []


@pytest.mark.parametrize(
    "location",
    [
        "http://127.0.0.1/admin",
        "//127.0.0.1/admin",
        "http://[::1]/admin",
    ],
)
async def test_redirect_to_private_address_is_blocked_before_the_request(monkeypatch, location):
    requests = _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(302, headers={"location": location}),
    )

    with pytest.raises(UnsafeURL, match="non-public"):
        await _source().fetch()

    # Only the public feed was requested; the private target never reached the network.
    assert requests == [FEED]


async def test_redirect_to_non_http_scheme_is_blocked(monkeypatch):
    requests = _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(302, headers={"location": "ftp://8.8.8.8/feed.xml"}),
    )

    with pytest.raises(UnsafeURL, match="scheme not allowed"):
        await _source().fetch()

    assert requests == [FEED]


async def test_redirect_without_location_is_an_error(monkeypatch):
    _patch_transport(monkeypatch, lambda request: httpx.Response(302))

    with pytest.raises(UnsafeURL, match="without Location"):
        await _source().fetch()


async def test_redirect_chain_is_capped(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": f"/hop{request.url.path}"})

    requests = _patch_transport(monkeypatch, handler)

    with pytest.raises(UnsafeURL, match="too many redirects"):
        await _source(max_redirects=2).fetch()

    # Initial request plus two followed redirects; the third redirect is not followed.
    assert len(requests) == 3


async def test_guard_can_be_disabled_for_offline_testing(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/feed":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/feed.xml"})
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    articles = await _source(ssrf_guard=False).fetch()

    assert requests == [FEED, "http://127.0.0.1/feed.xml"]
    assert len(articles) == 1


# --------------------------------------------------------------- rate limiting


async def test_host_limiter_spaces_only_the_same_host():
    clock = FakeClock()
    limiter = HostRateLimiter(clock=clock, sleep=clock.sleep)

    assert await limiter.acquire("Example.COM", 1.5) == 0.0
    assert await limiter.acquire("example.com", 1.5) == 1.5
    assert await limiter.acquire("other.example.com", 1.5) == 0.0
    assert clock.sleeps == [1.5]


async def test_host_limiter_can_be_disabled():
    clock = FakeClock()
    limiter = HostRateLimiter(clock=clock, sleep=clock.sleep)

    assert await limiter.acquire("example.com", 0) == 0.0
    assert await limiter.acquire("example.com", -1) == 0.0
    assert clock.sleeps == []


async def test_redirect_hops_share_the_per_host_spacing(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/feed":
            return httpx.Response(302, headers={"location": "/feed.xml"})
        return httpx.Response(200, text=RSS_XML)

    _patch_transport(monkeypatch, handler)
    clock = FakeClock()

    await _source(clock=clock, host_min_interval=2.0).fetch()

    # The first hop is immediate; the same-host redirect waits for its slot.
    assert clock.sleeps == [2.0]


# --------------------------------------------------------------- item cap ----
# Aggregator feeds are cumulative documents: the AINews digest ships 700+ daily
# issues and puts the oldest last. A cap therefore has to select by date, not
# slice the front of the list.

DATED_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Digest</title>
  <item><title>Oldest issue</title><link>https://a.example.com/1</link><guid>1</guid>
        <pubDate>Mon, 01 Jan 2024 08:00:00 GMT</pubDate></item>
  <item><title>Newest issue</title><link>https://a.example.com/3</link><guid>3</guid>
        <pubDate>Tue, 17 Nov 2026 08:00:00 GMT</pubDate></item>
  <item><title>Middle issue</title><link>https://a.example.com/2</link><guid>2</guid>
        <pubDate>Wed, 09 Sep 2026 08:00:00 GMT</pubDate></item>
  <item><title>Undated issue</title><link>https://a.example.com/0</link><guid>0</guid></item>
</channel></rss>
"""


async def test_max_items_keeps_the_newest_entries_not_the_first_ones(monkeypatch):
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=DATED_FEED))
    articles = await _source(max_items=2).fetch()
    assert [a.title for a in articles] == ["Newest issue", "Middle issue"]


UNTITLED_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Tag timeline</title>
  <item><title></title><link>https://mastodon.example/@a/1</link><guid>1</guid>
        <description>&lt;p&gt;New release: &lt;a href="https://x.example/rel"&gt;vLLM 0.35&lt;/a&gt; lands &amp;gt;2x throughput.&lt;/p&gt;
        &lt;p&gt;Second paragraph.&lt;/p&gt;</description>
        <pubDate>Tue, 17 Nov 2026 08:00:00 GMT</pubDate></item>
  <item><link>https://mastodon.example/@b/2</link><guid>2</guid><description>   </description></item>
</channel></rss>
"""


async def test_untitled_entries_get_a_title_from_the_body(monkeypatch):
    """Microblog feeds (Mastodon hashtag timelines) publish untitled items: requiring a
    title used to discard such a whole source, silently and with an 'ok' status."""
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=UNTITLED_FEED))
    articles = await _source().fetch()

    assert len(articles) == 1  # an entry with no title *and* no body is still skipped
    assert articles[0].title == "New release: vLLM 0.35 lands >2x throughput. Second paragraph."
    assert "<" not in articles[0].title  # tags stripped, entities unescaped


async def test_item_cap_is_off_by_default_and_a_noop_when_generous(monkeypatch):
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=DATED_FEED))
    assert len(await _source().fetch()) == 4  # undated entries are kept, not dropped
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=DATED_FEED))
    capped = await _source(max_items=99).fetch()
    assert len(capped) == 4 and capped[0].title == "Oldest issue"  # cap never bites → feed order kept
    _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=DATED_FEED))
    assert len(await _source(max_items=0).fetch()) == 4  # zero/negative means "no cap"
