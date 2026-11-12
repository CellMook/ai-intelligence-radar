"""Redirect self-healing: a feed that moved stops paying the redirect chain every run.

The collect node learns (from a *successful* fetch of the configured URL) that
the address 301s elsewhere, stores it in ``feed_overrides``, and tries the
learned address first on later runs — as long as the config still says what it
said when the redirect was observed. A primary that answers directly again
forgets the override; ``--reset`` clears learned state on purpose.
"""

import httpx
import pytest
import yaml

from app.api.routes import router
from app.cli import sources_command
from app.config import get_settings
from app.graph.nodes import collect_node
from app.sources.limiter import HostRateLimiter
from app.sources.rss import RSSSource
from app.storage.database import Database

PRIMARY = "http://8.8.8.8/feed"
MOVED = "http://1.1.1.1/feed-2026.xml"

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Demo</title>
  <item><title>Feed moved</title>
        <link>https://blog.example.com/moved</link>
        <guid>m-1</guid></item>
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


# ------------------------------------------------------------- source behaviour


async def test_learned_override_is_fetched_instead_of_the_moving_primary(monkeypatch):
    requests = _patch_transport(monkeypatch, lambda request: httpx.Response(200, text=RSS_XML))

    articles = await _source(redirect_override=MOVED).fetch()

    assert requests == [MOVED]
    assert len(articles) == 1


async def test_stale_override_falls_back_to_the_configured_url(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == MOVED:
            return httpx.Response(404)
        return httpx.Response(200, text=RSS_XML)

    requests = _patch_transport(monkeypatch, handler)

    source = _source(url=PRIMARY, redirect_override=MOVED)
    # The override is tried, fails, and the configured URL is fetched from.
    source.url = PRIMARY
    articles = await source.fetch()

    assert requests == [MOVED, PRIMARY]
    assert len(articles) == 1
    assert source.last_used_url == PRIMARY and source.last_final_url == PRIMARY


# ------------------------------------------------------------------- storage db


def test_override_roundtrip_and_clear(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    db.initialize()
    assert db.get_feed_overrides_map() == {}

    db.upsert_feed_override("feed-a", PRIMARY, MOVED)
    row = db.get_feed_overrides_map()["feed-a"]
    assert row["configured_url"] == PRIMARY and row["feed_url"] == MOVED and row["observed_at"]

    db.upsert_feed_override("feed-a", PRIMARY, "http://1.1.1.1/feed-2027.xml")
    assert len(db.get_feed_overrides_map()) == 1  # one row per source, replaced
    db.upsert_feed_override("feed-b", "http://9.9.9.9/f", "http://9.9.9.9/f2")
    assert db.clear_feed_overrides("feed-a") == 1
    assert set(db.get_feed_overrides_map()) == {"feed-b"}
    assert db.clear_feed_overrides() == 1


# ------------------------------------------------------------- collect wiring


def _config(tmp_path, monkeypatch, source_entry: dict) -> None:
    sources = tmp_path / "sources.yaml"
    sources.write_text(yaml.safe_dump({"rss": [source_entry]}), encoding="utf-8")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()


@pytest.fixture()
def observed_fetch(monkeypatch):
    """Replace RSS fetch with a scripted outcome and record what the source saw."""
    seen: list[dict] = []
    script = {"used": None, "final": None, "fail": False}

    async def fake_fetch(self):
        seen.append(
            {
                "configured_url": self.url,
                "redirect_override": self.redirect_override,
                "fallback_urls": list(self.fallback_urls),
                "candidates": self._candidate_urls(),
            }
        )
        if script["fail"]:
            raise TimeoutError("simulated")
        self.last_used_url = script["used"] if script["used"] is not None else self.url
        self.last_final_url = script["final"] if script["final"] is not None else self.url
        return []

    monkeypatch.setattr(RSSSource, "fetch", fake_fetch)
    return {"seen": seen, "script": script}


def _db() -> Database:
    database = Database(get_settings().database_url)
    database.initialize()
    return database


async def test_redirect_on_success_is_learned_and_applied_next_run(tmp_path, monkeypatch, observed_fetch):
    entry = {"id": "feed-a", "name": "A", "url": "http://feeds.example.com/old.xml"}
    _config(tmp_path, monkeypatch, entry)

    # Run 1: the configured URL answered, but via a redirect to a new address.
    observed_fetch["script"]["final"] = "http://feeds.example.com/new.xml"
    await collect_node({"articles": [], "errors": [], "stats": {}})
    assert _db().get_feed_overrides_map()["feed-a"]["feed_url"] == "http://feeds.example.com/new.xml"

    # Run 2: the source is built with the learned address first.
    await collect_node({"articles": [], "errors": [], "stats": {}})
    second = observed_fetch["seen"][1]
    assert second["redirect_override"] == "http://feeds.example.com/new.xml"
    assert second["candidates"] == ["http://feeds.example.com/new.xml", "http://feeds.example.com/old.xml"]


async def test_direct_answer_learns_nothing_and_forgets_a_stale_override(tmp_path, monkeypatch, observed_fetch):
    entry = {"id": "feed-a", "name": "A", "url": "http://feeds.example.com/stable.xml"}
    _config(tmp_path, monkeypatch, entry)
    db = _db()
    db.upsert_feed_override("feed-a", entry["url"], "http://feeds.example.com/stale.xml")

    # Primary answers directly again: the learned address is obsolete, drop it.
    await collect_node({"articles": [], "errors": [], "stats": {}})
    assert _db().get_feed_overrides_map() == {}


async def test_override_for_a_different_configured_url_is_ignored(tmp_path, monkeypatch, observed_fetch):
    entry = {"id": "feed-a", "name": "A", "url": "http://feeds.example.com/current.xml"}
    _config(tmp_path, monkeypatch, entry)
    db = _db()
    # Learned under an older config URL: after the operator edited the URL, the
    # override is inert.
    db.upsert_feed_override("feed-a", "http://feeds.example.com/previous.xml", "http://elsewhere.example/f")

    await collect_node({"articles": [], "errors": [], "stats": {}})
    assert observed_fetch["seen"][0]["redirect_override"] is None


async def test_fallback_success_teaches_nothing_and_failure_writes_nothing(tmp_path, monkeypatch, observed_fetch):
    entry = {
        "id": "feed-a",
        "name": "A",
        "url": "http://feeds.example.com/primary.xml",
        "fallback_urls": ["http://mirror.example/primary.xml"],
    }
    _config(tmp_path, monkeypatch, entry)

    # Served by the fallback: nothing about the primary can be learned.
    observed_fetch["script"]["used"] = "http://mirror.example/primary.xml"
    observed_fetch["script"]["final"] = "http://mirror.example/primary.xml"
    await collect_node({"articles": [], "errors": [], "stats": {}})

    # Failed run: also nothing written.
    observed_fetch["script"]["fail"] = True
    await collect_node({"articles": [], "errors": [], "stats": {}})

    assert _db().get_feed_overrides_map() == {}


# ------------------------------------------------------------- operator surface


def _seed(tmp_path, monkeypatch) -> Database:
    sources = tmp_path / "sources.yaml"
    sources.write_text(yaml.safe_dump({"rss": [{"id": "feed-a", "name": "A", "url": PRIMARY}]}), encoding="utf-8")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    get_settings.cache_clear()
    db = Database(get_settings().database_url)
    db.initialize()
    db.record_source_result("feed-a", "rss", ok=True, latency_ms=120, articles=3)
    db.upsert_feed_override("feed-a", PRIMARY, MOVED)
    return db


def test_cli_reset_clears_learned_redirects(tmp_path, monkeypatch, capsys):
    db = _seed(tmp_path, monkeypatch)
    sources_command()
    printed = capsys.readouterr().out
    assert MOVED in printed  # the self-healed address is visible to the operator

    sources_command(reset_all=True)
    capsys.readouterr()
    assert db.get_feed_overrides_map() == {}


def test_api_exposes_override_and_reset_drops_it(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    db = _seed(tmp_path, monkeypatch)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    with TestClient(app) as client:
        item = client.get("/api/v1/sources/health").json()["items"][0]
        assert item["redirect_override"] == MOVED

        assert client.post("/api/v1/sources/reset", params={"source_id": "feed-a"}).json() == {"reset_sources": 1}
        assert db.get_feed_overrides_map() == {}
        # Counters were also dropped, so the source leaves the report entirely.
        assert client.get("/api/v1/sources/health").json()["items"] == []
