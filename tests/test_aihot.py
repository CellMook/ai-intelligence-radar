from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.sources import aihot
from app.storage.database import Database


async def test_aihot_revalidates_and_replaces_its_private_snapshot(monkeypatch):
    database = Database(get_settings().database_url)
    database.initialize()
    clock = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(aihot, "time", SimpleNamespace(time=lambda: clock.now))
    article = {
        "id": "news-id", "title": "中文标题", "originalTitle": "Original title", "summary": "摘要",
        "links": {"aihot": "https://aihot.news/items/news-id", "original": "https://example.com/article"},
        "source": {"name": "Example"}, "attribution": {"name": "AIHOT", "url": "https://aihot.news/items/news-id"},
        "category": "industry",
    }
    responses = iter([
        httpx.Response(200, json={"items": [article]}, headers={"ETag": '"first"'}),
        httpx.Response(304),
        httpx.Response(429, headers={"Retry-After": "120"}),
        httpx.Response(200, json={"items": []}, headers={"ETag": '"empty"'}),
    ])
    requests = []

    def handle(request):
        requests.append(request)
        return next(responses)

    monkeypatch.setattr(aihot, "source_client", lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    await aihot.refresh_aihot(database, timeout=10)
    await aihot.refresh_aihot(database, timeout=10)
    assert len(requests) == 1
    assert requests[0].url.params["mode"] == "selected"
    assert aihot.aihot_snapshot(database)["items"][0]["links"] == article["links"]

    clock.now += 60
    await aihot.refresh_aihot(database, timeout=10)
    assert requests[-1].headers["if-none-match"] == '"first"'
    assert aihot.aihot_snapshot(database)["items"][0]["title"] == "中文标题"
    assert database.get_aihot_snapshot()["saved_at"] == clock.now

    clock.now += 60
    await aihot.refresh_aihot(database, timeout=10)
    assert aihot.aihot_snapshot(database)["error"] == "HTTP 429"
    assert len(aihot.aihot_snapshot(database)["items"]) == 1
    clock.now += 119
    await aihot.refresh_aihot(database, timeout=10)
    assert len(requests) == 3

    clock.now += aihot.MAX_AGE_SECONDS
    assert aihot.aihot_snapshot(database)["stale"]
    assert aihot.aihot_snapshot(database)["items"] == []
    await aihot.refresh_aihot(database, timeout=10)
    assert "if-none-match" not in requests[-1].headers
    assert not aihot.aihot_snapshot(database)["stale"]
    assert database.count_articles() == database.count_events() == 0


def test_aihot_feed_respects_local_setting(monkeypatch):
    with TestClient(app) as client:
        assert client.get("/api/v1/aihot/selected").json() == {"enabled": False, "items": []}
        monkeypatch.setenv("AIHOT_ENABLED", "true")
        get_settings.cache_clear()
        result = client.get("/api/v1/aihot/selected").json()
    assert result == {"enabled": True, "items": [], "stale": True, "updated_at": None, "error": None}
