from datetime import UTC, datetime

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.storage.database import Database
from app.topics import research_topic


def test_topic_routes_stay_behind_existing_api_auth(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "test-token")
    with TestClient(app) as client:
        assert client.get("/api/v1/topics").status_code == 401
        auth = {"Authorization": "Bearer test-token"}
        response = client.get("/api/v1/topics", headers=auth)
        assert [item["id"] for item in response.json()["items"]] == ["openclaw", "codex", "claude-code"]
        assert client.get("/api/v1/topics/not-a-topic", headers=auth).status_code == 422


async def test_topic_uses_publication_dates_and_merges_duplicate_evidence(monkeypatch):
    now = datetime(2026, 11, 22, tzinfo=UTC)
    origin = "https://github.com/openai/codex/releases/tag/test-2"
    db = Database(get_settings().database_url)
    db.initialize()
    db.save_results(
        [
            {"id": "in", "url": "https://x.com/OpenAI/status/3", "title": "试用Codex",
             "source_id": "x_openai", "source_name": "X", "published_at": "2026-10-23T08:00:00+08:00"},
            {"id": "out", "url": "https://x.com/OpenAI/status/4", "title": "Codex old",
             "source_id": "x_openai", "source_name": "X", "published_at": "2026-10-23T07:59:59+08:00"},
        ],
        [], "test", now.isoformat(), {}, [],
    )

    def release(number, date, **extra):
        return {"id": number, "tag_name": f"test-{number}", "published_at": date, **extra}

    def story(number, title, date, url=None, points=0, comments=0):
        return {"objectID": str(number), "title": title, "created_at": date, "url": url,
                "points": points, "num_comments": comments}

    shared_notice = " ".join(f"word{number}" for number in range(100))

    def upstream(request):
        if request.url.host == "api.github.com":
            if request.url.params["page"] == "1":
                return httpx.Response(
                    200, json=[release(1, "2026-11-20T00:00:00Z", prerelease=True)],
                    headers={"Link": '<https://api.github.com/?page=2>; rel="next"'},
                )
            return httpx.Response(200, json=[
                release(3, "2026-10-24T00:00:00Z"),
                release(2, "2026-11-10T00:00:00Z"),
                release(4, "2026-11-22T00:00:00Z"),
                release(5, "2026-10-22T23:59:59Z"),
                release(6, None),
            ])
        assert request.url.path == "/api/v1/search"
        assert "created_at_i" in request.url.params["numericFilters"]
        if request.url.params["query"] == "Codex CLI":
            return httpx.Response(503)
        return httpx.Response(200, json={"hits": [
            story(10, "Codex release notes", "2026-11-17T00:00:00Z", origin + "?utm_source=hn"),
            story(11, "Codex review", "2026-10-25T00:00:00Z", "https://example.org/review", 35, 9),
            story(12, "Another Codex review", "2026-11-20T00:00:00Z", "https://example.org/review"),
            story(13, "Another product", "2026-11-20T00:00:00Z", points=1000),
            story(14, "Codex community post", "2026-11-21T00:00:00Z", "https://openai.com/index/example"),
            {**story(15, "A Codex announcement", "2026-11-10T00:00:00Z"),
             "story_text": f"From my inbox<p>{shared_notice}"},
            {**story(16, "What changes for Codex users?", "2026-11-11T00:00:00Z", comments=2),
             "story_text": f"I saw this notice<p>{shared_notice}<p>Thoughts?"},
        ]})

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr("app.sources.github.source_client", client)
    monkeypatch.setattr("app.sources.hackernews.source_client", client)
    report = await research_topic(db, "codex", now=now)

    assert report["coverage"] == [
        {"source": "local", "status": "ok", "count": 1},
        {"source": "github", "status": "ok", "count": 2},
        {"source": "hn", "status": "partial", "count": 6},
    ]
    assert report["duplicates_merged"] == 3
    assert [row["url"].rsplit("/", 1)[-1] for row in report["verified"]] == ["test-2", "test-3"]
    assert report["verified"][0]["published_at"] == datetime(2026, 11, 10, tzinfo=UTC)
    assert report["verified"][0]["threads"] == ["https://news.ycombinator.com/item?id=10"]
    assert report["discussion"][0]["title"] == "Codex review"
    assert {row["title"] for row in report["discussion"]} == {
        "试用Codex", "Codex review", "Codex community post", "What changes for Codex users?",
    }
    assert db.count_articles() == 2
