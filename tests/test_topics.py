from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cli import run_once
from app.config import get_settings
from app.main import app
from app.sources.github import GitHubSource
from app.storage.database import Database
from app.topics import cached_topic, research_topic


def test_topic_routes_stay_behind_existing_api_auth(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "test-token")
    with TestClient(app) as client:
        assert client.get("/api/v1/topics").status_code == 401
        auth = {"Authorization": "Bearer test-token"}
        response = client.get("/api/v1/topics", headers=auth)
        assert [item["id"] for item in response.json()["items"]] == ["openclaw", "codex", "claude-code"]
        assert client.get("/api/v1/topics/not-a-topic", headers=auth).status_code == 404


def test_custom_topic_lifecycle_uses_saved_sources_and_preserves_presets(monkeypatch, tmp_path):
    config = tmp_path / "users.yaml"
    config.write_text("users:\n  - {name: reader, role: viewer, token: read-only}\n", encoding="utf-8")
    monkeypatch.setenv("USERS_CONFIG", str(config))
    monkeypatch.setenv("API_TOKEN", "operator")
    monkeypatch.setenv("GITHUB_TOKEN", "preset-only-token")
    operator = {"Authorization": "Bearer operator"}
    viewer = {"Authorization": "Bearer read-only"}
    published = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    upstream_calls = []

    def upstream(request):
        if request.url.host == "api.github.com":
            assert request.headers["authorization"] == "Bearer preset-only-token"
            repo = request.url.path.removeprefix("/repos/").removesuffix("/releases")
            if not request.url.path.endswith("/releases"):
                return httpx.Response(200, json={"id": 45, "private": False, "visibility": "public"})
            upstream_calls.append(repo)
            return httpx.Response(200, json=[
                {"id": 45, "tag_name": "v2.4", "published_at": published},
            ])
        query = request.url.params["query"]
        upstream_calls.append(query)
        return httpx.Response(200, json={"hits": [
            {"objectID": "101", "title": f"试用{query}", "created_at": published},
            {"objectID": "102", "title": "Unrelated topic", "created_at": published},
        ]})

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr("app.sources.github.source_client", client)
    monkeypatch.setattr("app.sources.hackernews.source_client", client)
    collection = "/api/v1/topics"
    definition = {"name": "自定义专题", "repo": "https://github.com/Owner/First/", "keywords": [" C++ ", "c++"]}
    with TestClient(app) as api:
        assert api.post(collection, json=definition, headers=viewer).status_code == 403
        assert api.post(collection, json={**definition, "repo": "owner/.."}, headers=operator).status_code == 422
        assert api.post(collection, json={**definition, "keywords": [" "]}, headers=operator).status_code == 422
        created = api.post(collection, json=definition, headers=operator)
        assert created.status_code == 201
        saved = created.json()
        assert not saved["preset"] and saved["repo"] == "owner/first" and saved["keywords"] == ["C++"]
        topic = f"{collection}/{saved['id']}"
        listing = api.get(collection, headers=viewer).json()["items"]
        assert [item["id"] for item in listing[:3]] == ["openclaw", "codex", "claude-code"]
        assert all(item["preset"] for item in listing[:3])
        assert listing[3] == saved
        result = api.get(topic, headers=viewer).json()
        assert result["verified"][0]["url"] == "https://github.com/owner/first/releases/tag/v2.4"
        assert [item["title"] for item in result["discussion"]] == ["试用C++"]
        assert api.put(topic, json=definition, headers=viewer).status_code == 403
        assert api.delete(topic, headers=viewer).status_code == 403
        assert api.post(f"{topic}/refresh", headers=viewer).status_code == 403
        assert api.get(topic, headers=operator).json() == result
        assert api.put(f"{collection}/codex", json=definition, headers=operator).status_code == 409
        assert api.delete(f"{collection}/codex", headers=operator).status_code == 409
        edited = {"name": "更新后的专题", "repo": "owner/second", "keywords": ["机器学习"]}
        assert api.put(topic, json=edited, headers=operator).status_code == 200

    with TestClient(app) as api:
        result = api.get(topic, headers=operator).json()
        assert result["name"] == edited["name"]
        assert result["verified"][0]["url"] == "https://github.com/owner/second/releases/tag/v2.4"
        assert [item["title"] for item in result["discussion"]] == ["试用机器学习"]
        assert sorted(upstream_calls) == sorted(["owner/first", "C++", "owner/second", "机器学习"])
        assert api.delete(topic, headers=operator).status_code == 204
        assert api.get(topic, headers=operator).status_code == 404
        assert api.put(topic, json=edited, headers=operator).status_code == 404
        assert len(api.get(collection, headers=operator).json()["items"]) == 3


async def test_cli_updates_custom_topics_and_reports_an_outage_without_marking_old_data_fresh(monkeypatch):
    db = Database(get_settings().database_url)
    db.initialize()
    db.save_custom_topic("custom-test", "测试", "owner/repo", ["Test"], "rev-a", creating=True)
    calls = []
    failing = False

    async def collect(database, topic_id, *, topic, now):
        calls.append(topic_id)
        assert database.path == db.path and topic.repo == "owner/repo"
        status = "error" if failing else "ok"
        return {
            "topic": topic_id, "name": topic.name, "start": now - timedelta(days=30), "end": now,
            "verified": [] if failing else [{"id": "verified-release"}], "discussion": [],
            "coverage": [
                {"source": "local", "status": "empty", "count": 0},
                {"source": "github", "status": status, "count": int(not failing)},
                {"source": "hn", "status": status, "count": int(not failing)},
            ],
        }

    async def main_run():
        return {"run_id": "main-run", "status": "completed", "stats": {}}

    monkeypatch.setattr("app.cli.start_run", main_run)
    monkeypatch.setattr("app.topics.research_topic", collect)
    before = db.change_fingerprint()
    await run_once()
    saved = await cached_topic(db, "custom-test")
    assert calls == ["custom-test"]
    assert saved["trigger"] == "scheduled" and saved["attempted_at"] == saved["updated_at"]
    assert db.change_fingerprint() != before

    failing = True
    await run_once()
    outage = await cached_topic(db, "custom-test")
    assert calls == ["custom-test"] * 2
    assert outage["attempted_at"] > saved["updated_at"] == outage["updated_at"]
    assert outage["verified"] == saved["verified"] and outage["end"] == saved["end"]
    assert [row["status"] for row in outage["coverage"]] == ["empty", "error", "error"]

    failing = False
    with TestClient(app) as client:
        response = client.post("/api/v1/topics/custom-test/refresh")
        assert response.status_code == 200
        refreshed = response.json()
        assert refreshed["trigger"] == "manual" and refreshed["updated_at"] > outage["attempted_at"]
        assert client.get("/api/v1/topics/custom-test").json() == refreshed
    assert calls == ["custom-test"] * 3
    assert db.delete_custom_topic("custom-test")
    with db.connection() as conn:
        assert conn.execute("SELECT count(*) FROM custom_topic_reports").fetchone()[0] == 0


def test_topic_report_write_ignores_stale_attempts_and_obsolete_definitions():
    db = Database(get_settings().database_url)
    db.initialize()
    db.save_custom_topic("custom-race", "测试", "owner/repo", ["Test"], "rev-a", creating=True)
    newer = {"attempted_at": "2026-11-22T12:05:00+00:00", "updated_at": "2026-11-22T12:05:00+00:00"}
    assert db.save_custom_topic_report("custom-race", "rev-a", "2026-11-22T12:00:00+00:00", newer) == newer
    older = {"attempted_at": "2026-11-22T12:10:00+00:00", "updated_at": "2026-11-22T12:10:00+00:00"}
    assert db.save_custom_topic_report("custom-race", "rev-a", "2026-11-22T11:59:00+00:00", older) == newer
    db.save_custom_topic("custom-race", "更新", "owner/repo", ["Test"], "rev-b", creating=False)
    assert db.get_custom_topic_report("custom-race", "rev-a") is None
    assert db.get_custom_topic_report("custom-race", "rev-b") is None
    assert db.save_custom_topic_report("custom-race", "rev-a", "2026-11-22T12:15:00+00:00", older) is None


@pytest.mark.parametrize("public_at_start", [False, True])
async def test_authenticated_custom_repo_requires_public_visibility_throughout(monkeypatch, public_at_start):
    release_calls = []
    now = datetime(2026, 11, 22, tzinfo=UTC)

    def serve(request):
        assert request.headers["authorization"] == "Bearer operator-token"
        if request.url.path.endswith("/releases"):
            release_calls.append(True)
            return httpx.Response(200, json=[
                {"id": 1, "tag_name": "v1.0", "published_at": "2026-11-21T00:00:00Z"},
            ])
        public = public_at_start and not release_calls
        return httpx.Response(200, json={
            "id": 5, "private": not public, "visibility": "public" if public else "private",
        })

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(serve), **kwargs)

    monkeypatch.setattr("app.sources.github.source_client", client)
    source = GitHubSource("owner/repo", token="operator-token")
    with pytest.raises(PermissionError, match="public GitHub repository"):
        await source.fetch_stable_window(now - timedelta(days=30), now, public_only=True)
    assert bool(release_calls) == public_at_start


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
