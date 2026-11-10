"""Offline end-to-end tests for the LangGraph pipeline.

Sources are monkeypatched, so these tests exercise collect -> normalize ->
filter -> analyze -> cluster -> persist without network or model access.
"""

from uuid import uuid4

import pytest
import yaml

from app.config import get_settings
from app.models import Article
from app.sources.hackernews import HackerNewsSource
from app.sources.rss import RSSSource
from app.storage.database import Database

TITLE = "Open source agent framework reaches stable release"


def _article(article_id: str, title: str, url: str, domain: str, content: str = "Details about the AI agent framework release.") -> Article:
    return Article(
        id=article_id,
        title=title,
        url=url,
        source_id="feed-a",
        source_name="Feed A",
        publisher_domain=domain,
        content=content,
        category="research",
    )


@pytest.fixture()
def offline_env(tmp_path, monkeypatch):
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [
                    {
                        "id": "feed-a",
                        "name": "Feed A",
                        "url": "https://feeds.example.com/a.xml",
                        "category": "research",
                    }
                ],
                "hackernews": {"enabled": True, "queries": ["llm"], "max_results_per_query": 5},
                "filters": {"include_keywords": ["ai", "agent", "framework"], "exclude_keywords": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def _run_graph(monkeypatch, rss_articles: list[Article], hn_articles: list[Article]) -> dict:
    async def fake_rss(self):
        return rss_articles

    async def fake_hn(self):
        return hn_articles

    monkeypatch.setattr(RSSSource, "fetch", fake_rss)
    monkeypatch.setattr(HackerNewsSource, "fetch", fake_hn)

    from app.graph.workflow import radar_graph

    return await radar_graph.ainvoke(
        {
            "run_id": uuid4().hex[:16],
            "started_at": "2026-11-10T00:00:00+00:00",
            "articles": [],
            "events": [],
            "errors": [],
            "stats": {},
        }
    )


def _db() -> Database:
    return Database(get_settings().database_url)


async def test_graph_end_to_end_offline(offline_env, monkeypatch):
    rss = [
        _article("a1", TITLE, "https://a.example.com/post?utm_source=x", "a.example.com"),
        _article("a2", TITLE, "https://b.example.com/post?utm_source=y", "b.example.com"),
        _article("a3", "Weekly sports roundup", "https://a.example.com/sports", "a.example.com", content="Scores and fixtures from the weekend."),
    ]
    hn = [_article("a2", TITLE, "https://b.example.com/post?utm_source=hn", "b.example.com")]
    result = await _run_graph(monkeypatch, rss, hn)

    stats = result["stats"]
    assert stats["sources_configured"] == 2
    assert stats["raw_articles"] == 4
    assert stats["normalized_articles"] == 3  # a2 tracking variants collapse
    assert stats["filtered_articles"] == 2  # sports roundup dropped
    assert stats["events"] == 1
    assert stats["analysis_reused"] == 0
    assert stats["unique_publisher_domains"] == 2
    assert stats["brief_events"] == 1
    assert stats["brief_commentary_source"] == "rule_based"

    db = _db()
    assert db.health() == {"database": "ok", "articles": 2, "events": 1, "runs": 1, "briefs": 1}
    event = db.list_events()[0]
    assert sorted(event["article_ids"]) == ["a1", "a2"]
    assert event["source_count"] == 2

    brief = db.get_latest_brief()
    assert brief is not None
    assert TITLE in brief["markdown"]
    assert "独立信源 2" in brief["markdown"]

    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    latest_response = client.get("/api/v1/briefs/latest")
    assert latest_response.status_code == 200
    assert latest_response.json()["event_count"] == 1
    assert len(client.get("/api/v1/briefs").json()["items"]) == 1


async def test_cross_run_event_continuity(offline_env, monkeypatch):
    first = [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a2", TITLE, "https://b.example.com/2", "b.example.com"),
    ]
    result_one = await _run_graph(monkeypatch, first, [])
    event_one_id = _db().list_events()[0]["id"]
    assert result_one["stats"]["events"] == 1

    second = [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a3", TITLE, "https://c.example.com/3", "c.example.com"),
    ]
    result_two = await _run_graph(monkeypatch, second, [])

    assert result_two["stats"]["events_linked_to_history"] == 1
    assert result_two["stats"]["analysis_reused"] == 1  # a1 keeps its stored analysis

    db = _db()
    events = db.list_events()
    assert len(events) == 1  # no duplicate event rows across runs
    merged = events[0]
    assert merged["id"] == event_one_id
    assert sorted(merged["article_ids"]) == ["a1", "a2", "a3"]
    assert merged["source_count"] == 3
    assert len(db.list_articles()) == 3
