"""Offline end-to-end tests for the LangGraph pipeline.

Sources are monkeypatched, so these tests exercise collect -> normalize ->
filter -> analyze -> cluster -> persist without network or model access.
"""

import asyncio
from types import SimpleNamespace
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

    from app.graph.workflow import get_graph, run_config

    run_id = uuid4().hex[:16]
    return await get_graph().ainvoke(
        {
            "run_id": run_id,
            "started_at": "2026-11-10T00:00:00+00:00",
            "articles": [],
            "events": [],
            "errors": [],
            "stats": {},
        },
        run_config(run_id),
    )


def _db() -> Database:
    return Database(get_settings().database_url)


async def test_graph_end_to_end_offline(offline_env, monkeypatch):
    rss = [
        _article("a1", TITLE, "https://openai.com/post?utm_source=x", "openai.com"),
        _article(
            "a2",
            TITLE,
            "https://techcrunch.com/post?utm_source=y",
            "techcrunch.com",
            content="A second publisher confirms the AI agent framework release.",
        ),
        _article("a3", "Weekly sports roundup", "https://openai.com/sports", "openai.com", content="Scores and fixtures from the weekend."),
    ]
    hn = [
        _article(
            "a2",
            TITLE,
            "https://techcrunch.com/post?utm_source=hn",
            "techcrunch.com",
            content="A second publisher confirms the AI agent framework release.",
        )
    ]
    result = await _run_graph(monkeypatch, rss, hn)

    stats = result["stats"]
    assert stats["sources_configured"] == 2
    assert stats["raw_articles"] == 4
    assert stats["normalized_articles"] == 3  # a2 tracking variants collapse
    assert stats["filtered_articles"] == 2  # sports roundup dropped
    assert stats["events"] == 1
    assert stats["analysis_reused"] == 0
    assert stats["unique_publisher_domains"] == 2
    assert stats["unique_publishers"] == 2
    assert stats["brief_events"] == 1
    assert stats["brief_leads"] == 0
    assert stats["brief_commentary_source"] == "rule_based"

    db = _db()
    assert db.health() == {"database": "ok", "articles": 2, "events": 1, "runs": 1, "briefs": 1}
    event = db.list_events()[0]
    assert sorted(event["article_ids"]) == ["a1", "a2"]
    assert event["source_count"] == 2
    assert event["source_owners"] == ["OpenAI", "techcrunch.com"]
    assert event["evidence_tier"] == "primary"
    assert event["verified_source_count"] == 2
    assert event["corroborated"] is True

    brief = db.get_latest_brief()
    assert brief is not None
    assert TITLE in brief["markdown"]
    assert "多源印证 1 个" in brief["markdown"]
    assert "可信发布方 2：OpenAI、techcrunch.com" in brief["markdown"]

    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    latest_response = client.get("/api/v1/briefs/latest")
    assert latest_response.status_code == 200
    assert latest_response.json()["event_count"] == 1
    assert len(client.get("/api/v1/briefs").json()["items"]) == 1


async def test_unverified_story_becomes_a_lead_not_a_brief_event(offline_env, monkeypatch):
    """Nothing here is on the trusted list, so the brief must file it as a lead."""
    rss = [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a2", TITLE, "https://b.example.net/2", "b.example.net"),
    ]
    result = await _run_graph(monkeypatch, rss, [])

    stats = result["stats"]
    assert stats["events"] == 1
    assert stats["events_trusted"] == 0
    assert stats["events_unverified"] == 1
    assert stats["events_corroborated"] == 0
    assert stats["articles_trusted"] == 0
    assert stats["articles_unverified"] == 2
    assert stats["brief_events"] == 0
    assert stats["brief_leads"] == 1

    db = _db()
    event = db.list_events()[0]
    assert event["evidence_tier"] == "unknown"
    assert event["verified_source_count"] == 0
    assert event["source_count"] == 2  # the two relays stay visible as publishers
    # Score = signal only: an unverified event gets no publisher boost at all.
    top_article = max(item["importance_score"] for item in db.list_articles())
    assert event["importance_score"] == min(1.0, top_article * 0.8)
    assert "multiple_verified_publishers" not in event["reasons"]

    brief = _db().get_latest_brief()
    assert "可信事件 0 个" in brief["markdown"]
    assert "未证实线索：1 条" in brief["markdown"]
    assert "## 未证实线索" in brief["markdown"]
    assert f"- [未知出处] {TITLE}" in brief["markdown"]
    assert "_（窗口内没有达到可信门槛的事件；未证实线索见下）_" in brief["markdown"]


async def test_llm_metrics_recorded_end_to_end(offline_env, monkeypatch):
    """LLM path exercised with a fake model: no HTTP server, but stats must be bookkept for real."""
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()

    import json as jsonlib

    from app.models import AnalysisResult

    class FakeModel:
        async def ainvoke(self, messages):
            await asyncio.sleep(0.01)  # realistic nonzero latency
            payload = AnalysisResult(
                summary="框架发布分析摘要。",
                category="developer_tool",
                relevance_score=0.8,
                importance_score=0.7,
                reasons=["framework_release"],
            )
            return SimpleNamespace(
                content=jsonlib.dumps(payload.model_dump(), ensure_ascii=False),
                usage_metadata={"input_tokens": 200, "output_tokens": 80, "total_tokens": 280},
                response_metadata={},
            )

    import app.graph.nodes as nodes_module

    monkeypatch.setattr(nodes_module, "_build_llm", lambda settings: FakeModel())

    rss = [
        _article("a1", TITLE, "https://openai.com/1", "openai.com"),
        _article("a2", TITLE, "https://techcrunch.com/2", "techcrunch.com"),
    ]
    result = await _run_graph(monkeypatch, rss, [])

    llm_stats = result["stats"]["llm"]
    assert llm_stats["calls"] == 3  # 2 article analyses + 1 brief commentary
    assert llm_stats["failures"] == 0
    assert llm_stats["usage_reported"] == 3
    assert llm_stats["total_tokens"] == 840
    assert llm_stats["prompt_tokens"] == 600
    assert llm_stats["latency_seconds_total"] > 0
    assert llm_stats["by_purpose"]["article_analysis"]["calls"] == 2
    assert llm_stats["by_purpose"]["brief_commentary"]["calls"] == 1

    persisted_stats = _db().list_runs()[0]["stats"]
    assert persisted_stats["llm"]["total_tokens"] == 840


async def test_cross_run_event_continuity(offline_env, monkeypatch):
    first = [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a2", TITLE, "https://b.example.net/2", "b.example.net"),
    ]
    result_one = await _run_graph(monkeypatch, first, [])
    event_one_id = _db().list_events()[0]["id"]
    assert result_one["stats"]["events"] == 1

    second = [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a3", TITLE, "https://c.example.org/3", "c.example.org"),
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
