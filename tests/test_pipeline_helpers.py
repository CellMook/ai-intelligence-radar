from app.graph.nodes import cluster_articles, normalize_articles, normalize_url, rule_relevance
from app.models import Article


def test_normalize_url_removes_tracking_parameters():
    assert normalize_url("https://www.example.com/post/?utm_source=x&b=2&a=1#section") == (
        "https://example.com/post?a=1&b=2"
    )


def test_normalize_articles_deduplicates_tracking_variants():
    common = {
        "title": "New LLM release",
        "source_id": "feed",
        "source_name": "Feed",
        "content": "A new model was released.",
    }
    articles = [
        Article(id="1", url="https://example.com/post?utm_source=a", **common).model_dump(mode="json"),
        Article(id="2", url="https://example.com/post?utm_source=b", **common).model_dump(mode="json"),
    ]
    assert len(normalize_articles(articles)) == 1


def test_rule_relevance_uses_include_and_exclude_keywords():
    article = Article(
        id="1", title="New LangGraph agent release", url="https://example.com/a",
        source_id="x", source_name="X", content="An AI agent framework update.",
    )
    score, reasons = rule_relevance(article, ["langgraph", "agent"], ["casino"])
    assert score > 0
    assert len(reasons) == 2
    blocked_score, blocked_reasons = rule_relevance(article, ["agent"], ["agent"])
    assert blocked_score == 0
    assert blocked_reasons


def test_cluster_articles_counts_independent_domains_not_article_rows():
    articles = [
        Article(
            id="1", title="Open source agent framework reaches stable release", url="https://a.example.com/1",
            source_id="feed-a", source_name="Feed A", publisher_domain="a.example.com",
            summary="Stable release", importance_score=0.8,
        ).model_dump(mode="json"),
        Article(
            id="2", title="Open source agent framework reaches stable release", url="https://b.example.com/2",
            source_id="feed-b", source_name="Feed B", publisher_domain="b.example.com",
            summary="Stable release", importance_score=0.7,
        ).model_dump(mode="json"),
        Article(
            id="3", title="Open source agent framework reaches stable release", url="https://b.example.com/3",
            source_id="feed-b-2", source_name="Feed B duplicate feed", publisher_domain="b.example.com",
            summary="Stable release", importance_score=0.6,
        ).model_dump(mode="json"),
    ]
    updated, events = cluster_articles(articles)
    assert len(events) == 1
    assert events[0]["source_count"] == 2
    assert len(events[0]["article_ids"]) == 3
    assert all(item["event_id"] == events[0]["id"] for item in updated)


def test_database_persists_and_lists_articles_events(tmp_path):
    from app.storage.database import Database

    db = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    db.initialize()
    article = {
        "id": "article-1", "url": "https://example.com/a", "source_id": "feed",
        "published_at": "2026-11-10T00:00:00+00:00", "relevance_score": 0.8,
        "importance_score": 0.7,
    }
    event = {
        "id": "event-1", "source_count": 1, "importance_score": 0.7,
        "last_seen": "2026-11-10T00:00:00+00:00", "article_ids": ["article-1"],
    }
    db.save_results([article], [event], "run-1", "2026-11-10T00:00:00+00:00", {"events": 1}, [])
    assert db.list_articles()[0]["id"] == "article-1"
    assert db.list_events()[0]["id"] == "event-1"
    assert db.list_runs()[0]["run_id"] == "run-1"
    assert db.health() == {"database": "ok", "articles": 1, "events": 1, "runs": 1}
