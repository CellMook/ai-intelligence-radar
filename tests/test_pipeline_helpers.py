from datetime import UTC, datetime, timedelta

from app.config import get_settings
from app.graph.nodes import (
    _assemble_events,
    analyze_node,
    cluster_articles,
    normalize_articles,
    normalize_url,
    rule_relevance,
)
from app.models import Article


def test_events_prefer_the_models_chinese_title():
    """Event headlines (hot list, cards) use the model's Chinese title; the raw
    source title stays on evidence links. Articles without title_zh — older
    stored rows or a model that omitted it — keep the original headline."""
    zh = Article(
        id="zh-1",
        title="vLLM v0.33.0",
        url="https://github.example.com/vllm/releases/33",
        source_id="gh",
        source_name="GitHub",
        publisher_domain="github.com",
        title_zh="vLLM v0.33.0 发布，新增多家模型支持",
        summary="新增 Reflection、Yandex 等模型支持。",
        importance_score=0.7,
    )
    plain = Article(
        id="plain-2",
        title="Raw English headline",
        url="https://blog.example.com/post",
        source_id="rss",
        source_name="RSS",
        publisher_domain="blog.example.com",
        importance_score=0.5,
    )
    _, events, _ = _assemble_events([[zh], [plain]])
    titles = {event["title"] for event in events}
    assert "vLLM v0.33.0 发布，新增多家模型支持" in titles
    assert "Raw English headline" in titles
    assert "vLLM v0.33.0" not in titles  # the bare version string no longer headlines


def test_social_member_cannot_supply_trusted_headline_or_trusted_recency():
    today = datetime(2026, 11, 21, tzinfo=UTC)
    official = Article(
        id="official", title="Version 1.2", title_zh="正式发布 1.2", summary="来自官方发布说明",
        url="https://openai.com/example", source_id="official", source_name="Official",
        publisher_domain="openai.com", importance_score=0.6, evidence_tier="primary",
        published_at=today - timedelta(days=3),
    )
    social = Article(
        id="social", title="Repost of version 1.2", title_zh="今天刚发布", summary="社交说法",
        url="https://x.com/example/status/123", source_id="x_example", source_name="X",
        publisher_domain="x.com", importance_score=0.95, evidence_tier="social", published_at=today,
    )
    _, published, _ = _assemble_events([[official]])
    _, together, _ = _assemble_events([[social, official]])
    _, merged, _ = _assemble_events(
        [[social]], published, {0: published[0]["id"]}, {official.id: official.model_dump(mode="json")},
    )
    for event in (together[0], merged[0]):
        assert event["title"] == "正式发布 1.2"
        assert event["summary"] == "来自官方发布说明"
        assert event["evidence_tier"] == "primary"
        assert event["headline_article_id"] == official.id
        assert event["last_trusted_at"] == "2026-11-18T00:00:00Z"
        assert event["last_seen"] == "2026-11-21T00:00:00Z"


def test_merged_events_keep_their_established_headline():
    """A reused old article (no title_zh) merging into an existing event must
    not regress the event headline to the raw source title — the backfilled
    Chinese headline survives the merge."""
    known = [{
        "id": "ev-known",
        "title": "vLLM v0.31.0 发布",  # backfilled/established Chinese headline
        "summary": "vLLM v0.31.0 发布。",
        "category": "product_update",
        "article_ids": ["old-art"],
        "source_count": 1,
        "importance_score": 0.6,
        "first_seen": "2026-11-09T00:00:00+00:00",
        "last_seen": "2026-11-09T00:00:00+00:00",
    }]
    reused = Article(
        id="old-art",
        title="v0.31.0",  # raw source title, no title_zh (analysis predates the field)
        url="https://github.example.com/vllm/releases/31",
        source_id="gh",
        source_name="GitHub",
        publisher_domain="github.com",
        importance_score=0.6,
    )
    _, events, merge = _assemble_events([[reused]], known_events=known)
    assert merge["linked_events"] == 1
    assert events[0]["title"] == "vLLM v0.31.0 发布"


def test_analyze_passes_the_chinese_title_through(tmp_path, monkeypatch):
    """The analyze step's JSON contract now carries title_zh end to end."""
    import asyncio
    import json
    from types import SimpleNamespace

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("REANALYZE_KNOWN_ARTICLES", "true")
    get_settings.cache_clear()

    payload = {
        "title_zh": "某智能体框架达到 1.0 里程碑",
        "summary": "该框架发布 1.0 版本。",
        "category": "developer_tool",
        "relevance_score": 0.8,
        "importance_score": 0.66,
        "reasons": ["major release"],
    }

    class _FakeModel:
        async def ainvoke(self, messages):
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    monkeypatch.setattr("app.graph.nodes._build_llm", lambda settings: _FakeModel())

    article = Article(
        id="a1",
        title="Agent framework reaches 1.0",
        url="https://a.example.com/1",
        source_id="feed-a",
        source_name="Feed A",
        publisher_domain="a.example.com",
        content="The project announced its 1.0 release.",
        relevance_score=0.8,
    )
    result = asyncio.run(analyze_node({"articles": [article.model_dump(mode="json")], "errors": [], "stats": {}}))
    assert not result["errors"], result["errors"]
    assert result["articles"][0]["title_zh"] == "某智能体框架达到 1.0 里程碑"
    assert result["articles"][0]["title"] == "Agent framework reaches 1.0"  # source title untouched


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


def test_rule_relevance_uses_word_boundaries_not_substrings():
    article = Article(
        id="1", title="He said the email was maintained daily", url="https://example.com/a",
        source_id="x", source_name="X", content="A plain sentence with no relevant term.",
    )
    score, reasons = rule_relevance(article, ["ai"], [])
    assert score == 0.0
    assert reasons == []


def test_cluster_articles_counts_independent_domains_not_article_rows():
    articles = [
        Article(
            id="1", title="Open source agent framework reaches stable release", url="https://a.example.com/1",
            source_id="feed-a", source_name="Feed A", publisher_domain="a.example.com",
            summary="Stable release", importance_score=0.8,
        ).model_dump(mode="json"),
        Article(
            id="2", title="Open source agent framework reaches stable release", url="https://b.example.net/2",
            source_id="feed-b", source_name="Feed B", publisher_domain="b.example.net",
            summary="Stable release", importance_score=0.7,
        ).model_dump(mode="json"),
        Article(
            id="3", title="Open source agent framework reaches stable release", url="https://b.example.net/3",
            source_id="feed-b-2", source_name="Feed B duplicate feed", publisher_domain="b.example.net",
            summary="Stable release", importance_score=0.6,
        ).model_dump(mode="json"),
    ]
    updated, events, _merge_info = cluster_articles(articles)
    assert len(events) == 1
    assert events[0]["source_count"] == 2
    assert len(events[0]["article_ids"]) == 3
    assert all(item["event_id"] == events[0]["id"] for item in updated)


def test_normalize_articles_assigns_registrable_publisher_domains():
    common = {"source_id": "feed", "source_name": "Feed", "content": "A new model was released."}
    articles = [
        Article(
            id="1", title="Release one", url="https://news.example.co.uk/post",
            publisher_domain="news.example.co.uk", **common,
        ).model_dump(mode="json"),
        Article(
            id="2", title="Release two", url="https://blog.example.co.uk/other",
            publisher_domain="", **common,
        ).model_dump(mode="json"),
    ]
    normalized = normalize_articles(articles)
    assert [item["publisher_domain"] for item in normalized] == ["example.co.uk", "example.co.uk"]


def test_cluster_articles_collapses_subdomains_to_one_publisher():
    articles = [
        Article(
            id="1", title="Open source agent framework reaches stable release", url="https://news.example.com/1",
            source_id="feed-a", source_name="Feed A", publisher_domain="news.example.com",
            importance_score=0.8,
        ).model_dump(mode="json"),
        Article(
            id="2", title="Open source agent framework reaches stable release", url="https://blog.example.com/2",
            source_id="feed-b", source_name="Feed B", publisher_domain="blog.example.com",
            importance_score=0.7,
        ).model_dump(mode="json"),
    ]
    _, events, _ = cluster_articles(articles)
    assert len(events) == 1
    assert events[0]["source_count"] == 1
    assert events[0]["source_domains"] == ["example.com"]


def test_cluster_articles_keeps_private_suffix_hosts_separate():
    articles = [
        Article(
            id="1", title="Open source agent framework reaches stable release", url="https://foo.github.io/1",
            source_id="feed-a", source_name="Feed A", publisher_domain="foo.github.io",
            importance_score=0.8,
        ).model_dump(mode="json"),
        Article(
            id="2", title="Open source agent framework reaches stable release", url="https://bar.github.io/2",
            source_id="feed-b", source_name="Feed B", publisher_domain="bar.github.io",
            importance_score=0.7,
        ).model_dump(mode="json"),
    ]
    _, events, _ = cluster_articles(articles)
    assert len(events) == 1
    assert events[0]["source_count"] == 2
    assert events[0]["source_domains"] == ["bar.github.io", "foo.github.io"]


def test_adjacent_releases_are_never_merged_by_the_title_pass():
    """A release number is a hard signal: these titles score 0.95 by similarity, and the
    eval set marks them as different events (adjacent versions of one package)."""
    from difflib import SequenceMatcher

    from app.graph.nodes import _title_clusters

    titles = ["langgraph-sdk==0.4.13", "langgraph-sdk==0.4.12", "langgraph-sdk==0.4.11"]
    assert SequenceMatcher(None, titles[0].lower(), titles[1].lower()).ratio() > 0.9
    parsed = [_release(article_id, title) for article_id, title in enumerate(titles, start=1)]
    clusters = _title_clusters(parsed, threshold=0.5)  # even a very low threshold must not merge them
    assert [len(group) for group in clusters] == [1, 1, 1]


def test_sibling_packages_with_different_versions_stay_separate():
    from app.graph.nodes import _title_clusters

    parsed = [_release(1, "langgraph-cli==0.4.42"), _release(2, "langgraph-sdk==0.4.14")]
    assert len(_title_clusters(parsed, threshold=0.5)) == 2


def test_same_version_different_wording_still_merges():
    from app.graph.nodes import _title_clusters

    parsed = [_release(1, "vLLM v0.33.0 released"), _release(2, "vLLM v0.33.0 released today")]
    clusters = _title_clusters(parsed, threshold=0.78)
    assert len(clusters) == 1 and len(clusters[0]) == 2


def test_version_signature_only_counts_release_numbers():
    from app.graph.nodes import _version_signature

    assert _version_signature("vLLM v0.33.0 drops CUDA 12.9") == {"0.33.0", "12.9"}
    assert _version_signature("GPT-4 vs GPT-5 benchmarks") == set()  # single numbers are not versions
    assert _version_signature("no numbers here") == set()


def _release(article_id: int, title: str) -> Article:
    return Article(
        id=str(article_id),
        title=title,
        url=f"https://example.com/release/{article_id}",
        source_id="github:release",
        source_name="GitHub releases",
        publisher_domain="example.com",
        importance_score=0.5,
    )


def test_normalize_url_rejects_unsupported_urls():
    import pytest

    from app.graph.nodes import normalize_url

    with pytest.raises(ValueError):
        normalize_url("ftp://example.com/x")
    with pytest.raises(ValueError):
        normalize_url("not a url at all")
    with pytest.raises(ValueError):
        normalize_url("http://example.com:99999/x")


async def test_ensure_public_http_url_blocks_private_targets():
    import pytest

    from app.security import UnsafeURL, ensure_public_http_url

    for blocked in [
        "http://127.0.0.1/feed",
        "http://10.0.0.5/feed",
        "http://localhost/feed",
        "http://[::1]/feed",
        "ftp://example.com/x",
    ]:
        with pytest.raises(UnsafeURL):
            await ensure_public_http_url(blocked)

    await ensure_public_http_url("http://8.8.8.8/feed")  # public IP literal passes


def test_normalize_articles_drops_malformed_urls_without_crashing():
    common = {"title": "AI agent update", "source_id": "feed", "source_name": "Feed", "content": "x"}
    articles = [
        Article(id="1", url="http://example.com:99999/x", **common).model_dump(mode="json"),
        Article(id="2", url="not a url", **common).model_dump(mode="json"),
        Article(id="3", url="https://example.com/good", **common).model_dump(mode="json"),
    ]
    kept = normalize_articles(articles)
    assert [a["id"] for a in kept] == ["3"]


def test_cluster_articles_links_members_to_known_events():
    known = [
        {
            "id": "known-event",
            "title": "Open source agent framework reaches stable release",
            "article_ids": ["1", "2"],
            "source_domains": ["a.example.com", "b.example.net"],
            "importance_score": 0.6,
            "first_seen": "2026-11-01T00:00:00+00:00",
            "last_seen": "2026-11-05T00:00:00+00:00",
        }
    ]
    articles = [
        Article(
            id="1", title="Open source agent framework reaches stable release", url="https://a.example.com/1",
            source_id="feed-a", source_name="Feed A", publisher_domain="a.example.com", importance_score=0.8,
        ).model_dump(mode="json"),
        Article(
            id="3", title="Open source agent framework reaches stable release", url="https://c.example.org/3",
            source_id="feed-c", source_name="Feed C", publisher_domain="c.example.org", importance_score=0.7,
        ).model_dump(mode="json"),
    ]
    updated, events, merge_info = cluster_articles(articles, known_events=known)
    assert len(events) == 1
    assert events[0]["id"] == "known-event"
    assert sorted(events[0]["article_ids"]) == ["1", "2", "3"]
    assert sorted(events[0]["source_domains"]) == ["example.com", "example.net", "example.org"]
    assert events[0]["first_seen"].startswith("2026-11-01T00:00:00")
    assert merge_info["linked_events"] == 1
    assert all(item["event_id"] == "known-event" for item in updated)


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
    assert db.health() == {"database": "ok", "articles": 1, "events": 1, "runs": 1, "briefs": 0}


def test_brief_storage_roundtrip_and_window_query(tmp_path):
    import json
    from datetime import UTC, datetime, timedelta

    from app.storage.database import Database

    db = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    db.initialize()

    now = datetime.now(UTC)
    fresh = {"id": "fresh", "importance_score": 0.9, "last_seen": now.isoformat()}
    stale = {"id": "stale", "importance_score": 0.95, "last_seen": (now - timedelta(days=3)).isoformat()}
    db.save_results([], [fresh, stale], "run-1", now.isoformat(), {}, [])

    windowed = db.get_events_in_window(hours=24, limit=10)
    assert [event["id"] for event in windowed] == ["fresh"]

    db.save_brief("2026-11-10", now.isoformat(), 24, 1, "# brief", json.dumps({"brief_date": "2026-11-10"}))
    db.save_brief("2026-11-10", now.isoformat(), 24, 2, "# brief updated", json.dumps({"event_count": 2}))
    latest = db.get_latest_brief()
    assert latest is not None
    assert latest["markdown"] == "# brief updated"  # same date replaces, no duplicate rows
    assert db.list_briefs() == [
        {"brief_date": "2026-11-10", "generated_at": now.isoformat(), "window_hours": 24, "event_count": 2}
    ]
    assert db.health()["briefs"] == 1


# --------------------------------------------- provenance in event assembly ---


def _evidence_article(
    article_id: str,
    domain: str,
    *,
    importance: float = 0.8,
    source_id: str = "feed",
    source_name: str = "Feed",
    url: str | None = None,
    content: str = "Distinct body text.",
) -> Article:
    return Article(
        id=article_id,
        title="Agent framework reaches 1.0",
        url=url or f"https://{domain}/{article_id}",
        source_id=source_id,
        source_name=source_name,
        publisher_domain=domain,
        importance_score=importance,
        content=content,
    )


def test_assemble_events_score_uses_verified_publishers_not_relay_volume():
    """Three publishers, one of them evidence: the boost must follow the evidence."""
    official = _evidence_article("a1", "openai.com", importance=0.9, content="Official announcement body.")
    relay = _evidence_article(
        "a2",
        "mastodon.social",
        source_name="Mastodon",
        url="https://mastodon.social/@watcher/117630",
        content="Toot pointing at the official note: https://openai.com/index/x",
    )
    farm = _evidence_article("a3", "olud.ai", content="Model-info farm write-up.")

    _updated, events, _info = _assemble_events([[official, relay, farm]])
    event = events[0]
    assert event["evidence_tier"] == "primary"
    assert event["source_count"] == 3  # the transparent total still shows the relays
    assert event["verified_source_count"] == 1
    assert event["verified_source_owners"] == ["OpenAI"]
    assert event["corroborated"] is False
    assert event["importance_score"] == 0.9 * 0.8 + 0.05
    assert "multiple_independent_publishers" in event["reasons"]
    assert "multiple_verified_publishers" not in event["reasons"]


def test_assemble_events_keeps_a_social_only_story_below_the_gate():
    toot = _evidence_article(
        "a1", "bsky.app", source_id="bsky:watcher", source_name="Bluesky", content="Timeline chatter body."
    )
    farm = _evidence_article("a2", "olud.ai", importance=0.7, content="Farm summary body.")

    _updated, events, _info = _assemble_events([[toot, farm]])
    event = events[0]
    assert event["evidence_tier"] == "social"
    assert event["verified_source_count"] == 0
    assert event["verified_source_owners"] == []
    assert event["corroborated"] is False
    assert event["importance_score"] == 0.8 * 0.8  # no publisher boost at all


def test_history_merge_unions_evidence_and_never_downgrades_it():
    """A story re-seen as a toot must not erase the official evidence an earlier run stored."""
    known = [
        {
            "id": "ev-known",
            "title": "智能体框架达到 1.0",
            "summary": "官方发布。",
            "category": "product_update",
            "article_ids": ["a-old"],
            "source_count": 1,
            "source_domains": ["openai.com"],
            "source_owners": ["OpenAI"],
            "importance_score": 0.7,
            "first_seen": "2026-11-09T00:00:00+00:00",
            "last_seen": "2026-11-09T00:00:00+00:00",
            "evidence_tier": "primary",
            "evidence_flags": ["cites_trusted_source"],
            "verified_source_count": 1,
            "verified_source_owners": ["OpenAI"],
            "corroborated": False,
        }
    ]
    old = _evidence_article(
        "a-old",
        "mastodon.social",
        source_name="Mastodon",
        url="https://mastodon.social/@watcher/117631",
        content="Re-collected as a toot body.",
    )
    fresh = _evidence_article("a-new", "olud.ai", content="Another farm copy body.")

    _updated, events, info = _assemble_events([[old, fresh]], known)
    assert info["linked_events"] == 1
    event = events[0]
    assert event["id"] == "ev-known"
    assert event["evidence_tier"] == "primary"
    assert event["verified_source_owners"] == ["OpenAI"]
    assert event["verified_source_count"] == 1
    assert "cites_trusted_source" in event["evidence_flags"]


def test_analyze_node_stamps_evidence_and_counts_trusted_articles(tmp_path, monkeypatch):
    """The tier is a policy decision, so it is stamped even when the model is off."""
    import asyncio

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("LLM_ENABLED", "false")
    get_settings.cache_clear()

    articles = [
        _evidence_article("a1", "openai.com", content="Official announcement body.").model_dump(mode="json"),
        _evidence_article(
            "a2",
            "mastodon.social",
            source_name="Mastodon",
            url="https://mastodon.social/@watcher/117632",
            content="Toot body linking https://olud.ai/glm-5-3",
        ).model_dump(mode="json"),
    ]
    result = asyncio.run(analyze_node({"articles": articles, "errors": [], "stats": {}}))

    tiers = {item["id"]: item["evidence_tier"] for item in result["articles"]}
    assert tiers == {"a1": "primary", "a2": "aggregator"}
    assert result["stats"]["articles_trusted"] == 1
    assert result["stats"]["articles_unverified"] == 1
