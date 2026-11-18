"""Retiring a source: the rows it left behind must go, and events must not keep
evidence from publishers that were deleted.

Two hazards make this worth pinning down. Deleting articles while leaving their
events behind would keep a story looking "多源印证" on the hotspot board with only
one publisher still in the library; and deleting is irreversible, so the audit
mode and ``--dry-run`` must touch nothing.
"""

from app.cli import retire_sources
from app.config import get_settings
from app.storage.database import Database

STAMP = "2026-11-10T00:00:00+00:00"
LATER = "2026-11-11T00:00:00+00:00"
VECTOR_MODEL = "bge-m3-test"

SOURCES_YAML = """
rss:
  - id: rss-openai
    name: OpenAI Blog
    url: https://openai.com/blog/rss.xml
"""


def _seed(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    articles = [
        {
            "id": "a1",
            "title": "Official announcement",
            "summary": "官方公告摘要。",
            "url": "https://openai.com/index/release",
            "source_id": "rss-openai",
            "source_name": "OpenAI Blog",
            "publisher_domain": "openai.com",
            "content": "Official announcement body.",
            "importance_score": 0.9,
            "relevance_score": 0.8,
            "published_at": STAMP,
            "reasons": ["high_signal"],
        },
        {
            # Same story from a news site, but collected through the retired feed.
            "id": "a2",
            "title": "Official announcement (report)",
            "summary": "媒体报道摘要。",
            "url": "https://techcrunch.com/2026/11/10/release",
            "source_id": "ainews_smol",
            "source_name": "AI News Roundup",
            "publisher_domain": "techcrunch.com",
            "content": "A different write-up of the same release.",
            "importance_score": 0.85,
            "relevance_score": 0.8,
            "published_at": LATER,
            "reasons": ["high_signal"],
        },
        {
            # Only member of its own event: the event must disappear with it.
            "id": "a3",
            "title": "Farm repost",
            "url": "https://olud.ai/tools/release",
            "source_id": "ainews_smol",
            "source_name": "AI News Roundup",
            "publisher_domain": "olud.ai",
            "content": "Syndicated copy.",
            "importance_score": 0.7,
            "relevance_score": 0.6,
            "published_at": STAMP,
        },
        {
            "id": "a4",
            "title": "Unrelated post",
            "url": "https://openai.com/index/other",
            "source_id": "rss-openai",
            "source_name": "OpenAI Blog",
            "publisher_domain": "openai.com",
            "content": "Something else entirely.",
            "importance_score": 0.5,
            "relevance_score": 0.5,
            "published_at": STAMP,
        },
    ]
    events = [
        {
            "id": "e-mixed",
            "title": "官方发布公告（已定标题）",
            "summary": "官方公告摘要。",
            "category": "model",
            "article_ids": ["a1", "a2"],
            "source_count": 2,
            "source_domains": ["openai.com", "techcrunch.com"],
            "source_owners": ["OpenAI", "TechCrunch"],
            "importance_score": 0.8,
            "first_seen": STAMP,
            "last_seen": LATER,
            "reasons": ["high_signal", "multiple_independent_publishers", "multiple_verified_publishers"],
            "evidence_tier": "primary",
            "verified_source_count": 2,
            "verified_source_owners": ["OpenAI", "TechCrunch"],
            "corroborated": True,
        },
        {
            "id": "e-smol",
            "title": "内容农场转载事件",
            "article_ids": ["a3"],
            "source_count": 1,
            "source_domains": ["olud.ai"],
            "source_owners": ["olud.ai"],
            "importance_score": 0.56,
            "first_seen": STAMP,
            "last_seen": STAMP,
            "evidence_tier": "aggregator",
        },
        {
            "id": "e-keep",
            "title": "无关事件",
            "article_ids": ["a4"],
            "source_count": 1,
            "source_domains": ["openai.com"],
            "source_owners": ["OpenAI"],
            "importance_score": 0.45,
            "first_seen": STAMP,
            "last_seen": STAMP,
            "evidence_tier": "primary",
        },
    ]
    database.save_results(articles, events, "run-1", STAMP, {}, [])
    database.upsert_article_vectors(
        VECTOR_MODEL, {"a1": [0.1], "a2": [0.2], "a3": [0.3], "a4": [0.4]}
    )
    database.upsert_event_vectors(VECTOR_MODEL, {"e-mixed": [0.1], "e-smol": [0.2], "e-keep": [0.3]})
    # Both belong to the retired feed: they must not keep showing it on the dashboard.
    database.record_source_result("ainews_smol", "rss", ok=False, latency_ms=None, error="410 Gone")
    database.upsert_feed_override("ainews_smol", "https://old.example/feed", "https://new.example/feed")
    return database


def _use(tmp_path, monkeypatch) -> None:
    sources = tmp_path / "sources.yaml"
    sources.write_text(SOURCES_YAML, encoding="utf-8")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()


def test_without_source_it_lists_candidates_and_writes_nothing(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    retire_sources([])

    printout = capsys.readouterr().out
    assert "ainews_smol" in printout
    assert "rss-openai" not in printout  # in-use sources are not candidates
    assert len(database.list_articles()) == 4
    assert len(database.list_events()) == 3


def test_retire_deletes_articles_and_orphan_events_with_their_vectors(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    retire_sources(["ainews_smol"])

    printout = capsys.readouterr().out
    assert "将删除文章 2 篇" in printout
    assert "整条删除 1 个，按剩余成员重建 1 个" in printout

    assert sorted(item["id"] for item in database.list_articles()) == ["a1", "a4"]
    assert sorted(item["id"] for item in database.list_events()) == ["e-keep", "e-mixed"]
    # Embeddings go with their rows: an orphan vector would keep re-embedding text
    # that no longer exists.
    assert sorted(database.get_article_vectors(VECTOR_MODEL, ["a1", "a2", "a3", "a4"])) == ["a1", "a4"]
    assert sorted(database.get_event_vectors(VECTOR_MODEL, days=365)) == ["e-keep", "e-mixed"]
    # The retired source must stop appearing on the source-health page too.
    assert "ainews_smol" not in database.get_source_health_map()
    assert "ainews_smol" not in database.get_feed_overrides_map()


def test_retire_rebuilds_a_mixed_event_from_the_members_that_remain(tmp_path, monkeypatch):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    retire_sources(["ainews_smol"])

    event = next(item for item in database.list_events() if item["id"] == "e-mixed")
    assert event["article_ids"] == ["a1"]
    # The headline was rendered by the model (or curated): membership churn must
    # not regress it to a raw source title.
    assert event["title"] == "官方发布公告（已定标题）"
    # Corroboration came from the deleted publisher, so it is gone now.
    assert event["source_count"] == 1
    assert event["verified_source_count"] == 1
    assert event["corroborated"] is False
    assert event["source_domains"] == ["openai.com"]
    assert "multiple_independent_publishers" not in event["reasons"]
    assert "multiple_verified_publishers" not in event["reasons"]
    # The sort column follows the new evidence, like every other writer of it.
    assert event["importance_score"] == 0.9 * 0.8 + 0.05
    assert event["last_seen"].startswith("2026-11-10")


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    retire_sources(["ainews_smol"], dry_run=True)

    printout = capsys.readouterr().out
    assert "--dry-run：未写入数据库" in printout
    assert len(database.list_articles()) == 4
    assert len(database.list_events()) == 3
    event = next(item for item in database.list_events() if item["id"] == "e-mixed")
    assert event["corroborated"] is True
    assert "ainews_smol" in database.get_source_health_map()


def test_a_source_still_in_the_config_needs_force(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    retire_sources(["rss-openai"])

    printout = capsys.readouterr().out
    assert "--force" in printout
    assert len(database.list_articles()) == 4

    retire_sources(["rss-openai"], force=True)
    assert sorted(item["id"] for item in database.list_articles()) == ["a2", "a3"]
    # e-keep's only member was an rss-openai article, so that event goes too;
    # e-mixed survives on the article the retired feed happened to carry.
    assert sorted(item["id"] for item in database.list_events()) == ["e-mixed", "e-smol"]
    assert next(item for item in database.list_events() if item["id"] == "e-mixed")["verified_source_count"] == 1
