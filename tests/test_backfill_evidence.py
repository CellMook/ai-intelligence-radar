"""One-off provenance backfill for rows stored before tiering existed.

The tier rules are deterministic, so old rows must be upgradeable without
re-collecting or re-running the model. Two things matter: the stored payload
gains the verdict, and the *column* that the dashboard sorts on is recomputed
with the same formula the pipeline now uses (verified publishers only).
"""

from app.cli import backfill_evidence
from app.config import get_settings
from app.storage.database import Database

STAMP = "2026-11-10T00:00:00+00:00"


def _seed(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    articles = [
        {
            "id": "a1",
            "title": "官方公告",
            "url": "https://openai.com/index/release",
            "source_id": "rss-openai",
            "source_name": "OpenAI Blog",
            "publisher_domain": "openai.com",
            "content": "Official announcement body.",
            "summary": "官方发布。",
            "published_at": STAMP,
            "importance_score": 0.9,
            "relevance_score": 0.8,
        },
        {
            "id": "a2",
            "title": "转发讨论",
            "url": "https://mastodon.social/@watcher/117630",
            "source_id": "rss-mastodon",
            "source_name": "Mastodon",
            "publisher_domain": "mastodon.social",
            "content": "Toot body about the release.",
            "importance_score": 0.7,
            "relevance_score": 0.6,
        },
    ]
    events = [
        {
            "id": "e-release",
            "title": "转发讨论",
            "summary": "旧事件误用了社交摘要。",
            "category": "general",
            "article_ids": ["a1", "a2"],
            "source_count": 2,
            "source_domains": ["openai.com", "mastodon.social"],
            "source_owners": ["OpenAI", "mastodon.social"],
            "importance_score": 0.79,  # the old formula's social-relay boost
            "first_seen": STAMP,
            "last_seen": STAMP,
        },
        {
            "id": "e-orphan",
            "title": "文章已被清理的事件",
            "summary": "",
            "category": "general",
            "article_ids": ["a-gone"],
            "source_count": 1,
            "source_domains": ["example.com"],
            "source_owners": ["example.com"],
            "importance_score": 0.42,
            "first_seen": STAMP,
            "last_seen": STAMP,
        },
    ]
    database.save_results(articles, events, "run-1", STAMP, {}, [])
    return database


def _use(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()


def test_backfill_stamps_tiers_and_recalculates_the_sort_column(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    backfill_evidence()

    printout = capsys.readouterr().out
    assert "文章分级：primary=1，authoritative=0，social=1，aggregator=0，unknown=0" in printout
    assert "可信 1 / 未证实 1 / 多源印证 0" in printout

    articles = {item["id"]: item for item in database.list_articles()}
    assert articles["a1"]["evidence_tier"] == "primary"
    assert articles["a2"]["evidence_tier"] == "social"

    event = next(item for item in database.list_events() if item["id"] == "e-release")
    assert event["evidence_tier"] == "primary"
    assert event["title"] == "官方公告"
    assert event["summary"] == "官方发布。"
    assert event["headline_article_id"] == "a1"
    assert event["last_trusted_at"] == "2026-11-10T00:00:00Z"
    assert event["verified_source_count"] == 1
    assert event["verified_source_owners"] == ["OpenAI"]
    assert event["corroborated"] is False
    # The stored 0.79 carried a relay boost; after the backfill only evidence counts.
    assert event["importance_score"] == 0.9 * 0.8 + 0.05
    # The column, not just the payload: this is what the dashboard orders by.
    by_importance = [item["id"] for item in database.list_events(sort="importance")]
    assert by_importance[0] == "e-release"


def test_backfill_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    backfill_evidence(dry_run=True)

    printout = capsys.readouterr().out
    assert "--dry-run：未写入数据库" in printout
    event = next(item for item in database.list_events() if item["id"] == "e-release")
    assert "evidence_tier" not in event  # untouched: still a pre-tiering payload
    assert event["importance_score"] == 0.79


def test_event_without_members_stays_unverified_and_keeps_its_score(tmp_path, monkeypatch):
    database = _seed(tmp_path)
    _use(tmp_path, monkeypatch)

    backfill_evidence()

    event = next(item for item in database.list_events() if item["id"] == "e-orphan")
    assert event["evidence_tier"] == "unknown"
    assert "missing_members" in event["evidence_flags"]
    assert event["verified_source_count"] == 0
    assert event["importance_score"] == 0.42
