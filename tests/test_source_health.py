"""Source health: counters, backoff skipping in collect, and the operator surface.

The point of the feature is measurable: a feed that is permanently unreachable on
this network must stop costing a request timeout on every run, and an operator
must be able to see why and force a retry.
"""

from datetime import UTC, datetime, timedelta

import pytest
import yaml

from app.api.routes import router
from app.cli import sources_command
from app.config import get_settings
from app.graph.nodes import collect_node
from app.sources.health import backoff_seconds_left, health_report
from app.sources.rss import RSSSource
from app.storage.database import Database

BAD_ID = "feed-dead"
GOOD_ID = "feed-alive"


def _db(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    return database


def _two_feed_config(tmp_path, monkeypatch, **extra_env) -> None:
    """One reachable feed and one that always raises, for backoff experiments."""
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [
                    {"id": GOOD_ID, "name": "Alive", "url": "https://feeds.example.com/alive.xml"},
                    {"id": BAD_ID, "name": "Dead", "url": "https://feeds.example.com/dead.xml"},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("SSRF_GUARD", "false")
    monkeypatch.setenv("SOURCE_BACKOFF_AFTER_FAILURES", "3")
    monkeypatch.setenv("SOURCE_BACKOFF_SECONDS", "3600")
    for key, value in extra_env.items():
        monkeypatch.setenv(key, str(value))
    get_settings.cache_clear()


@pytest.fixture()
def flaky_rss(monkeypatch):
    """RSS fetch that always fails for BAD_ID and succeeds for the rest."""
    calls: dict[str, int] = {}

    async def fake_fetch(self):
        calls[self.source_id] = calls.get(self.source_id, 0) + 1
        if self.source_id == BAD_ID:
            raise TimeoutError("connect timeout")
        return []

    monkeypatch.setattr(RSSSource, "fetch", fake_fetch)
    return calls


async def _collect_once() -> dict:
    """Run the collect node and return only its stats block."""
    return (await collect_node({"articles": [], "errors": [], "stats": {}}))["stats"]


# --- counters -----------------------------------------------------------------


def test_failures_accumulate_and_a_success_resets_the_streak(tmp_path):
    db = _db(tmp_path)
    for _ in range(3):
        db.record_source_result(BAD_ID, "rss", ok=False, latency_ms=20_000, error="ConnectTimeout: x")

    row = db.get_source_health_map()[BAD_ID]
    assert (row["failures"], row["successes"], row["consecutive_failures"]) == (3, 0, 3)
    assert row["avg_latency_ms"] == 20_000
    assert row["last_error"] == "ConnectTimeout: x"

    db.record_source_result(BAD_ID, "rss", ok=True, latency_ms=300, articles=5)
    row = db.get_source_health_map()[BAD_ID]
    assert (row["failures"], row["successes"], row["consecutive_failures"]) == (3, 1, 0)
    # running average over 4 attempts: (20000*3 + 300) / 4
    assert row["avg_latency_ms"] == pytest.approx(15_075)
    assert row["articles_total"] == 5
    assert row["last_success_at"] and row["last_failure_at"]  # both kept for triage

    db.record_source_result("github:langchain-ai/langgraph", "github", ok=True, latency_ms=800, articles=2)
    assert db.get_source_health_map()["github:langchain-ai/langgraph"]["source_type"] == "github"
    assert db.get_source_health()[0]["source_id"] == BAD_ID  # worst first


def test_reset_clears_counters_for_one_or_all_sources(tmp_path):
    db = _db(tmp_path)
    db.record_source_result(BAD_ID, "rss", ok=False, latency_ms=1, error="boom")
    db.record_source_result(GOOD_ID, "rss", ok=True, latency_ms=1)
    assert db.reset_source_health(BAD_ID) == 1
    assert set(db.get_source_health_map()) == {GOOD_ID}
    assert db.reset_source_health() == 1
    assert db.get_source_health_map() == {}


# --- the backoff decision -----------------------------------------------------


def test_backoff_window_and_report_status():
    now = datetime(2026, 11, 10, 12, 0, tzinfo=UTC)
    failed_recently = {"consecutive_failures": 3, "last_failure_at": (now - timedelta(seconds=1800)).isoformat()}
    failed_long_ago = {"consecutive_failures": 5, "last_failure_at": (now - timedelta(seconds=3700)).isoformat()}
    never_failed = {"consecutive_failures": 0, "last_failure_at": None}

    assert backoff_seconds_left(failed_recently, after_failures=3, backoff_seconds=3600, now=now) == 1800
    assert backoff_seconds_left(failed_long_ago, after_failures=3, backoff_seconds=3600, now=now) is None
    assert backoff_seconds_left(never_failed, after_failures=3, backoff_seconds=3600, now=now) is None
    assert backoff_seconds_left(None, after_failures=3, backoff_seconds=3600, now=now) is None

    rows = [
        {"source_id": "a", "consecutive_failures": 0, "last_failure_at": None},
        {"source_id": "b", "consecutive_failures": 1, "last_failure_at": now.isoformat()},
        {"source_id": "c", "consecutive_failures": 4, "last_failure_at": (now - timedelta(seconds=60)).isoformat()},
        {"source_id": "d", "consecutive_failures": 4, "last_failure_at": (now - timedelta(seconds=7200)).isoformat()},
    ]
    statuses = {row["source_id"]: row["status"] for row in health_report(rows, after_failures=3, backoff_seconds=3600, now=now)}
    assert statuses == {"a": "healthy", "b": "degraded", "c": "backoff", "d": "due"}


async def test_dead_source_is_skipped_once_backoff_starts(tmp_path, monkeypatch, flaky_rss):
    _two_feed_config(tmp_path, monkeypatch)

    for run in range(1, 4):
        stats = await _collect_once()
        assert stats["sources_in_backoff"] == 0
        assert stats["sources_active"] == 2
        assert flaky_rss[BAD_ID] == run

    # Fourth run: three consecutive failures are enough, the fetch is not attempted.
    stats = await _collect_once()
    assert flaky_rss[BAD_ID] == 3, "dead source must not be fetched while in backoff"
    assert flaky_rss[GOOD_ID] == 4
    assert stats["sources_configured"] == 2
    assert stats["sources_active"] == 1
    assert stats["sources_in_backoff"] == 1
    assert stats["source_backoff"] == [
        {"source": BAD_ID, "consecutive_failures": 3, "retry_in_seconds": pytest.approx(3600, abs=5)}
    ]
    assert [item["source"] for item in stats["source_results"] if item["status"] == "ok"] == [GOOD_ID]

    row = Database(get_settings().database_url).get_source_health_map()[BAD_ID]
    assert row["consecutive_failures"] == 3  # skipping neither adds nor resets failures


async def test_backoff_expiry_retries_and_a_repaired_source_recovers(tmp_path, monkeypatch, flaky_rss):
    _two_feed_config(tmp_path, monkeypatch)
    database = Database(get_settings().database_url)
    database.initialize()
    stale = (datetime.now(UTC) - timedelta(seconds=3700)).isoformat()
    for source_id, failure_at in ((BAD_ID, stale), (GOOD_ID, datetime.now(UTC).isoformat())):
        for _ in range(4):
            database.record_source_result(source_id, "rss", ok=False, latency_ms=1, error="ConnectTimeout")
        with database.connection() as conn:
            conn.execute("UPDATE source_health SET last_failure_at = ? WHERE source_id = ?", (failure_at, source_id))

    stats = await _collect_once()
    # BAD_ID's window expired, GOOD_ID's did not.
    assert flaky_rss == {BAD_ID: 1}
    assert stats["sources_active"] == 1
    assert stats["source_backoff"] == [
        {"source": GOOD_ID, "consecutive_failures": 4, "retry_in_seconds": pytest.approx(3600, abs=15)}
    ]
    assert flaky_rss[BAD_ID] == 1  # retried, and failed again
    assert Database(get_settings().database_url).get_source_health_map()[BAD_ID]["consecutive_failures"] == 5


async def test_repaired_source_resets_its_streak_and_stays_active(tmp_path, monkeypatch):
    """Expired backoff -> retried; success resets the streak so it is never skipped again."""
    _two_feed_config(tmp_path, monkeypatch)
    db = Database(get_settings().database_url)
    db.initialize()
    for _ in range(5):
        db.record_source_result(BAD_ID, "rss", ok=False, latency_ms=1, error="ConnectTimeout")
    stale = (datetime.now(UTC) - timedelta(seconds=3700)).isoformat()
    with db.connection() as conn:
        conn.execute("UPDATE source_health SET last_failure_at = ? WHERE source_id = ?", (stale, BAD_ID))

    async def now_working(self):
        return []

    monkeypatch.setattr(RSSSource, "fetch", now_working)

    first = await _collect_once()
    assert first["sources_in_backoff"] == 0
    assert first["sources_active"] == 2

    row = db.get_source_health_map()[BAD_ID]
    assert row["consecutive_failures"] == 0 and row["successes"] == 1 and row["failures"] == 5

    second = await _collect_once()
    assert second["sources_in_backoff"] == 0


async def test_collect_records_ssrf_rejections_as_source_failures(tmp_path, monkeypatch):
    """A blocked feed URL is a source failure, and counts toward backoff like any other."""
    _two_feed_config(tmp_path, monkeypatch, SSRF_GUARD="true")

    async def unreachable(self):  # must never be reached: the guard rejects first
        raise AssertionError("fetch should not run for a rejected URL")

    monkeypatch.setattr(RSSSource, "fetch", unreachable)

    stats = await _collect_once()
    assert stats["sources_active"] == 2  # attempted, but each one is rejected before fetching
    assert stats["raw_articles"] == 0
    health = Database(get_settings().database_url).get_source_health_map()
    assert health[BAD_ID]["consecutive_failures"] == 1
    assert health[BAD_ID]["last_error"].startswith("unsafe_feed_url:")


# --- operator surface ---------------------------------------------------------


def test_cli_sources_table_and_reset(tmp_path, monkeypatch, capsys):
    _two_feed_config(tmp_path, monkeypatch)
    db = Database(get_settings().database_url)
    db.initialize()
    db.record_source_result(BAD_ID, "rss", ok=False, latency_ms=20_000, error="ConnectTimeout: dead feed")
    db.record_source_result(GOOD_ID, "rss", ok=True, latency_ms=240, articles=7)

    sources_command()
    printed = capsys.readouterr().out
    assert BAD_ID in printed and GOOD_ID in printed
    assert "degraded" in printed
    assert "ConnectTimeout: dead feed" in printed

    sources_command(reset_source=BAD_ID)
    out = capsys.readouterr().out
    assert f"已清除信源 {BAD_ID}" in out
    assert db.get_source_health_map().keys() == {GOOD_ID}

    sources_command(reset_all=True)
    assert "已清空 1 条" in capsys.readouterr().out
    assert db.get_source_health_map() == {}

    sources_command()
    assert "还没有信源健康记录" in capsys.readouterr().out


def test_api_exposes_health_and_reset(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    _two_feed_config(tmp_path, monkeypatch)
    db = Database(get_settings().database_url)
    db.initialize()
    for _ in range(3):
        db.record_source_result(BAD_ID, "rss", ok=False, latency_ms=20_000, error="ConnectTimeout")
    db.record_source_result(GOOD_ID, "rss", ok=True, latency_ms=120, articles=4)

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    with TestClient(app) as client:
        report = client.get("/api/v1/sources/health").json()
        assert report["summary"] == {"sources": 2, "healthy": 1, "degraded": 0, "backoff": 1, "due": 0}
        dead = next(row for row in report["items"] if row["source_id"] == BAD_ID)
        assert dead["status"] == "backoff" and 0 < dead["retry_in_seconds"] <= 3600

        assert client.post("/api/v1/sources/reset", params={"source_id": "nope"}).status_code == 404
        assert client.post("/api/v1/sources/reset", params={"source_id": BAD_ID}).json() == {"reset_sources": 1}
        after = client.get("/api/v1/sources/health").json()
        assert after["summary"]["sources"] == 1
        assert client.post("/api/v1/sources/reset").json() == {"reset_sources": 1}


def test_run_id_and_source_ids_with_colons_survive_the_api(tmp_path, monkeypatch):
    """Source ids look like `github:owner/name`; they must work as query params."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    _two_feed_config(tmp_path, monkeypatch)
    db = Database(get_settings().database_url)
    db.initialize()
    source_id = "github:langchain-ai/langgraph"
    db.record_source_result(source_id, "github", ok=False, latency_ms=50, error="HTTP 403")
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    with TestClient(app) as client:
        assert client.post("/api/v1/sources/reset", params={"source_id": source_id}).json() == {"reset_sources": 1}
