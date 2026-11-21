"""Freshness watchdog: a stale library must not look like a quiet news cycle.

The failure this exists for is real, not hypothetical — the systemd timer fired on
schedule for four days while its service could not exec (`status=203/EXEC`), and
the dashboard kept presenting the last good data with no sign of the outage. So
the age of the newest *successful* run is a first-class value: computed once on
the server, shown on every dashboard tab and in `airadar sources`.
"""

import json
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.cli import sources_command
from app.config import get_settings
from app.freshness import data_freshness
from app.graph.runner import start_run
from app.storage.database import Database, parse_run_time

NOW = datetime(2026, 11, 18, 10, 0, tzinfo=UTC)


def _db(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    return database


def _run(database: Database, run_id: str, *, status: str, started_at: str, finished_at: str | None, errors: str = "[]") -> None:
    """Insert one run row with explicit timestamps (and optionally error payloads)."""
    database.begin_run(run_id, started_at)
    if finished_at is None:
        with database.connection() as conn:
            conn.execute("UPDATE runs SET status = ?, errors = ? WHERE run_id = ?", (status, errors, run_id))
        return
    database.patch_run(run_id, status=status, finish=True)
    with database.connection() as conn:
        conn.execute("UPDATE runs SET finished_at = ?, errors = ? WHERE run_id = ?", (finished_at, errors, run_id))


def test_parse_run_time_normalises_both_column_shapes():
    assert parse_run_time("2026-11-18 04:24:46") == datetime(2026, 11, 18, 4, 24, 46, tzinfo=UTC)
    assert parse_run_time("2026-11-17T22:19:42.9+00:00") == datetime(2026, 11, 17, 22, 19, 42, 900000, tzinfo=UTC)
    assert parse_run_time("2026-11-17T22:19:42Z") == datetime(2026, 11, 17, 22, 19, 42, tzinfo=UTC)
    assert parse_run_time("not a time") is None
    assert parse_run_time(None) is None
    assert parse_run_time("") is None


def test_no_runs_is_its_own_state(tmp_path):
    freshness = data_freshness(_db(tmp_path), max_age_hours=8, now=NOW, unfinished_count=0)
    assert freshness["state"] == "never_ran"
    assert freshness["stale"] is True
    assert freshness["age_hours"] is None
    assert "没有任何成功完成的运行" in freshness["message"]


def test_recent_run_is_inside_the_threshold(tmp_path):
    database = _db(tmp_path)
    _run(database, "r1", status="completed", started_at="2026-11-18T04:16:11+00:00", finished_at="2026-11-18 04:24:46")

    freshness = data_freshness(database, max_age_hours=8, now=NOW, unfinished_count=0)
    assert freshness["state"] == "ok"
    assert freshness["stale"] is False
    assert freshness["age_hours"] == round((NOW - datetime(2026, 11, 18, 4, 24, 46, tzinfo=UTC)).total_seconds() / 3600, 2)
    assert freshness["last_run_id"] == "r1"


def test_run_older_than_the_threshold_is_stale_and_says_where_to_look(tmp_path):
    database = _db(tmp_path)
    _run(
        database,
        "r-old",
        status="completed_with_errors",
        started_at="2026-11-17T22:15:12+00:00",
        finished_at="2026-11-17 22:19:42",
        errors='[{"source": "reddit_langchain", "error": "429 Too Many Requests"}]',
    )

    freshness = data_freshness(database, max_age_hours=8, now=NOW, unfinished_count=0)
    assert freshness["state"] == "stale"
    assert freshness["stale"] is True
    assert freshness["age_hours"] > 8
    # A stale verdict is only useful if it names the next command to run.
    assert "systemctl status airadar-run.timer" in freshness["message"]
    # `completed_with_errors` still delivered data, and its error count rides along.
    assert freshness["last_run_status"] == "completed_with_errors"
    assert freshness["last_run_errors"] == 1


def test_a_run_still_in_flight_explains_the_gap(tmp_path):
    database = _db(tmp_path)
    _run(database, "r-live", status="running", started_at="2026-11-18T09:55:00+00:00", finished_at=None)

    freshness = data_freshness(database, max_age_hours=8, now=NOW)
    # finished_at IS NULL is not a delivery, however recent the start looks.
    assert freshness["state"] == "never_ran"
    assert freshness["unfinished_runs"] == 1
    assert "未完成的运行" in freshness["message"]


def test_newest_run_survives_the_two_timestamp_formats(tmp_path):
    """`ORDER BY finished_at DESC` would pick the wrong row here.

    `finished_at` is naive UTC from `datetime('now')`, `started_at` is ISO-8601 with
    an offset; a space sorts before `T`, so string ordering prefers the earlier row.
    """
    database = _db(tmp_path)
    _run(database, "r-naive", status="completed", started_at="2026-11-18T04:16:11+00:00", finished_at="2026-11-18 04:24:46")
    _run(database, "r-iso", status="completed", started_at="2026-11-18T04:55:00+00:00", finished_at="2026-11-18T05:00:00+00:00")

    latest = database.get_latest_finished_run()
    assert latest is not None and latest["run_id"] == "r-iso"
    freshness = data_freshness(database, max_age_hours=8, now=NOW, unfinished_count=0)
    assert freshness["age_hours"] == 5.0


def test_threshold_comes_from_settings_and_reaches_the_api(tmp_path, monkeypatch):
    database = _db(tmp_path)
    _run(database, "r1", status="completed", started_at="2026-11-17T22:15:12+00:00", finished_at="2026-11-17 22:19:42")
    monkeypatch.setenv("DATA_FRESHNESS_HOURS", "1")
    get_settings.cache_clear()

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    payload = TestClient(app).get("/api/v1/health").json()

    assert payload["freshness"]["max_age_hours"] == 1.0
    assert payload["freshness"]["stale"] is True
    assert payload["freshness"]["state"] == "stale"
    # The counts the dashboard already showed stay intact.
    assert payload["status"] == "ok" and payload["runs"] == 1


def test_sources_command_leads_with_freshness(tmp_path, monkeypatch, capsys):
    database = _db(tmp_path)
    _run(database, "r1", status="completed", started_at="2026-11-17T22:15:12+00:00", finished_at="2026-11-17 22:19:42")
    monkeypatch.setenv("DATA_FRESHNESS_HOURS", "1")
    get_settings.cache_clear()

    sources_command()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("⚠ 数据新鲜度：")
    assert "最近一次成功运行在" in lines[0]


def test_threshold_is_a_margin_over_the_schedule_not_a_coincidence(tmp_path):
    """A gap of one schedule interval plus a slow run is normal, not an outage."""
    database = _db(tmp_path)
    settings = get_settings()
    gap_hours = settings.schedule_interval_minutes / 60
    finished = NOW - timedelta(hours=gap_hours + 1)
    _run(
        database,
        "r-scheduled",
        status="completed",
        started_at=finished.isoformat(),
        finished_at=finished.strftime("%Y-%m-%d %H:%M:%S"),
    )

    fresh = data_freshness(database, max_age_hours=settings.data_freshness_hours, now=NOW, unfinished_count=0)
    assert fresh["state"] == "ok", f"default {settings.data_freshness_hours}h must tolerate a {gap_hours}h cadence"


async def test_failed_and_backoff_runs_keep_the_last_valid_collection_and_brief(tmp_path, monkeypatch):
    class Feed:
        source_id = "fixture"
        source_type = "rss"
        available = True

        async def fetch(self):
            if not self.available:
                raise TimeoutError("fixture unavailable")
            return []

    feed = Feed()
    monkeypatch.setenv("SOURCE_BACKOFF_AFTER_FAILURES", "1")
    get_settings.cache_clear()
    monkeypatch.setattr("app.graph.nodes.build_sources", lambda *args: [feed])
    database = _db(tmp_path)

    first = await start_run()
    brief = database.get_latest_brief()
    fresh = data_freshness(database, max_age_hours=8)
    assert fresh["state"] == "ok"
    assert fresh["coverage"] == {"configured": 1, "succeeded": 1, "failed": 0, "backoff": 0}

    feed.available = False
    for status in ("error", "backoff"):
        result = await start_run()
        assert result["stats"]["source_results"][0]["status"] == status
        fresh = data_freshness(database, max_age_hours=8)
        assert fresh["state"] == "no_coverage" and fresh["stale"]
        assert fresh["last_run_id"] == first["run_id"]
        assert fresh["coverage"]["succeeded"] == 0
        assert database.get_latest_brief() == brief


def test_partial_collection_reports_coverage_without_marking_it_stale(tmp_path):
    database = _db(tmp_path)
    _run(database, "partial", status="completed_with_errors", started_at=NOW.isoformat(), finished_at=NOW.isoformat())
    with database.connection() as conn:
        stats = {"source_results": [{"status": "ok", "articles": 0}, {"status": "error"}, {"status": "backoff"}]}
        conn.execute("UPDATE runs SET stats = ? WHERE run_id = 'partial'", (json.dumps(stats),))
    fresh = data_freshness(database, max_age_hours=8, now=NOW)
    assert fresh["state"] == "ok"
    assert fresh["coverage"] == {"configured": 3, "succeeded": 1, "failed": 1, "backoff": 1}
