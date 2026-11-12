"""Paged listings and the SSE change stream.

Pagination matters because the dashboard timeline used to silently stop at one
window; the SSE stream matters because runs also happen in other processes
(systemd timers, CLI), so the database fingerprint — not in-process
notification — is the signal the dashboard watches.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.storage.database import Database


def _event(event_id: str, importance: float, last_seen: str) -> dict:
    return {
        "id": event_id,
        "title": f"story {event_id}",
        "summary": "x",
        "category": "research",
        "article_ids": [],
        "source_count": 1,
        "source_domains": [],
        "importance_score": importance,
        "first_seen": last_seen,
        "last_seen": last_seen,
        "reasons": [],
    }


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("API_TOKEN", "")  # empty env beats .env; delenv would fall through to it
    monkeypatch.setenv("USERS_CONFIG", str(tmp_path / "no-users.yaml"))
    monkeypatch.setenv("STREAM_POLL_SECONDS", "0.1")  # the route clamps to 0.5s: snappier tests
    get_settings.cache_clear()
    database = Database(get_settings().database_url)
    database.initialize()
    with TestClient(app) as test_client:
        test_client.radar = database  # type: ignore[attr-defined]
        yield test_client


# ---------------------------------------------------------------- pagination --


def test_events_pages_without_gaps_or_overlap(client):
    # Ten events, deliberately tied on both sort keys: without a total order the
    # windows would shuffle and rows would vanish or repeat between pages.
    events = [_event(f"ev-{i:02d}", 0.5, "2026-11-09T00:00:00+00:00") for i in range(10)]
    client.radar.save_results([], events, "paged", "2026-11-09T00:00:00+00:00", {}, [])

    seen: list[str] = []
    for offset in (0, 3, 6, 9):
        page = client.get(f"/api/v1/events?limit=3&offset={offset}&sort=recent").json()
        assert page["total"] == 10
        assert page["offset"] == offset
        seen.extend(item["id"] for item in page["items"])
    assert sorted(seen) == sorted(f"ev-{i:02d}" for i in range(10))
    assert len(set(seen)) == len(seen)

    tail = client.get("/api/v1/events?limit=5&offset=9").json()
    assert [item["id"] for item in tail["items"]] == ["ev-09"]


def test_articles_pages_and_report_total(client):
    articles = [
        {
            "id": f"art-{i}",
            "url": f"https://a.example.com/{i}",
            "source_id": "feed-a",
            "published_at": "2026-11-09T00:00:00+00:00",
            "relevance_score": 0.5,
            "importance_score": 0.5,
            "title": f"story {i}",
        }
        for i in range(4)
    ]
    client.radar.save_results(articles, [], "paged", "2026-11-09T00:00:00+00:00", {}, [])

    page1 = client.get("/api/v1/articles?limit=2&offset=0").json()
    page2 = client.get("/api/v1/articles?limit=2&offset=2").json()
    assert page1["total"] == 4 and page2["total"] == 4
    ids = [item["id"] for item in page1["items"]] + [item["id"] for item in page2["items"]]
    assert sorted(ids) == sorted(f"art-{i}" for i in range(4))


# ------------------------------------------------------------------ sse ------


def _iter_frames(response):
    """Yield each SSE frame's lines (blank lines separate frames)."""
    frame: list[str] = []
    for line in response.iter_lines():
        if line == "":
            if frame:
                yield frame
                frame = []
        else:
            frame.append(line)


def _frame_payload(frame: list[str]) -> dict:
    data = next(line for line in frame if line.startswith("data:"))
    return json.loads(data[len("data:"):].strip())


def test_stream_sends_baseline_update_then_waits(client):
    with client.stream("GET", "/api/v1/stream") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = _iter_frames(response)

        first = next(frames)
        assert "event: update" in first
        baseline = _frame_payload(first)
        assert baseline["events"] == 0 and baseline["runs"] == 0

        client.radar.save_results(
            [], [_event("ev-1", 0.5, "2026-11-09T00:00:00+00:00")], "sse", "2026-11-09T00:00:00+00:00", {}, []
        )

        for frame in frames:
            if "event: update" in frame:
                payload = _frame_payload(frame)
                assert payload["events"] == 1 and payload["runs"] == 1
                assert payload != baseline
                break
        else:  # pragma: no cover - the stream ended before the change arrived
            pytest.fail("stream closed before the change was pushed")


def test_stream_endpoint_requires_a_token_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("API_TOKEN", "sse-guard-token")
    monkeypatch.setenv("USERS_CONFIG", str(tmp_path / "no-users.yaml"))
    get_settings.cache_clear()
    with TestClient(app) as guarded:
        assert guarded.get("/api/v1/stream").status_code == 401
        with guarded.stream("GET", "/api/v1/stream", headers={"authorization": "Bearer sse-guard-token"}) as ok:
            assert ok.status_code == 200


def test_fingerprint_moves_with_every_visible_change(client):
    before = client.radar.change_fingerprint()
    client.radar.save_results(
        [
            {
                "id": "art-1",
                "url": "https://a.example.com/1",
                "source_id": "feed-a",
                "published_at": "2026-11-09T00:00:00+00:00",
                "relevance_score": 0.5,
                "importance_score": 0.5,
                "title": "story",
            }
        ],
        [_event("ev-1", 0.5, "2026-11-09T00:00:00+00:00")],
        "run-1",
        "2026-11-09T00:00:00+00:00",
        {},
        [],
    )
    after_run = client.radar.change_fingerprint()
    assert after_run != before
    assert after_run["events"] == 1 and after_run["articles"] == 1 and after_run["runs"] == 1

    client.radar.save_brief("2026-11-09", "2026-11-09T01:00:00+00:00", 24, 1, "# 日报", "{}")
    after_brief = client.radar.change_fingerprint()
    assert after_brief["briefs"] == 1 and after_brief != after_run

    # A stable database yields a stable fingerprint: polls between changes are free of reloads.
    assert client.radar.change_fingerprint() == after_brief
