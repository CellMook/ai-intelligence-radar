"""Human approval gate: a run stops before the model calls and waits for a decision.

The gate is the difference between "the timer spends local inference every six hours"
and "a person decides". These tests pin both directions (approve continues, reject ends
without persisting), the refusal to resume a paused run implicitly, and the API/CLI
surfaces that carry the decision.
"""

import pytest
import yaml
from fastapi.testclient import TestClient

from app.cli import resume_once
from app.config import get_settings
from app.graph.runner import ApprovalRequired, continue_run, inspect_run, start_run
from app.graph.workflow import get_graph, run_config
from app.models import Article
from app.sources.rss import RSSSource
from app.storage.database import Database

TITLE = "Open source agent framework reaches stable release"


def _article(article_id: str, title: str, url: str, domain: str) -> Article:
    return Article(
        id=article_id,
        title=title,
        url=url,
        source_id="feed-a",
        source_name="Feed A",
        publisher_domain=domain,
        content="Details about the AI agent framework release.",
        category="research",
    )


@pytest.fixture()
def approval_env(tmp_path, monkeypatch):
    """Require approval, and point the collector at a fake feed."""
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [{"id": "feed-a", "name": "Feed A", "url": "https://feeds.example.com/a.xml"}],
                "filters": {"include_keywords": ["ai", "agent", "framework"], "exclude_keywords": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("SSRF_GUARD", "false")
    monkeypatch.setenv("REQUIRE_APPROVAL", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _counting_rss(monkeypatch, articles: list[Article]) -> dict:
    counter = {"calls": 0}

    async def fake_rss(self):
        counter["calls"] += 1
        return articles

    monkeypatch.setattr(RSSSource, "fetch", fake_rss)
    return counter


def _db() -> Database:
    database = Database(get_settings().database_url)
    database.initialize()
    return database


# ------------------------------------------------------------ graph lifecycle ---


async def test_run_stops_before_analysis_and_records_the_preview(approval_env, monkeypatch):
    counter = _counting_rss(
        monkeypatch,
        [
            _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
            _article("a2", TITLE, "https://b.example.com/2", "b.example.com"),
        ],
    )
    result = await start_run()

    assert result["status"] == "awaiting_approval"
    approval = result["approval"]
    assert approval["articles"] == 2
    assert approval["source_count"] == 1
    assert len(approval["top_titles"]) == 2
    assert counter["calls"] == 1

    # The checkpoint names the gate as the next step, and the expensive stats do not exist.
    state = await get_graph().aget_state(run_config(result["run_id"]))
    assert state.next == ("approve",)
    assert "articles_analyzed_now" not in state.values["stats"]

    row = _db().list_unfinished_runs()[0]
    assert row["status"] == "awaiting_approval"
    assert row["stats"]["approval"]["status"] == "pending"
    assert row["stats"]["approval"]["articles"] == 2
    assert _db().health()["events"] == 0  # nothing was clustered or persisted


async def test_approval_continues_without_collecting_again(approval_env, monkeypatch):
    counter = _counting_rss(
        monkeypatch,
        [
            _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
            _article("a2", TITLE, "https://b.example.com/2", "b.example.com"),
        ],
    )
    started = await start_run()
    result = await continue_run(started["run_id"], decision={"approved": True, "note": "looks fine"})

    assert result["status"] == "completed"
    assert counter["calls"] == 1, "collect must not run again after approval"
    assert result["stats"]["approval"]["approved"] is True
    assert result["stats"]["approval"]["note"] == "looks fine"
    assert result["stats"]["events"] == 1
    assert _db().list_unfinished_runs() == []
    assert _db().health()["events"] == 1


async def test_rejection_ends_before_analysis_and_persists_nothing(approval_env, monkeypatch):
    counter = _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    started = await start_run()
    result = await continue_run(started["run_id"], decision={"approved": False, "note": "not today"})

    assert result["status"] == "rejected"
    assert result["approval"]["approved"] is False
    assert result["approval"]["note"] == "not today"
    db = _db()
    assert db.health() == {"database": "ok", "articles": 0, "events": 0, "runs": 1, "briefs": 0}
    assert db.list_unfinished_runs() == []
    row = db.list_runs(1)[0]
    assert row["status"] == "rejected"
    assert row["finished_at"]
    assert counter["calls"] == 1

    # A rejected run has nothing left to execute, and a decision for it is a client error.
    again = await continue_run(started["run_id"])
    assert again["status"] == "finished"
    with pytest.raises(ValueError, match="not waiting for approval"):
        await continue_run(started["run_id"], decision={"approved": True})


async def test_paused_run_is_not_resumed_implicitly(approval_env, monkeypatch):
    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    started = await start_run()

    with pytest.raises(ApprovalRequired) as excinfo:
        await continue_run(started["run_id"])
    assert excinfo.value.approval["articles"] == 1

    snapshot = await inspect_run(started["run_id"])
    assert snapshot.approval is not None
    assert snapshot.next == ("approve",)
    assert _db().health()["events"] == 0


# --------------------------------------------------------------------- HTTP API ---


@pytest.fixture()
def client(approval_env):
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_api_run_pauses_and_refuses_an_implicit_resume(client, monkeypatch):
    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])

    run = client.post("/api/v1/runs")
    assert run.status_code == 200
    body = run.json()
    assert body["status"] == "awaiting_approval"
    run_id = body["run_id"]

    unfinished = client.get("/api/v1/runs/unfinished").json()
    assert unfinished[0]["status"] == "awaiting_approval"
    assert unfinished[0]["stats"]["approval"]["articles"] == 1

    refused = client.post(f"/api/v1/runs/{run_id}/resume")
    assert refused.status_code == 409
    assert refused.json()["detail"]["approval"]["articles"] == 1

    approved = client.post(f"/api/v1/runs/{run_id}/approval", json={"approved": True})
    assert approved.status_code == 200
    assert approved.json()["status"] == "completed"
    assert client.get("/api/v1/runs/unfinished").json() == []

    again = client.post(f"/api/v1/runs/{run_id}/approval", json={"approved": True})
    assert again.status_code == 409


def test_api_approval_body_is_optional_and_can_reject(client, monkeypatch):
    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])

    run_id = client.post("/api/v1/runs").json()["run_id"]
    # No body: approving is the endpoint's default action.
    approved = client.post(f"/api/v1/runs/{run_id}/approval")
    assert approved.status_code == 200
    assert approved.json()["status"] == "completed"

    second_id = client.post("/api/v1/runs").json()["run_id"]
    rejected = client.post(f"/api/v1/runs/{second_id}/approval", json={"approved": False})
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert client.get("/api/v1/runs/unfinished").json() == []


# -------------------------------------------------------------------------- CLI ---


async def test_cli_resume_explains_the_pending_gate(approval_env, monkeypatch, capsys):
    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    started = await start_run()

    await resume_once(started["run_id"])
    output = capsys.readouterr().out
    assert "待审批：1 篇候选" in output
    assert "等待审批" in output
    assert "--approve" in output
    assert (await inspect_run(started["run_id"])).approval is not None

    await resume_once(started["run_id"], approve=False, note="manual reject")
    output = capsys.readouterr().out
    assert "提交审批（拒绝）" in output
    assert "运行已被拒绝" in output
    assert _db().list_unfinished_runs() == []


async def test_cli_resume_approve_completes_the_run(approval_env, monkeypatch, capsys):
    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    started = await start_run()

    await resume_once(started["run_id"], approve=True, note="looks good")
    output = capsys.readouterr().out
    assert "提交审批（批准）" in output
    assert "→ completed" in output
    assert _db().list_unfinished_runs() == []
    assert _db().health()["events"] == 1
