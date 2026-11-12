"""Checkpoint and resume behaviour of the compiled graph (LangGraph SqliteSaver).

The crash is simulated by making one node explode once, then repairing it — the
assertion that matters is that the completed nodes are not re-executed after the
resume, which is what keeps a half-finished run from re-collecting and
re-analysing everything.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
import yaml

import app.graph.workflow as workflow_module
from app.cli import resume_once
from app.config import get_settings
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
def crash_env(tmp_path, monkeypatch):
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
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _flaky_normalize(monkeypatch) -> dict:
    """Make the normalize node raise exactly once, so the run dies mid-graph."""
    real = workflow_module.normalize_articles
    state = {"calls": 0}

    def flaky(articles):
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("simulated crash inside the normalize node")
        return real(articles)

    monkeypatch.setattr(workflow_module, "normalize_articles", flaky)
    return state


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


async def test_interrupted_run_resumes_without_re_running_completed_nodes(crash_env, monkeypatch):
    counter = _counting_rss(monkeypatch, [
        _article("a1", TITLE, "https://a.example.com/1", "a.example.com"),
        _article("a2", TITLE, "https://b.example.net/2", "b.example.net"),
    ])
    _flaky_normalize(monkeypatch)

    run_id = uuid4().hex[:16]
    config = run_config(run_id)
    graph = get_graph()
    with pytest.raises(RuntimeError, match="simulated crash"):
        await graph.ainvoke(
            {"run_id": run_id, "started_at": "2026-11-10T00:00:00+00:00", "articles": [], "events": [], "errors": [], "stats": {}},
            config,
        )

    # The checkpoint kept collect's output and knows normalize is the next step.
    crashed = await graph.aget_state(config)
    assert crashed.next == ("normalize",)
    assert crashed.values["stats"]["raw_articles"] == 2
    assert len(crashed.values["articles"]) == 2
    assert _db().health()["runs"] == 0  # nothing was persisted by the crashed attempt

    resumed = await graph.ainvoke(None, config)
    assert counter["calls"] == 1, "collect must not run again after a resume"
    stats = resumed["stats"]
    assert stats["normalized_articles"] == 2
    assert stats["events"] == 1
    assert stats["brief_events"] == 1

    db = _db()
    assert db.health() == {"database": "ok", "articles": 2, "events": 1, "runs": 1, "briefs": 1}
    assert (await graph.aget_state(config)).next == ()


async def test_resuming_a_finished_thread_is_a_no_op(crash_env, monkeypatch):
    counter = _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    run_id = uuid4().hex[:16]
    config = run_config(run_id)
    graph = get_graph()
    first = await graph.ainvoke(
        {"run_id": run_id, "started_at": "2026-11-10T00:00:00+00:00", "articles": [], "events": [], "errors": [], "stats": {}},
        config,
    )
    again = await graph.ainvoke(None, config)
    assert counter["calls"] == 1
    assert again["stats"]["events"] == first["stats"]["events"]
    assert _db().health()["runs"] == 1  # no duplicate run record


async def test_checkpoints_are_isolated_per_run_thread(crash_env, monkeypatch):
    first_run = uuid4().hex[:16]
    second_run = uuid4().hex[:16]
    graph = get_graph()

    _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    await graph.ainvoke(
        {"run_id": first_run, "started_at": "2026-11-10T00:00:00+00:00", "articles": [], "events": [], "errors": [], "stats": {}},
        run_config(first_run),
    )
    _counting_rss(monkeypatch, [
        _article("b1", "Vector store integration for agent memory", "https://c.example.net/1", "c.example.net"),
        _article("b2", "Vector store integration for agent memory", "https://d.example.org/2", "d.example.org"),
    ])
    second = await graph.ainvoke(
        {"run_id": second_run, "started_at": "2026-11-10T01:00:00+00:00", "articles": [], "events": [], "errors": [], "stats": {}},
        run_config(second_run),
    )

    assert second["stats"]["raw_articles"] == 2  # not polluted by the first thread
    first_state = await graph.aget_state(run_config(first_run))
    assert first_state.values["stats"]["events"] == 1
    assert first_state.values["run_id"] == first_run

    # Threads stay separate, while the shared database keeps accumulating: the second
    # run reports only its own event, and both events are stored.
    assert second["stats"]["events"] == 1
    assert second["stats"]["events_linked_to_history"] == 0
    assert len(_db().list_events(10)) == 2


def test_unfinished_runs_are_discoverable_for_resume(crash_env):
    db = _db()
    started = datetime.now(UTC).isoformat()
    db.begin_run("crashed0001", started)
    db.begin_run("crashed0002", started)
    assert {row["run_id"] for row in db.list_unfinished_runs()} == {"crashed0001", "crashed0002"}
    assert all(row["status"] == "running" for row in db.list_unfinished_runs())

    db.save_results([], [], "crashed0002", started, {"events": 0}, [])
    assert [row["run_id"] for row in db.list_unfinished_runs()] == ["crashed0001"]


async def test_cli_resume_finds_and_finishes_the_crashed_run(crash_env, monkeypatch, capsys):
    counter = _counting_rss(monkeypatch, [_article("a1", TITLE, "https://a.example.com/1", "a.example.com")])
    _flaky_normalize(monkeypatch)

    settings = get_settings()
    db = Database(settings.database_url)
    db.initialize()
    run_id = uuid4().hex[:16]
    started_at = datetime.now(UTC).isoformat()
    db.begin_run(run_id, started_at)

    graph = get_graph()
    with pytest.raises(RuntimeError):
        await graph.ainvoke(
            {"run_id": run_id, "started_at": started_at, "articles": [], "events": [], "errors": [], "stats": {}},
            run_config(run_id),
        )

    await resume_once(None)  # picks the newest unfinished run
    output = capsys.readouterr().out
    assert f"恢复最近的未完成运行 {run_id}" in output
    assert "待执行 normalize" in output
    assert "collect" not in output.split("待执行")[1].split("\n")[0]
    assert counter["calls"] == 1
    db = Database(settings.database_url)
    assert db.health()["events"] == 1
    assert db.list_unfinished_runs() == []
