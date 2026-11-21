"""Dashboard serving and the endpoints it depends on.

The deployment promise is offline-first: the page must come from this repo, not a
CDN, so one test asserts there are no external asset references at all, and the
brief renderer is executed for real when node is available.
"""

import json
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import DASHBOARD_DIR, app
from app.storage.database import Database

NODE = shutil.which("node")


def _db(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    return database


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()

    articles = [
        {
            "id": f"art-{i}",
            "url": f"https://a.example.com/{i}",
            "source_id": "feed-a",
            "published_at": f"2026-11-0{i}T00:00:00+00:00",
            "relevance_score": 0.5,
            "importance_score": 0.5,
            "title": f"story {i}",
            "event_id": "ev-old" if i == 1 else "ev-new",
        }
        for i in (1, 2)
    ]
    events = [
        {
            "id": "ev-old",
            "title": "older but more important",
            "summary": "重要度更高",
            "category": "research",
            "article_ids": ["art-1"],
            "source_count": 1,
            "source_domains": ["a.example.com"],
            "importance_score": 0.9,
            "first_seen": "2026-11-01T00:00:00+00:00",
            "last_seen": "2026-11-01T00:00:00+00:00",
            "reasons": [],
        },
        {
            "id": "ev-new",
            "title": "newest story",
            "summary": "最近出现",
            "category": "product_update",
            "article_ids": ["art-2"],
            "source_count": 2,
            "source_domains": ["a.example.com", "b.example.net"],
            "importance_score": 0.3,
            "first_seen": "2026-11-09T00:00:00+00:00",
            "last_seen": "2026-11-09T00:00:00+00:00",
            "reasons": [],
        },
    ]
    db = _db(tmp_path)
    db.save_results(articles, events, "run-dash", "2026-11-09T00:00:00+00:00", {"events": 2}, [])
    db.save_brief(
        "2026-11-09",
        "2026-11-09T01:00:00+00:00",
        24,
        2,
        "# AI 情报日报 · 2026-11-09\n\n## 趋势综述\n\n- 事件 [链接](https://a.example.com/1) 与 **加粗**\n",
        json.dumps({"events": 2}, ensure_ascii=False),
    )
    yield db


# --- the static dashboard -----------------------------------------------------


def test_dashboard_is_served_from_this_repo():
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert "AI 情报雷达" in page.text

        for asset, needle in (
            ("/styles.css", "--bg"),
            ("/app.js", "createApp"),
            ("/markdown.js", "renderBriefHtml"),
            ("/vendor/vue.global.prod.js", "vue v3"),
            ("/vendor/LICENSE-vue.txt", "MIT License"),
        ):
            response = client.get(asset)
            assert response.status_code == 200, asset
            assert needle in response.text, asset


def test_no_external_asset_references():
    """Offline-first: the page must not reach out to a CDN or webfont."""
    offenders = []
    # A reader choosing to follow a news source link does not load a page asset.
    assets = r"(?:src|srcset)\s*=\s*[\"']https?://|<(?:link|base|image|use)\b[^>]*\bhref\s*=\s*[\"']https?://|@import|//cdn\."
    for name in ("index.html", "app.js", "markdown.js", "styles.css"):
        text = (DASHBOARD_DIR / name).read_text(encoding="utf-8")
        for match in re.finditer(assets, text, re.IGNORECASE):
            offenders.append(f"{name}: {match.group(0)}")
    assert offenders == []
    license_text = (DASHBOARD_DIR / "vendor" / "LICENSE-vue.txt").read_text(encoding="utf-8")
    assert license_text.startswith("The MIT License")


def test_dashboard_assets_always_revalidate():
    """No heuristic caching: when a page and a script from different deploys mix
    in the browser, the new template calls helpers an old app.js lacks and the
    panel blanks. Every asset must carry an explicit revalidation header."""
    with TestClient(app) as client:
        for path in ("/", "/app.js", "/styles.css", "/markdown.js", "/vendor/vue.global.prod.js"):
            response = client.get(path)
            assert response.status_code == 200, path
            assert response.headers.get("cache-control") == "no-cache", path


def test_build_stamp_keeps_page_and_script_in_sync():
    """The stale-cache tripwire compares index.html's data-build with app.js's
    BUILD constant; the check is worthless if the two files drift apart."""
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    script = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    stamps = re.findall(r'data-build="([^"]+)"', html)
    builds = re.findall(r'const BUILD = "([^"]+)"', script)
    assert len(builds) == 1 and stamps == builds, (stamps, builds)


def test_api_wins_over_the_root_mount():
    """The dashboard is mounted at '/', but /api/v1/* and /docs must stay the API."""
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["database"] == "ok"
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_dashboard_directory_resolution(tmp_path, monkeypatch):
    """Relative DASHBOARD_DIR prefers the working directory (containers), then the project root."""
    repo_web = Path(__file__).resolve().parents[1] / "web"

    monkeypatch.setenv("DASHBOARD_DIR", "web")
    get_settings.cache_clear()
    assert get_settings().dashboard_path == repo_web

    monkeypatch.chdir(tmp_path)  # cwd has no web/ here, so the project root is used
    get_settings.cache_clear()
    assert get_settings().dashboard_path == repo_web

    monkeypatch.setenv("DASHBOARD_DIR", str(tmp_path / "elsewhere"))
    get_settings.cache_clear()
    assert get_settings().dashboard_path == tmp_path / "elsewhere"


def test_serve_defaults_to_loopback_and_units_do_not_expose_it():
    """Native deployment is the only path, so the safe bind must be the default."""
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.api_host in {"127.0.0.1", "localhost", "::1"}
    assert settings.api_port == 8000

    units = sorted((Path(__file__).resolve().parents[1] / "deploy" / "systemd").glob("*.service"))
    assert [unit.name for unit in units] == ["airadar-run.service", "airadar.service"]
    for unit in units:
        text = unit.read_text(encoding="utf-8")
        assert "0.0.0.0" not in unit.name + text
        assert "ProtectSystem=strict" in text and "ReadWritePaths=" in text


# --- endpoints the dashboard uses --------------------------------------------


def test_trusted_recency_controls_window_and_detail_loads_historical_members(seeded):
    now = datetime.now(UTC)
    old = seeded.get_event_payload("ev-old")
    old.update(evidence_tier="primary", last_seen=now.isoformat(), last_trusted_at=(now - timedelta(days=3)).isoformat())
    new = seeded.get_event_payload("ev-new")
    new.update(evidence_tier="primary", last_trusted_at=now.isoformat())
    seeded.update_event_payloads([old, new])
    with TestClient(app) as client:
        page = client.get("/api/v1/events?hours=24&sort=recent&tier=trusted").json()
        assert [event["id"] for event in page["items"]] == ["ev-new"]
        assert page["total"] == 1
        assert page["tiers"] == [{"name": "primary", "count": 1}]
        detail = client.get("/api/v1/events/ev-old").json()
        assert detail["event"]["id"] == "ev-old"
        assert [article["id"] for article in detail["articles"]] == ["art-1"]
        assert client.get("/api/v1/events/missing").status_code == 404


def test_events_can_be_sorted_by_recency(seeded):
    with TestClient(app) as client:
        by_importance = client.get("/api/v1/events?limit=10").json()["items"]
        by_recency = client.get("/api/v1/events?limit=10&sort=recent").json()["items"]
        assert [event["id"] for event in by_importance] == ["ev-old", "ev-new"]
        assert [event["id"] for event in by_recency] == ["ev-new", "ev-old"]
        assert client.get("/api/v1/events?sort=nonsense").status_code == 422

    with pytest.raises(ValueError, match="unknown event sort"):
        seeded.list_events(sort="nonsense")


def test_brief_history_is_readable_by_date(seeded):
    with TestClient(app) as client:
        brief = client.get("/api/v1/briefs/2026-11-09")
        assert brief.status_code == 200
        body = brief.json()
        assert body["event_count"] == 2
        assert "趋势综述" in body["markdown"]
        assert client.get("/api/v1/briefs/1999-01-01").status_code == 404
        # the literal route must not be swallowed by the {brief_date} route
        assert client.get("/api/v1/briefs/latest").json()["brief_date"] == "2026-11-09"


def test_dashboard_endpoints_stay_in_openapi(seeded):
    with TestClient(app) as client:
        paths = client.get("/openapi.json").json()["paths"]
    for path in ("/api/v1/events", "/api/v1/briefs/{brief_date}", "/api/v1/sources/health", "/api/v1/runs/unfinished"):
        assert path in paths


# --- the brief renderer, executed for real when node is present --------------


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_brief_markdown_renderer_escapes_hostile_input(tmp_path):
    source = r"""
import * as md from "__URI__";
const html = md.renderBriefHtml(`# 标题
- <img src=x onerror=alert(1)> 恶意
- [点我](javascript:alert(1))
- [正常](https://a.example.com/1)
- **粗** 与 \`code\`
`);
console.log(JSON.stringify(html));
"""
    script = tmp_path / "check.mjs"
    script.write_text(source.replace("__URI__", (DASHBOARD_DIR / "markdown.js").as_uri()), encoding="utf-8")
    result = subprocess.run([NODE, str(script)], check=False, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    html = json.loads(result.stdout)

    assert "<img" not in html and "&lt;img" in html  # stays literal text, never markup
    assert "javascript:" in html and '<a href="javascript:' not in html  # not turned into a link
    assert '<a href="https://a.example.com/1"' in html
    assert "<h2>标题</h2>" in html
    assert "<strong>粗</strong>" in html and "<code>code</code>" in html
    assert html.count("<ul>") == 1 and html.count("<li>") == 4
