"""API authentication (shared bearer token) and the cross-site write guard.

Two independent guarantees are tested: the token gates data endpoints when configured,
and a browser write from another origin is refused **even with no token**, because a page
on the same LAN could otherwise trigger a run (the browser hides the response, not the request).
"""

import pytest
from fastapi.testclient import TestClient

from app.api.security import check_request, extract_token, is_same_site, token_matches
from app.config import get_settings
from app.main import app, apply_bearer_scheme

TOKEN = "s3cret-Radar-Token"


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.delenv("API_TOKEN", raising=False)
    get_settings.cache_clear()
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def guarded(tmp_path, monkeypatch):
    """Same client, but the server requires a token."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("API_TOKEN", TOKEN)
    get_settings.cache_clear()
    with TestClient(app) as client:
        yield client


# --------------------------------------------------------------- token gate ---


def test_data_endpoints_require_the_token_when_configured(guarded):
    assert guarded.get("/api/v1/events").status_code == 401
    assert guarded.get("/api/v1/articles").status_code == 401
    assert guarded.get("/api/v1/runs").status_code == 401
    assert guarded.get("/api/v1/briefs").status_code == 401
    assert guarded.get("/api/v1/sources/health").status_code == 401
    assert guarded.get("/api/v1/evaluation").status_code == 401
    unauthorized = guarded.get("/api/v1/events")
    assert unauthorized.headers["www-authenticate"] == "Bearer"
    assert "API_TOKEN" in unauthorized.json()["detail"]


def test_both_header_forms_are_accepted(guarded):
    bearer = guarded.get("/api/v1/events", headers={"authorization": f"Bearer {TOKEN}"})
    assert bearer.status_code == 200 and "items" in bearer.json()
    named = guarded.get("/api/v1/events", headers={"x-api-token": TOKEN})
    assert named.status_code == 200
    assert guarded.get("/api/v1/events", headers={"authorization": "Bearer wrong"}).status_code == 401
    assert guarded.get("/api/v1/events", headers={"x-api-token": ""}).status_code == 401


def test_writes_need_the_token_too(guarded):
    assert guarded.post("/api/v1/sources/reset").status_code == 401
    accepted = guarded.post("/api/v1/sources/reset", headers={"authorization": f"Bearer {TOKEN}"})
    assert accepted.status_code == 200 and accepted.json() == {"reset_sources": 0}


def test_health_stays_public_and_advertises_whether_a_token_is_needed(guarded, monkeypatch):
    protected = guarded.get("/api/v1/health")
    assert protected.status_code == 200
    assert protected.json()["auth_required"] is True
    monkeypatch.delenv("API_TOKEN")
    get_settings.cache_clear()
    open_health = guarded.get("/api/v1/health")
    assert open_health.status_code == 200 and open_health.json()["auth_required"] is False


def test_static_dashboard_is_served_without_a_token(guarded):
    """The page itself carries no data; it asks for the token in the browser instead."""
    assert guarded.get("/").status_code == 200
    assert guarded.get("/app.js").status_code == 200
    assert guarded.get("/docs").status_code == 200


def test_api_is_open_when_no_token_is_configured(api):
    assert api.get("/api/v1/events").status_code == 200


def test_guard_covers_endpoints_added_later(guarded):
    """The guard is middleware, so a new /api route cannot forget to enforce it."""

    async def probe():
        return {"ok": True}

    # add_api_route appends, and the dashboard mount at "/" matches everything, so the
    # probe goes in front of the existing routes to be reachable at all.
    app.router.routes.insert(0, app.router.route_class("/api/v2/probe", endpoint=probe, methods=["GET"]))
    try:
        assert guarded.get("/api/v2/probe").status_code == 401
        assert guarded.get("/api/v2/probe", headers={"x-api-token": TOKEN}).status_code == 200
    finally:
        app.router.routes.pop(0)  # in place: the router holds this exact list object


# ------------------------------------------------------ cross-site write guard ---


def test_cross_origin_write_is_refused_even_without_a_token(api):
    assert api.post("/api/v1/sources/reset", headers={"origin": "http://evil.example"}).status_code == 403
    assert api.post("/api/v1/sources/reset", headers={"referer": "http://evil.example/page"}).status_code == 403
    assert api.post("/api/v1/sources/reset", headers={"sec-fetch-site": "cross-site"}).status_code == 403


def test_same_origin_and_non_browser_writes_are_allowed(api):
    assert api.post("/api/v1/sources/reset", headers={"origin": "http://testserver"}).status_code == 200
    assert api.post("/api/v1/sources/reset").status_code == 200  # curl: no browser markers


def test_reads_from_another_origin_are_allowed_but_still_need_the_token(guarded):
    """The CSRF rule targets writes only; a scripted cross-origin reader is a token question."""
    assert guarded.get("/api/v1/events", headers={"origin": "http://evil.example"}).status_code == 401
    assert guarded.get("/api/v1/events", headers={"origin": "http://evil.example", "x-api-token": TOKEN}).status_code == 200


# ------------------------------------------------------------------ helpers ---


def test_extract_token_prefers_bearer_then_named_header():
    assert extract_token({"authorization": "Bearer abc"}) == "abc"
    assert extract_token({"authorization": "basic abc"}) is None  # wrong scheme is no token
    assert extract_token({"x-api-token": "abc"}) == "abc"
    assert extract_token({}) is None


def test_token_comparison_is_exact():
    assert token_matches(TOKEN, TOKEN)
    assert not token_matches(f"{TOKEN}x", TOKEN)
    assert not token_matches(TOKEN.lower(), TOKEN)
    assert not token_matches(None, TOKEN)
    assert not token_matches(TOKEN, "")  # no token configured: nothing to compare


def test_same_site_accepts_a_proxied_original_host():
    assert is_same_site({"origin": "https://radar.example.com"}, "http://127.0.0.1:8000/") is False
    headers = {"origin": "https://radar.example.com", "x-forwarded-host": "radar.example.com"}
    assert is_same_site(headers, "http://127.0.0.1:8000/") is True
    assert is_same_site({"sec-fetch-site": "same-origin"}, "http://127.0.0.1:8000/") is True


def test_check_request_lets_non_api_paths_through():
    assert check_request("/", "POST", {}, "http://127.0.0.1:8000/", TOKEN) is None
    assert check_request("/docs", "GET", {}, "http://127.0.0.1:8000/", TOKEN) is None
    assert check_request("/api/v1/health", "GET", {}, "http://127.0.0.1:8000/", TOKEN) is None
    assert check_request("/api/v1/events", "OPTIONS", {}, "http://127.0.0.1:8000/", TOKEN) is None


def test_openapi_declares_the_bearer_scheme():
    schema = apply_bearer_scheme({"paths": {}}, token_required=True)
    assert schema["components"]["securitySchemes"]["bearerAuth"] == {"type": "http", "scheme": "bearer"}
    assert schema["security"] == [{"bearerAuth": []}]
    open_schema = apply_bearer_scheme({"paths": {}}, token_required=False)
    assert "security" not in open_schema
