"""Whole-library event search for the dashboard.

Client-side filtering can only see the loaded page; once the library outgrows
one page, search silently returns partial answers. These tests pin the
server-side q/category contract on GET /api/v1/events, including that typed
LIKE wildcards stay literal.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.config import get_settings
from app.storage.database import Database


def _seed(tmp_path) -> Database:
    database = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    database.initialize()
    events = [
        {
            "id": "e-vllm",
            "title": "vLLM v0.33.0",
            "summary": "vLLM 发布说明，含推测解码增强。",
            "category": "product_update",
            "importance_score": 0.77,
            "last_seen": "2026-11-02T10:00:00+00:00",
            "source_count": 1,
            "evidence_tier": "primary",
            "verified_source_count": 1,
            "verified_source_owners": ["GitHub"],
            "corroborated": False,
        },
        {
            "id": "e-paper",
            "title": "Agentic-OPD paper",
            "summary": "通过在线蒸馏恢复智能体能力。",
            "category": "research",
            "importance_score": 0.73,
            "last_seen": "2026-11-09T18:00:00+00:00",
            "source_count": 1,
            "evidence_tier": "authoritative",
            "verified_source_count": 2,
            "verified_source_owners": ["arXiv", "Example News"],
            "corroborated": True,
        },
        {
            "id": "e-100pct",
            "title": "100% 的压缩率",
            "summary": "压缩率 100% 的营销帖。",
            "category": "product_update",
            "importance_score": 0.2,
            "last_seen": "2026-11-01T08:00:00+00:00",
            "source_count": 1,
            "evidence_tier": "aggregator",
            "verified_source_count": 0,
            "verified_source_owners": [],
            "corroborated": False,
        },
    ]
    database.save_results([], events, "seed-run", "2026-11-12T00:00:00+00:00", {}, [])
    return database


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    return TestClient(app)


def test_events_filter_by_query_and_category(tmp_path, monkeypatch):
    _seed(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    hit = client.get("/api/v1/events", params={"q": "蒸馏"}).json()
    assert [item["id"] for item in hit["items"]] == ["e-paper"]
    assert hit["total"] == 1 and hit["library_total"] == 3

    cat = client.get("/api/v1/events", params={"category": "product_update"}).json()
    assert {item["id"] for item in cat["items"]} == {"e-vllm", "e-100pct"}
    assert cat["total"] == 2 and cat["library_total"] == 3

    both = client.get("/api/v1/events", params={"category": "product_update", "q": "vllm"}).json()
    assert [item["id"] for item in both["items"]] == ["e-vllm"]
    assert both["total"] == 1


def test_category_facet_keeps_all_chips_visible(tmp_path, monkeypatch):
    """The chip row must survive filtering: counts follow the search but ignore
    the selected category, and they cover the whole library, not one page."""
    _seed(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    plain = client.get("/api/v1/events").json()
    facets = {row["name"]: row["count"] for row in plain["categories"]}
    assert facets == {"product_update": 2, "research": 1}  # sorted by count desc

    # With a category selected, the other categories keep their chips (the old
    # client-side recount collapsed the row to the active category only).
    filtered = client.get("/api/v1/events", params={"category": "research"}).json()
    assert {row["name"] for row in filtered["categories"]} == {"product_update", "research"}

    # With a search active, counts reflect the search (facet stays honest).
    searched = client.get("/api/v1/events", params={"q": "vllm"}).json()
    facets = {row["name"]: row["count"] for row in searched["categories"]}
    assert facets == {"product_update": 1}


def test_query_matches_summary_case_insensitively_and_pagination_counts_filtered(tmp_path, monkeypatch):
    _seed(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    # Uppercase needle still finds the lowercase title text, and paging windows
    # run over the filtered set (total is the filtered count, not the library).
    page = client.get("/api/v1/events", params={"q": "VLLM", "limit": 1, "offset": 0}).json()
    assert len(page["items"]) == 1
    assert page["total"] == 1 and page["library_total"] == 3


def test_like_wildcards_in_queries_are_literal(tmp_path, monkeypatch):
    _seed(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    percent = client.get("/api/v1/events", params={"q": "100%"}).json()
    assert [item["id"] for item in percent["items"]] == ["e-100pct"]
    wildcard = client.get("/api/v1/events", params={"q": "%"}).json()
    assert wildcard["total"] == 1  # only the 100% item contains a literal percent


def _seed_legacy(database: Database) -> None:
    """An event stored before tiering existed: no field at all."""
    database.save_results(
        [],
        [
            {
                "id": "e-legacy",
                "title": "分级上线前的存量事件",
                "summary": "没有 evidence_tier 字段。",
                "category": "general",
                "importance_score": 0.5,
                "last_seen": "2026-11-03T12:00:00+00:00",
                "source_count": 1,
            }
        ],
        "legacy-run",
        "2026-11-03T00:00:00+00:00",
        {},
        [],
    )


def test_events_filter_by_evidence_tier(tmp_path, monkeypatch):
    """The dashboard's trusted/unverified split, server-side like every other filter."""
    database = _seed(tmp_path)
    _seed_legacy(database)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    trusted = client.get("/api/v1/events", params={"tier": "trusted"}).json()
    assert [item["id"] for item in trusted["items"]] == ["e-vllm", "e-paper"]
    assert trusted["total"] == 2 and trusted["library_total"] == 4

    unverified = client.get("/api/v1/events", params={"tier": "unverified"}).json()
    assert {item["id"] for item in unverified["items"]} == {"e-100pct", "e-legacy"}

    exact = client.get("/api/v1/events", params={"tier": "aggregator"}).json()
    assert [item["id"] for item in exact["items"]] == ["e-100pct"]

    # A payload with no tier field is unknown, not invisible: the chip row has to
    # keep accounting for the whole library.
    unknown = client.get("/api/v1/events", params={"tier": "unknown"}).json()
    assert [item["id"] for item in unknown["items"]] == ["e-legacy"]

    combined = client.get("/api/v1/events", params={"tier": "trusted", "category": "research"}).json()
    assert [item["id"] for item in combined["items"]] == ["e-paper"]
    assert combined["total"] == 1


def test_tier_facet_counts_ignore_the_tier_filter(tmp_path, monkeypatch):
    """Tier chips must stay visible with honest counts, like the category chips."""
    database = _seed(tmp_path)
    _seed_legacy(database)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    plain = client.get("/api/v1/events").json()
    facets = {row["name"]: row["count"] for row in plain["tiers"]}
    assert facets == {"primary": 1, "authoritative": 1, "aggregator": 1, "unknown": 1}
    assert sum(facets.values()) == plain["library_total"]

    # Selecting a tier does not collapse the row; the counts follow the other filters.
    filtered = client.get("/api/v1/events", params={"tier": "trusted"}).json()
    assert {row["name"]: row["count"] for row in filtered["tiers"]} == facets

    searched = client.get("/api/v1/events", params={"q": "vllm"}).json()
    assert {row["name"]: row["count"] for row in searched["tiers"]} == {"primary": 1}


def test_unknown_tier_query_param_is_rejected(tmp_path, monkeypatch):
    """A typo must be a 422, not a silently empty library."""
    _seed(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    get_settings.cache_clear()
    client = _client()

    assert client.get("/api/v1/events", params={"tier": "truted"}).status_code == 422
