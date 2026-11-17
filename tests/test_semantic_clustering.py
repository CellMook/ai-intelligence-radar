"""Offline tests for embedding-based semantic event linking and model verification.

Embeddings are faked with fixed topic vectors, so the threshold bands are
exercised exactly as in production: at or above the auto threshold the link is
blind, the band below it is decided by the model, and any model failure must
leave events unlinked. Markers ("alpha"/"beta"/"betab"/"gamma") travel in the
article text, which is what gets embedded.
"""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml

from app.config import get_settings
from app.embeddings import EmbeddingClient, centroid, cosine_similarity, embedding_text
from app.graph.nodes import (
    _greedy_pairs,
    _merge_groups,
    _parse_link_verdicts,
    cluster_node,
)
from app.models import Article
from app.storage.database import Database, _ensure_sqlite_vec

# alpha vs alpha -> 1.000 (auto band)
# beta vs betab -> 0.920 (review band: measured adjacent releases score 0.85-0.95)
# alpha vs gamma -> 0.000 (no candidate)
TOPIC_VECTORS = {
    "alpha": [1.0, 0.0, 0.0],
    "beta": [0.98, 0.2, 0.0],
    "betab": [0.98, -0.2, 0.0],
    "gamma": [0.0, 1.0, 0.0],
}


def _fake_vector(text: str) -> list[float]:
    lowered = text.lower()
    for marker in sorted(TOPIC_VECTORS, key=len, reverse=True):  # longest marker wins ("betab" before "beta")
        if marker in lowered:
            return TOPIC_VECTORS[marker]
    return [0.0, 0.0, 1.0]


@pytest.fixture()
def semantic_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("SOURCES_CONFIG", str(tmp_path / "unused.yaml"))
    monkeypatch.setenv("EMBEDDING_ENABLED", "true")
    monkeypatch.setenv("EMBEDDING_MODEL", "fake-embed")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("SEMANTIC_AUTO_THRESHOLD", "0.98")
    monkeypatch.setenv("SEMANTIC_REVIEW_THRESHOLD", "0.60")
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()

    async def fake_embed_with_usage(self, texts):
        return (
            [_fake_vector(text) for text in texts],
            {"input": 10 * len(texts), "output": 0, "total": 10 * len(texts)},
        )

    monkeypatch.setattr(EmbeddingClient, "embed_with_usage", fake_embed_with_usage)
    yield
    get_settings.cache_clear()


def _payload(article_id: str, title: str, domain: str, marker: str, published_at: str | None = None) -> dict:
    payload = Article(
        id=article_id,
        title=title,
        url=f"https://{domain}/{article_id}",
        source_id=f"src-{domain}",
        source_name=domain,
        publisher_domain=domain,
        content=f"{marker} coverage of vllm",
        summary=f"{marker} coverage of vllm",
        importance_score=0.6,
        relevance_score=0.6,
    ).model_dump(mode="json")
    if published_at:
        payload["published_at"] = published_at
    return payload


def _verdict_model(monkeypatch, verdicts: list[bool]) -> list[str]:
    """Fake chat model answering the batched same-event question; returns the prompts it saw."""
    seen: list[str] = []

    class FakeModel:
        async def ainvoke(self, messages):
            seen.append(messages[-1][1])
            return SimpleNamespace(
                content=json.dumps({"links": verdicts}),
                usage_metadata={"input_tokens": 300, "output_tokens": 20, "total_tokens": 320},
                response_metadata={},
            )

    import app.graph.nodes as nodes_module

    monkeypatch.setattr(nodes_module, "_build_llm", lambda settings: FakeModel())
    return seen


async def _cluster(articles: list[dict]) -> dict:
    return await cluster_node({"articles": articles, "errors": [], "stats": {}})


# ------------------------------------------------------------ helper units ---


def test_cosine_and_centroid_helpers():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 2], [1.0]) == 0.0  # dimension mismatch is never a match
    assert centroid([[1, 2], [3, 4]]) == [2.0, 3.0]
    assert centroid([]) == []


def test_embedding_text_prefers_summary_over_content():
    text = embedding_text("Title here", "Chinese summary", "raw content that should not appear")
    assert text.startswith("Title here")
    assert "Chinese summary" in text
    assert "raw content" not in text


def test_greedy_pairs_keeps_only_best_partner_per_side():
    assert _greedy_pairs([(0, 1, 0.9), (0, 2, 0.7), (1, 2, 0.95)]) == [(1, 2, 0.95)]


def test_greedy_pairs_keeps_both_sides_separate_for_cluster_x_event_pairs():
    """Cluster indices and stored-event indices are different namespaces: with one
    shared taken-set, pairing cluster 16 silently cancels a link to event 16."""
    scores = [(16, 2, 0.96), (14, 16, 0.93)]
    assert _greedy_pairs(scores) == [(16, 2, 0.96)]
    assert _greedy_pairs(scores, distinct_sides=True) == [(16, 2, 0.96), (14, 16, 0.93)]


def test_parse_link_verdicts_is_lenient_but_defaults_to_no_link():
    assert _parse_link_verdicts('{"links": [true, false]}', 2) == [True, False]
    assert _parse_link_verdicts('{"links": ["true", {"same_event": true}]}', 2) == [True, True]
    assert _parse_link_verdicts('{"links": [true]}', 3) == [True, False, False]  # short list pads False
    assert _parse_link_verdicts("not json at all", 2) == [False, False]
    assert _parse_link_verdicts('{"wrong": []}', 2) == [False, False]


def test_merge_groups_is_transitive():
    articles = [
        [Article.model_validate(_payload("a", "T1", "x.com", "alpha"))],
        [Article.model_validate(_payload("b", "T2", "y.com", "beta"))],
        [Article.model_validate(_payload("c", "T3", "z.com", "gamma"))],
    ]
    merged = _merge_groups(articles, [(0, 1), (1, 2)])
    assert len(merged) == 1
    assert [article.id for article in merged[0]] == ["a", "b", "c"]


# ------------------------------------------------------- linking behaviour ---


async def test_same_topic_from_two_domains_links_automatically(semantic_env):
    articles = [
        _payload("a1", "vLLM 发布 0.33 版，推理吞吐翻倍", "github.com", "alpha"),
        _payload("a2", "vLLM ships 0.33 with faster inference", "news.example.org", "alpha"),
    ]
    result = await _cluster(articles)
    info = result["stats"]["semantic"]
    assert info["auto_linked"] == 1
    assert info["reviewed_pairs"] == 0 and info["model_linked"] == 0
    assert len(result["events"]) == 1
    assert result["events"][0]["source_count"] == 2  # cross-domain corroboration
    assert result["stats"]["llm"]["by_purpose"]["embedding"]["calls"] >= 1


async def test_third_copublisher_finishes_joining_on_the_second_round(semantic_env, monkeypatch):
    """Greedy matching gives each cluster one partner per round, so a three-source story
    needs a second round. Eval measurement: 1 of the 12 correct links only appeared that way."""
    articles = [
        _payload("a1", "Alpha model release", "one.example.com", "alpha"),
        _payload("a2", "Alpha model: what changed", "two.example.net", "alpha"),
        _payload("a3", "Team ships the Alpha model", "three.example.org", "alpha"),
    ]
    monkeypatch.setenv("SEMANTIC_LINK_MAX_ROUNDS", "1")
    get_settings.cache_clear()
    one_round = await _cluster(articles)
    assert one_round["stats"]["semantic"]["rounds"] == 1
    assert len(one_round["events"]) == 2  # a3 is left out: its best partner was already taken

    monkeypatch.setenv("SEMANTIC_LINK_MAX_ROUNDS", "2")
    get_settings.cache_clear()
    two_rounds = await _cluster(articles)
    info = two_rounds["stats"]["semantic"]
    assert info["rounds"] == 2 and info["auto_linked"] == 2
    assert len(two_rounds["events"]) == 1
    assert sorted(two_rounds["events"][0]["article_ids"]) == ["a1", "a2", "a3"]
    assert two_rounds["events"][0]["source_count"] == 3


async def test_linking_rounds_stop_when_nothing_more_links(semantic_env):
    """Unrelated topics must not burn every allowed round."""
    articles = [
        _payload("a1", "Alpha model release", "one.example.com", "alpha"),
        _payload("a2", "Gamma benchmark paper", "two.example.net", "gamma"),
    ]
    result = await _cluster(articles)
    info = result["stats"]["semantic"]
    assert info["rounds"] == 1 and info["auto_linked"] == 0 and len(result["events"]) == 2


async def test_review_band_is_decided_by_the_model(semantic_env, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()
    seen = _verdict_model(monkeypatch, [True])
    articles = [
        # Titles are deliberately kept apart by the title pass (score ~0.35) while the
        # embeddings land in the review band, so the model has to decide. (Versioned
        # pairs never reach the model at all: the deterministic veto in _semantic_link
        # refuses conflicting versions outright — see the version tests below.)
        _payload("a1", "vllm inference engine release notes", "github.com", "beta"),
        _payload("a2", "vllm engine updates published", "news.example.org", "betab"),
    ]
    result = await _cluster(articles)
    info = result["stats"]["semantic"]
    assert info["auto_linked"] == 0 and info["reviewed_pairs"] == 1 and info["model_linked"] == 1
    assert len(result["events"]) == 1
    assert "llm_verified_link" in result["events"][0]["reasons"]
    assert result["stats"]["semantic"]["decisions"][0]["same"] is True
    assert "同一项目的不同版本" in seen[0]  # the question states the different-versions rule
    assert "https://github.com/a1" in seen[0]  # links are part of the question, not just domains
    assert result["stats"]["llm"]["by_purpose"]["event_verification"]["calls"] == 1


async def test_model_rejection_keeps_events_separate(semantic_env, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()
    _verdict_model(monkeypatch, [False])
    articles = [
        _payload("a1", "vllm inference engine release notes", "github.com", "beta"),
        _payload("a2", "vllm engine updates published", "news.example.org", "betab"),
    ]
    result = await _cluster(articles)
    assert result["stats"]["semantic"]["model_rejected"] == 1
    assert len(result["events"]) == 2


async def test_verifier_failure_leaves_events_separate(semantic_env, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()

    import app.graph.nodes as nodes_module

    class BrokenModel:
        async def ainvoke(self, messages):
            raise TimeoutError("model endpoint down")

    monkeypatch.setattr(nodes_module, "_build_llm", lambda settings: BrokenModel())
    articles = [
        _payload("a1", "vllm inference engine release notes", "github.com", "beta"),
        _payload("a2", "vllm engine updates published", "news.example.org", "betab"),
    ]
    result = await _cluster(articles)
    assert any(error["source"] == "event_verification" for error in result["errors"])
    assert result["stats"]["semantic"]["model_linked"] == 0
    assert len(result["events"]) == 2


async def test_unrelated_topics_are_not_reviewed_or_merged(semantic_env, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()
    _verdict_model(monkeypatch, [])
    articles = [
        _payload("a1", "vLLM ships release", "github.com", "alpha"),
        _payload("a2", "A paper about evaluation methodology", "arxiv.org", "gamma"),
    ]
    result = await _cluster(articles)
    assert result["stats"]["semantic"]["reviewed_pairs"] == 0
    assert len(result["events"]) == 2


async def test_review_band_without_model_does_not_link(semantic_env):
    """LLM disabled: candidates are counted but nothing merges (no blind linking)."""
    articles = [
        _payload("a1", "vllm inference engine release notes", "github.com", "beta"),
        _payload("a2", "vllm engine updates published", "news.example.org", "betab"),
    ]
    result = await _cluster(articles)
    info = result["stats"]["semantic"]
    assert info["reviewed_pairs"] == 1 and info["model_linked"] == 0
    assert len(result["events"]) == 2


async def test_conflicting_versions_are_never_asked_of_the_model(semantic_env, monkeypatch):
    """Policy pin: a pair whose titles carry different explicit versions is vetoed
    deterministically before the question stage — asking the model costs tokens and
    it once approved exactly such a merge (three vLLM releases, one stored event)."""
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()
    seen = _verdict_model(monkeypatch, [True])
    articles = [
        _payload("a1", "vllm 0.4.42 release notes", "github.com", "beta"),
        _payload("a2", "Release 0.4.41 of vllm", "news.example.org", "betab"),
    ]
    result = await _cluster(articles)
    info = result["stats"]["semantic"]
    assert info["reviewed_pairs"] == 0 and info["auto_linked"] == 0 and info["model_linked"] == 0
    assert seen == []  # the model was never consulted
    assert len(result["events"]) == 2


async def test_embedding_failure_falls_back_to_title_clustering(semantic_env, monkeypatch):
    async def boom(self, texts):
        raise ConnectionError("embedding endpoint down")

    monkeypatch.setattr(EmbeddingClient, "embed_with_usage", boom)
    articles = [
        _payload("a1", "vLLM ships release", "github.com", "alpha"),
        _payload("a2", "vLLM ships release", "github.com", "alpha"),
    ]
    result = await _cluster(articles)
    assert any(error["source"] == "embedding" for error in result["errors"])
    assert result["stats"]["semantic"]["vectors_new"] == 0
    assert len(result["events"]) == 1  # the title pass still did its job


async def test_vectors_are_cached_between_runs(semantic_env):
    articles = [_payload("a1", "vLLM ships release", "github.com", "alpha")]
    first = await _cluster(articles)
    assert first["stats"]["semantic"]["vectors_new"] == 1
    second = await _cluster(articles)
    assert second["stats"]["semantic"]["vectors_new"] == 0
    assert second["stats"]["semantic"]["vectors_cached"] == 1


async def test_history_link_uses_embeddings_not_only_article_ids(semantic_env):
    """A re-reported story under a new URL still joins its stored event."""
    database = Database(get_settings().database_url)
    database.initialize()
    with database.connection() as conn:
        if not _ensure_sqlite_vec(conn):
            pytest.skip("sqlite-vec extension is not loadable on this platform")

    first = await _cluster([_payload("a1", "vLLM ships release", "github.com", "alpha")])
    historical_event_id = first["events"][0]["id"]

    database.save_results(
        first["articles"],
        first["events"],
        uuid4().hex[:8],
        "2026-11-10T00:00:00+00:00",
        first["stats"],
        [],
    )

    second = await _cluster([_payload("b1", "vLLM 发布后续报道", "news.example.org", "alpha")])
    assert second["stats"]["events_linked_to_history"] == 1
    assert second["stats"]["history_linked_by_embedding"] == 1
    assert second["stats"]["semantic"]["history_vector_index"] == "sqlite_vec"
    assert second["events"][0]["id"] == historical_event_id
    assert second["events"][0]["source_count"] == 2
    assert "embedding_history_link" in second["events"][0]["reasons"]


async def test_adjacent_release_versions_never_merge_even_in_the_auto_band(semantic_env):
    """vLLM v0.32.0 and v0.33.0 notes embed at similarity 1.0 (auto band): only the
    version guard keeps adjacent releases from collapsing into one event — the
    lesson from three vLLM releases merging into a single stored event."""
    result = await _cluster(
        [
            _payload("a-32", "vLLM v0.32.0 release notes", "github.com", "alpha"),
            _payload("a-33", "vLLM v0.33.0 release notes", "github.com", "alpha"),
        ]
    )
    info = result["stats"]["semantic"]
    assert info["auto_linked"] == 0
    assert len(result["events"]) == 2


async def test_history_link_vetoed_for_conflicting_versions(semantic_env):
    """A v0.31.0 article must not history-link into the stored v0.30.0 event even
    at similarity 1.0: differing explicit versions are different stories."""
    first = await _cluster([_payload("a1", "vLLM v0.30.0 release notes", "github.com", "alpha")])
    first_event = first["events"][0]["id"]
    database = Database(get_settings().database_url)
    database.initialize()
    database.save_results(
        first["articles"], first["events"], uuid4().hex[:8], "2026-11-15T00:00:00+00:00", first["stats"], []
    )
    second = await _cluster([_payload("b1", "vLLM v0.31.0 release notes", "github.com", "alpha")])
    assert second["stats"]["events_linked_to_history"] == 0
    assert second["events"][0]["id"] != first_event


async def test_recollected_old_article_rejoins_its_aged_out_event(semantic_env):
    """GitHub release feeds keep publishing an item for weeks; once its event has
    aged out of EVENT_LINK_DAYS the recollection must still rejoin that event
    (article-id ownership), not mint a duplicate — the 2026-11-16 vLLM dupe."""
    old = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    first = await _cluster([_payload("a-old", "vLLM v0.20.0 release notes", "github.com", "alpha", published_at=old)])
    historical_event_id = first["events"][0]["id"]
    database = Database(get_settings().database_url)
    database.initialize()
    database.save_results(
        first["articles"], first["events"], uuid4().hex[:8], "2026-10-17T00:00:00+00:00", first["stats"], []
    )

    # The recency window alone would no longer see the event...
    assert database.get_recent_event_payloads(14) == []
    # ...but ownership by article id does.
    owned = database.get_event_payloads_for_articles(["a-old"])
    assert [event["id"] for event in owned] == [historical_event_id]

    second = await _cluster([_payload("a-old", "vLLM v0.20.0 release notes", "github.com", "alpha", published_at=old)])
    assert second["stats"]["events_linked_to_history"] == 1
    assert second["events"][0]["id"] == historical_event_id


async def test_history_link_falls_back_to_json_when_vector_index_is_disabled(semantic_env, monkeypatch):
    monkeypatch.setenv("VECTOR_INDEX_ENABLED", "false")
    get_settings.cache_clear()

    first = await _cluster([_payload("a1", "vLLM ships release", "github.com", "alpha")])
    historical_event_id = first["events"][0]["id"]

    database = Database(get_settings().database_url)
    database.initialize()
    database.save_results(
        first["articles"],
        first["events"],
        uuid4().hex[:8],
        "2026-11-10T00:00:00+00:00",
        first["stats"],
        [],
    )

    second = await _cluster([_payload("b1", "vLLM 发布后续报道", "news.example.org", "alpha")])
    assert second["stats"]["events_linked_to_history"] == 1
    assert second["stats"]["history_linked_by_embedding"] == 1
    assert second["stats"]["semantic"]["history_vector_index"] == "json"
    assert second["events"][0]["id"] == historical_event_id


async def test_history_links_survive_index_collision_between_lists(semantic_env):
    """Stored-event indices and current-cluster indices are different namespaces:
    linking cluster 0 to stored event 1 must not cancel cluster 1's link to stored
    event 0 (one shared taken-set used to silently drop such candidates)."""
    first = await _cluster(
        [
            _payload("a1", "Alpha model release", "one.example.com", "alpha", "2026-11-10T00:00:00+00:00"),
            _payload("a2", "Gamma benchmark results", "two.example.com", "gamma", "2026-11-09T00:00:00+00:00"),
        ]
    )
    assert len(first["events"]) == 2
    history_event_of = {article["id"]: article["event_id"] for article in first["articles"]}
    database = Database(get_settings().database_url)
    database.initialize()
    database.save_results(
        first["articles"], first["events"], uuid4().hex[:8], "2026-11-10T00:00:00+00:00", first["stats"], []
    )

    second = await _cluster(
        [
            _payload("b1", "Gamma benchmark: fresh numbers", "three.example.net", "gamma"),
            _payload("b2", "Alpha model: what changed", "four.example.org", "alpha"),
        ]
    )
    assert second["stats"]["events_linked_to_history"] == 2
    members = {event["id"]: sorted(event["article_ids"]) for event in second["events"]}
    assert members[history_event_of["a1"]] == ["a1", "b2"]
    assert members[history_event_of["a2"]] == ["a2", "b1"]


async def test_history_link_survives_within_run_merge(semantic_env):
    """A current story that first links to a stored event, then merges with siblings,
    must keep the stored event id after the within-run merge reindexes clusters."""
    first = await _cluster([_payload("a1", "vLLM ships release", "github.com", "alpha")])
    historical_event_id = first["events"][0]["id"]
    database = Database(get_settings().database_url)
    database.initialize()
    database.save_results(
        first["articles"],
        first["events"],
        uuid4().hex[:8],
        "2026-11-10T00:00:00+00:00",
        first["stats"],
        [],
    )

    second = await _cluster(
        [
            _payload("b1", "vLLM release lands", "one.example.com", "alpha"),
            _payload("b2", "vLLM release: what changed", "two.example.net", "alpha"),
            _payload("b3", "Team ships vLLM release", "three.example.org", "alpha"),
        ]
    )
    assert second["stats"]["events_linked_to_history"] == 1
    assert len(second["events"]) == 1
    assert second["events"][0]["id"] == historical_event_id
    assert sorted(second["events"][0]["article_ids"]) == ["a1", "b1", "b2", "b3"]


# ------------------------------------------------ end-to-end with the brief --


async def test_brief_reports_cross_source_corroboration(tmp_path, monkeypatch, semantic_env):
    """Graph-level: one story echoed by another publisher becomes a multi-source event."""
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [{"id": "feed-a", "name": "Feed A", "url": "https://feeds.example.com/a.xml"}],
                "filters": {"include_keywords": ["vllm"], "exclude_keywords": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    get_settings.cache_clear()

    from app.sources.rss import RSSSource

    async def fake_rss(self):
        # Both bodies carry the "alpha" marker so the semantic pass links them; the
        # wording differs on purpose, otherwise the two publishers are the same text
        # (a syndicated copy) and would collapse into one evidence chain.
        return [
            Article.model_validate(_payload("a1", "vLLM 发布 0.33 版，推理吞吐翻倍", "github.com", "alpha")),
            Article.model_validate(
                _payload("a2", "vLLM ships 0.33 with faster inference", "techcrunch.com", "alpha second-hand")
            ),
        ]

    monkeypatch.setattr(RSSSource, "fetch", fake_rss)

    from app.graph.workflow import get_graph, run_config

    run_id = uuid4().hex[:16]
    result = await get_graph().ainvoke(
        {
            "run_id": run_id,
            "started_at": "2026-11-10T00:00:00+00:00",
            "articles": [],
            "events": [],
            "errors": [],
            "stats": {},
        },
        run_config(run_id),
    )
    assert result["stats"]["events"] == 1
    assert result["stats"]["semantic"]["auto_linked"] == 1

    brief = Database(get_settings().database_url).get_latest_brief()
    assert "多源印证 1 个" in brief["markdown"]
    # Corroboration counts the two trusted publishers, not the article rows.
    assert "可信发布方 2" in brief["markdown"]
