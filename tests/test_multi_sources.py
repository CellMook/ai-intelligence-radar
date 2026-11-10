"""Offline tests for the GitHub / Reddit / arXiv collectors.

Parser tests use recorded payloads; the multi-source integration test patches
httpx at transport level so the real fetch+parse code runs with no network.
"""

from uuid import uuid4

import httpx
import pytest
import yaml

from app.config import get_settings
from app.sources.arxiv import ArxivSource, parse_arxiv_feed
from app.sources.github import GitHubSource, parse_releases
from app.sources.reddit import RedditSource, parse_reddit_listing

# ---------------------------------------------------------------- GitHub ----

RELEASES_PAYLOAD = [
    {
        "id": 101,
        "tag_name": "0.4.12",
        "name": "langgraph 0.4.12",
        "html_url": "https://github.com/langchain-ai/langgraph/releases/tag/0.4.12",
        "body": "Fixes checkpoint resume behavior.",
        "draft": False,
        "prerelease": False,
        "published_at": "2026-11-09T10:00:00Z",
        "author": {"login": "release-bot"},
    },
    {
        "id": 102,
        "tag_name": "0.5.0rc1",
        "name": "",
        "html_url": "",
        "body": "",
        "draft": False,
        "prerelease": True,
        "published_at": "not-a-date",
        "author": {},
    },
    {"id": 103, "tag_name": "wip", "draft": True},
    {"tag_name": "0.4.11"},  # no id -> skipped
]


def test_parse_releases_skips_drafts_and_bad_entries():
    articles = parse_releases(RELEASES_PAYLOAD, "langchain-ai/langgraph")
    assert [a.title for a in articles] == ["langgraph 0.4.12", "langchain-ai/langgraph 0.5.0rc1"]
    first = articles[0]
    assert first.source_id == "github:langchain-ai/langgraph"
    assert first.publisher_domain == "github.com"
    assert first.metadata["tag"] == "0.4.12"
    assert first.published_at is not None and first.published_at.year == 2026
    assert first.author == "release-bot"
    # Missing html_url falls back to the canonical release tag URL; bad dates -> None.
    assert articles[1].url == "https://github.com/langchain-ai/langgraph/releases/tag/0.5.0rc1"
    assert articles[1].published_at is None
    assert articles[1].metadata["prerelease"] is True


def test_github_source_rejects_invalid_repo():
    with pytest.raises(ValueError):
        GitHubSource(repo="not a repo!!")


# ---------------------------------------------------------------- Reddit ----

LISTING_PAYLOAD = {
    "data": {
        "children": [
            {
                "data": {
                    "id": "abc123",
                    "title": "Qwen3 local inference benchmarks",
                    "permalink": "/r/LocalLLaMA/comments/abc123/qwen3_local_inference_benchmarks/",
                    "url": "https://www.reddit.com/r/LocalLLaMA/comments/abc123/self",
                    "selftext": "Tested llama.cpp with the new quantisation...",
                    "created_utc": 1762740000,
                    "author": "benchmarker",
                    "link_flair_text": "Benchmark",
                    "score": 340,
                    "num_comments": 55,
                }
            },
            {
                "data": {
                    "id": "def456",
                    "title": "Article link post",
                    "permalink": "/r/LocalLLaMA/comments/def456/article_link_post/",
                    "url": "https://someblog.example.com/llm-post",
                    "selftext": "",
                    "created_utc": 1762750000,
                    "author": "[deleted]",
                }
            },
            {"data": {"id": "", "title": "missing id"}},
        ]
    }
}


def test_parse_reddit_listing_handles_self_and_link_posts():
    articles = parse_reddit_listing(LISTING_PAYLOAD, "LocalLLaMA")
    assert len(articles) == 2
    self_post, link_post = articles
    assert self_post.source_id == "reddit:LocalLLaMA"
    assert self_post.content.startswith("Tested llama.cpp")  # selftext only for self posts
    assert link_post.content == ""  # external link posts keep body empty
    assert self_post.metadata["external_url"] == ""
    assert link_post.metadata["external_url"] == "https://someblog.example.com/llm-post"
    assert self_post.metadata["score"] == 340
    assert self_post.published_at is not None


def test_reddit_source_validates_config():
    with pytest.raises(ValueError):
        RedditSource(subreddit="bad name!")
    with pytest.raises(ValueError):
        RedditSource(subreddit="okname", sort="controversial")


# ----------------------------------------------------------------- arXiv ----

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2611.01234v1</id>
    <updated>2026-11-09T17:59:01Z</updated>
    <published>2026-11-09T17:59:01Z</published>
    <title>Hybrid State Management for   Agentic LLM Inference</title>
    <summary>We propose FlashStates, a hybrid state manager for agent inference.</summary>
    <link href="https://arxiv.org/abs/2611.01234v1" rel="alternate" type="text/html"/>
    <author><name>Alice Zhang</name></author>
    <author><name>Bob Lee</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2611.09999v2</id>
    <title></title>
    <summary>no title -> skipped</summary>
  </entry>
</feed>
"""


def test_parse_arxiv_feed_extracts_metadata_and_skips_titleless():
    articles = parse_arxiv_feed(ARXIV_ATOM, "cs.AI")
    assert len(articles) == 1
    art = articles[0]
    assert art.title == "Hybrid State Management for Agentic LLM Inference"  # whitespace collapsed
    assert art.metadata["arxiv_id"] == "2611.01234v1"
    assert art.metadata["primary_category"] == "cs.AI"
    assert art.metadata["authors"] == ["Alice Zhang", "Bob Lee"]
    assert art.category == "research"
    assert art.publisher_domain == "arxiv.org"
    assert art.published_at is not None


def test_parse_arxiv_feed_raises_on_malformed_xml():
    with pytest.raises(ValueError, match="unparsable XML"):
        parse_arxiv_feed("<feed><broken", "cs.AI")


def test_arxiv_source_validates_category():
    with pytest.raises(ValueError):
        ArxivSource(category="not-a-category")
    # Uppercase subcategories (cs.AI, cs.CV) must be accepted (regression).
    assert ArxivSource(category="cs.AI").category == "cs.AI"
    assert ArxivSource(category="stat.ML").category == "stat.ML"


# ------------------------------------------- multi-source integration ------

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Demo</title>
  <item><title>New embedding model beats benchmarks</title>
        <link>https://blog.example.com/embedding-model</link>
        <guid>blog-1</guid>
        <description>A new large language model embedding release.</description>
        <pubDate>Mon, 09 Nov 2026 08:00:00 GMT</pubDate></item>
</channel></rss>
"""

HN_PAYLOAD = {
    "hits": [
        {
            "objectID": "9001",
            "title": "Open source agent framework reaches stable release",
            "url": "https://framework.example.com/release",
            "created_at": "2026-11-09T09:00:00Z",
            "points": 220,
            "author": "hnuser",
        }
    ]
}


def _canned_response(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if url.startswith("https://feeds.example.com/"):
        return httpx.Response(200, text=RSS_XML)
    if url.startswith("https://hn.algolia.com/"):
        return httpx.Response(200, json=HN_PAYLOAD)
    if url.startswith("https://api.github.com/repos/"):
        return httpx.Response(200, json=RELEASES_PAYLOAD)
    if url.startswith("https://www.reddit.com/r/"):
        return httpx.Response(200, json=LISTING_PAYLOAD)
    if url.startswith("https://export.arxiv.org/api/query"):
        return httpx.Response(200, text=ARXIV_ATOM)
    return httpx.Response(404, json={"error": f"unexpected url {url}"})


async def test_five_source_types_pipeline_offline(tmp_path, monkeypatch):
    """Acceptance: >=5 source types flow through the full graph without network."""
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump(
            {
                "rss": [{"id": "feed-a", "name": "Feed A", "url": "https://feeds.example.com/a.xml"}],
                "hackernews": {"enabled": True, "queries": ["agent"], "max_results_per_query": 5},
                "github": {"enabled": True, "repos": ["langchain-ai/langgraph"], "max_releases_per_repo": 3},
                "reddit": {"enabled": True, "subreddits": ["LocalLLaMA"], "sort": "hot", "limit": 5},
                "arxiv": {"enabled": True, "categories": ["cs.AI"], "max_results": 5},
                "filters": {"include_keywords": ["llm", "agent", "framework", "embedding", "state", "langgraph", "inference"], "exclude_keywords": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("SOURCES_CONFIG", str(sources))
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setenv("SSRF_GUARD", "false")
    get_settings.cache_clear()

    transport = httpx.MockTransport(_canned_response)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)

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
    get_settings.cache_clear()

    assert result["errors"] == []
    stats = result["stats"]
    # 1 RSS + 1 HN query + 1 GitHub repo + 1 Reddit subreddit + 1 arXiv category
    assert stats["sources_configured"] == 5
    assert stats["raw_articles"] == 7  # rss 1 + hn 1 + releases 2 + reddit 2 + arxiv 1
    assert stats["filtered_articles"] >= 3

    from app.storage.database import Database

    db = Database(get_settings().database_url)
    source_ids = {row["source_id"] for row in db.list_articles(50)}
    assert source_ids == {
        "feed-a",
        "hackernews:agent",
        "github:langchain-ai/langgraph",
        "reddit:LocalLLaMA",
        "arxiv:cs.AI",
    }
