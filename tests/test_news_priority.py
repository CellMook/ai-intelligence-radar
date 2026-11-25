from pathlib import Path

import httpx
import yaml

from app.config import get_settings
from app.graph.nodes import analyze_node, build_sources, cluster_articles, filter_node
from app.models import Article
from app.sources.hackernews import HackerNewsSource

OFFICIAL_FEED = "https://nvidianews.nvidia.com/cats/press_release.xml"
OFFICIAL_URL = "https://nvidianews.nvidia.com/news/nvidia-board-reinstates-jensen-huang"
APPOINTMENT = "NVIDIA Board Reinstates Jensen Huang as President, CEO and Board Director"


def _article(article_id, source_id, url, title, *, metadata=None):
    return Article(
        id=article_id, source_id=source_id, source_name=source_id, url=url,
        title=title, category="business", metadata=metadata or {},
    ).model_dump(mode="json")


async def test_priority_survives_filter_and_preserves_source_provenance():
    result = filter_node({"articles": [
        _article("official", "nvidia_newsroom", OFFICIAL_URL, APPOINTMENT,
                 metadata={"feed_url": OFFICIAL_FEED}),
        _article("unrelated", "nvidia_newsroom", OFFICIAL_URL, "NVIDIA CEO speaks at dinner",
                 metadata={"feed_url": OFFICIAL_FEED}),
        _article("unknown", "other_rss", "https://example.org/post", APPOINTMENT,
                 metadata={"feed_url": "https://example.org/feed"}),
        _article("crossdomain", "nvidia_newsroom", "https://openai.com/story", APPOINTMENT),
        _article("relay", "x_watch_nvidiaai", "https://x.com/NVIDIAAI/status/1", APPOINTMENT,
                 metadata={"feed_url": "https://fxtwitter.com/NVIDIAAI/feed.xml"}),
        _article("hot", "hackernews:hot:nvidia", "https://news.ycombinator.com/item?id=1",
                 "Nvidia finally has a new CEO", metadata={"points": 550, "num_comments": 350}),
        _article("ordinary", "hackernews:hot:nvidia", "https://news.ycombinator.com/item?id=2",
                 "Nvidia gossip", metadata={"points": 10}),
        _article("offtopic", "hackernews:hot:nvidia", "https://news.ycombinator.com/item?id=3",
                 "A long story about mountain climbing", metadata={"points": 500}),
    ]})
    assert {article["id"] for article in result["articles"]} == {"official", "hot"}

    analyzed = await analyze_node(result)
    articles = {article["id"]: article for article in analyzed["articles"]}
    assert articles["official"]["importance_score"] >= 0.90
    assert articles["official"]["evidence_tier"] == "primary"
    assert articles["hot"]["importance_score"] >= 0.75
    assert articles["hot"]["evidence_tier"] == "social"
    _, events, _ = cluster_articles(analyzed["articles"])
    trusted = [event for event in events if event["evidence_tier"] == "primary"]
    assert len(trusted) == 1
    assert trusted[0]["headline_article_id"] == "official"


async def test_hot_hn_queries_use_recent_popularity_search(monkeypatch):
    config = yaml.safe_load(Path("configs/sources.yaml").read_text(encoding="utf-8"))
    sources = {source.source_id: source for source in build_sources(get_settings(), config, [])}
    assert sources["nvidia_newsroom"].url == OFFICIAL_FEED
    source = sources["hackernews:hot:nvidia"]
    assert isinstance(source, HackerNewsSource)

    def handler(request):
        assert request.url.path == "/api/v1/search"
        assert request.url.params["query"] == "Nvidia"
        assert "created_at_i>=" in request.url.params["numericFilters"]
        assert "points>=200" in request.url.params["numericFilters"]
        return httpx.Response(200, json={"hits": [{
            "title": APPOINTMENT, "objectID": "1", "url": OFFICIAL_URL, "points": 550,
        }]})

    monkeypatch.setattr("app.sources.hackernews.source_client", lambda **_: httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ))
    result = await source.fetch()
    assert result[0].source_id == "hackernews:hot:nvidia"
    assert result[0].metadata["points"] == 550
