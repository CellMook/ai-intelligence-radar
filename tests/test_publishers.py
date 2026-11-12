"""Publisher ownership grouping and its effect on independent-source counting."""

import pytest

from app.config import get_settings
from app.graph.nodes import cluster_articles
from app.models import Article
from app.publishers import load_publishers

TITLE = "Open source agent framework reaches stable release"


def _write_config(tmp_path, body: str):
    path = tmp_path / "publishers.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_owner_lookup_normalizes_domains_and_urls(tmp_path):
    path = _write_config(
        tmp_path,
        """
owners:
  Google:
    - google.com
    - https://blog.google/technology/
  OpenAI:
    - openai.com
""",
    )
    publishers = load_publishers(path)

    assert publishers.owner_for("news.google.com") == "Google"
    assert publishers.owner_for("google.com") == "Google"
    assert publishers.owner_for("blog.google") == "Google"
    assert publishers.owner_for("openai.com") == "OpenAI"
    assert publishers.owner_for("example.com") == "example.com"
    assert publishers.owners_for(["google.com", "blog.google", "openai.com"]) == [
        "Google",
        "OpenAI",
    ]


def test_missing_config_means_each_domain_is_its_own_publisher(tmp_path):
    publishers = load_publishers(tmp_path / "missing.yaml")

    assert publishers.owner_for("a.example.com") == "example.com"
    assert publishers.owners_for(["a.example.com", "b.example.net"]) == [
        "example.com",
        "example.net",
    ]


def test_shipped_ownership_map_is_valid_and_keeps_platforms_separate():
    publishers = load_publishers()

    assert publishers.owner_for("google.com") == "Google"
    assert publishers.owner_for("blog.google") == "Google"
    assert publishers.owner_for("github.com") == "github.com"
    assert publishers.owner_for("foo.github.io") == "foo.github.io"


def test_duplicate_domain_assignment_is_rejected(tmp_path):
    path = _write_config(
        tmp_path,
        """
owners:
  Google:
    - example.com
  Alphabet:
    - news.example.com
""",
    )
    with pytest.raises(ValueError, match="assigned to both"):
        load_publishers(path)


def test_malformed_owners_shape_is_rejected(tmp_path):
    path = _write_config(tmp_path, "owners:\n  - google.com\n")
    with pytest.raises(TypeError, match="must map owner names"):
        load_publishers(path)


def test_event_source_count_uses_owner_groups(tmp_path, monkeypatch):
    path = _write_config(
        tmp_path,
        """
owners:
  Google:
    - google.com
    - googleblog.com
  OpenAI:
    - openai.com
""",
    )
    monkeypatch.setenv("PUBLISHERS_CONFIG", str(path))
    get_settings.cache_clear()

    common = {
        "title": TITLE,
        "source_id": "feed",
        "source_name": "Feed",
        "summary": "Stable release",
        "importance_score": 0.7,
    }
    articles = [
        Article(id="1", url="https://google.com/1", publisher_domain="google.com", **common),
        Article(id="2", url="https://googleblog.com/2", publisher_domain="googleblog.com", **common),
        Article(id="3", url="https://openai.com/3", publisher_domain="openai.com", **common),
    ]
    _, events, _ = cluster_articles([article.model_dump(mode="json") for article in articles])

    assert len(events) == 1
    assert events[0]["source_count"] == 2
    assert events[0]["source_owners"] == ["Google", "OpenAI"]
    assert events[0]["source_domains"] == ["google.com", "googleblog.com", "openai.com"]


def test_merging_a_known_event_recomputes_the_owner_count(tmp_path, monkeypatch):
    path = _write_config(
        tmp_path,
        """
owners:
  Google:
    - google.com
    - googleblog.com
""",
    )
    monkeypatch.setenv("PUBLISHERS_CONFIG", str(path))
    get_settings.cache_clear()

    known = [
        {
            "id": "known-event",
            "title": TITLE,
            "article_ids": ["1"],
            "source_domains": ["google.com"],
            "source_count": 1,
            "importance_score": 0.6,
            "first_seen": "2026-11-01T00:00:00+00:00",
            "last_seen": "2026-11-05T00:00:00+00:00",
        }
    ]
    article = Article(
        id="1",
        title=TITLE,
        url="https://googleblog.com/1",
        source_id="feed",
        source_name="Feed",
        publisher_domain="googleblog.com",
        importance_score=0.8,
    )
    _, events, merge_info = cluster_articles(
        [article.model_dump(mode="json")], known_events=known
    )

    assert merge_info["linked_events"] == 1
    assert events[0]["id"] == "known-event"
    assert events[0]["source_count"] == 1
    assert events[0]["source_owners"] == ["Google"]
    assert events[0]["source_domains"] == ["google.com", "googleblog.com"]
