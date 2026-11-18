"""Bluesky source: the credential-free stand-in for reading X.

No network: the AppView payload is a fixture and HTTP is mocked at transport level.
What these tests pin down is the part that makes this source useful for *hot*
information — engagement counts reaching both metadata and the model's input text,
repost entries skipped by record type, ``min_likes`` dropping chatter before it
costs an LLM call — plus config validation and the request parameters.
"""

import httpx
import pytest

from app.sources.bsky import BlueskySource, parse_author_feed

AUTHOR_FEED = {
    "cursor": "abc",
    "feed": [
        {
            "post": {
                "uri": "at://did:plc:aaa/app.bsky.feed.post/3jkq2x",
                "cid": "3jkq2x",
                "author": {"handle": "simonwillison.net", "displayName": "Simon Willison"},
                "record": {
                    "$type": "app.bsky.feed.post",
                    "text": "A new open weights model beats the frontier on code.\nsecond line",
                    "createdAt": "2026-11-17T01:02:03.500Z",
                },
                "likeCount": 120,
                "repostCount": 30,
                "replyCount": 12,
                "quoteCount": 4,
                "bookmarkCount": 9,
            }
        },
        {
            # A repost entry: its own record is a repost, the original is a separate entry.
            "post": {
                "uri": "at://did:plc:aaa/app.bsky.feed.repost/3zzz",
                "author": {"handle": "simonwillison.net"},
                "record": {"$type": "app.bsky.feed.repost", "subject": {"uri": "at://x"}},
                "likeCount": 0,
            }
        },
        {
            "post": {
                "uri": "at://did:plc:bbb/app.bsky.feed.post/3low",
                "author": {"handle": "someone.bsky.social", "displayName": "Someone"},
                "record": {
                    "$type": "app.bsky.feed.post",
                    "text": "quick reply to a friend",
                    "createdAt": "2026-11-16T10:00:00Z",
                },
                "likeCount": 3,
            }
        },
        {"post": {"uri": "at://did:plc:ccc/app.bsky.feed.post/3empty", "record": {"text": "   "}}},
    ],
}


def test_reposts_and_empty_posts_are_skipped():
    articles = parse_author_feed(AUTHOR_FEED, "simonwillison.net")
    assert [a.metadata["at_uri"] for a in articles] == [
        "at://did:plc:aaa/app.bsky.feed.post/3jkq2x",
        "at://did:plc:bbb/app.bsky.feed.post/3low",
    ]


def test_engagement_counts_reach_metadata_and_the_model_input():
    article = parse_author_feed(AUTHOR_FEED, "simonwillison.net")[0]
    assert (article.metadata["likes"], article.metadata["reposts"]) == (120, 30)
    assert article.metadata["replies"] == 12 and article.metadata["quotes"] == 4
    # The analysis prompt sees title + content only, so reach has to be in the text.
    assert "120/30/12/4" in article.content
    assert article.content.startswith("A new open weights model")


def test_post_url_id_and_timestamp_are_derived():
    article = parse_author_feed(AUTHOR_FEED, "simonwillison.net")[0]
    assert article.url == "https://bsky.app/profile/simonwillison.net/post/3jkq2x"
    assert article.source_id == "bsky:simonwillison.net"
    assert article.publisher_domain == "bsky.app"
    assert article.title == "A new open weights model beats the frontier on code."  # first line
    assert article.published_at is not None and article.published_at.year == 2026
    # Identity is the post, not the configured account: re-fetching under any
    # account name updates the same row instead of duplicating it.
    assert len(article.id) == 20 and article.id == parse_author_feed(AUTHOR_FEED, "x")[0].id


def test_source_id_stays_the_configured_timeline_when_the_author_differs():
    """getAuthorFeed does hand back posts whose ``author.handle`` is someone else.

    Deriving the source id from the author invents source ids the config never
    defined — it happened live: ``bsky:fry69.dev`` and ``bsky:timkellogg.me``
    appeared under another account's feed, and each then read as a *retired*
    source to `airadar retire` and split the per-source health counters. The real
    author stays visible in the URL, source_name and metadata.
    """
    articles = parse_author_feed(AUTHOR_FEED, "simonwillison.net")
    assert {article.source_id for article in articles} == {"bsky:simonwillison.net"}
    foreign = articles[1]
    assert foreign.metadata["account"] == "someone.bsky.social"
    assert foreign.metadata["feed_account"] == "simonwillison.net"
    assert foreign.source_name == "Bluesky · Someone"
    assert foreign.url == "https://bsky.app/profile/someone.bsky.social/post/3low"


def test_min_likes_drops_low_engagement_chatter():
    kept = parse_author_feed(AUTHOR_FEED, "simonwillison.net", min_likes=10)
    assert [a.metadata["likes"] for a in kept] == [120]
    assert parse_author_feed({}, "x") == []
    assert parse_author_feed(None, "x") == []


def test_missing_or_odd_timestamp_is_tolerated():
    payload = {"feed": [{"post": {"uri": "at://d/app.bsky.feed.post/1", "record": {"text": "hi"}}}]}
    article = parse_author_feed(payload, "someone.bsky.social")[0]
    assert article.published_at is None
    assert article.author == "someone.bsky.social"  # displayName absent -> handle


def test_source_validates_handle_and_filter():
    with pytest.raises(ValueError):
        BlueskySource(account="not a handle!")
    with pytest.raises(ValueError):
        BlueskySource(account="ok.bsky.social", post_filter="trending")
    source = BlueskySource(account="ok.bsky.social", limit=999, min_likes=-5)
    assert source.limit == 100 and source.min_likes == 0


async def test_fetch_sends_actor_limit_and_filter(monkeypatch):
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=AUTHOR_FEED)

    transport = httpx.MockTransport(handler)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)
    source = BlueskySource(account="simonwillison.net", limit=15, min_likes=10)
    articles = await source.fetch()

    assert str(seen[0]) == (
        "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"
        "?actor=simonwillison.net&limit=15&filter=posts_no_replies"
    )
    assert [a.metadata["likes"] for a in articles] == [120]  # min_likes applied
    assert source.url.startswith("https://public.api.bsky.app/")  # validated by the SSRF guard


# ------------------------------------------------------- config → source wiring ---

MINI_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Digest</title>
  <item><title>Oldest issue</title><link>https://a.example.com/1</link><guid>1</guid>
        <pubDate>Mon, 01 Jan 2024 08:00:00 GMT</pubDate></item>
  <item><title>Newest issue</title><link>https://a.example.com/3</link><guid>3</guid>
        <pubDate>Tue, 17 Nov 2026 08:00:00 GMT</pubDate></item>
  <item><title>Middle issue</title><link>https://a.example.com/2</link><guid>2</guid>
        <pubDate>Wed, 09 Sep 2026 08:00:00 GMT</pubDate></item>
</channel></rss>
"""


async def test_collect_node_wires_bsky_and_the_item_cap(tmp_path, monkeypatch):
    """Both new config knobs reach the sources; a junk handle is isolated, not fatal."""
    import yaml

    from app.config import get_settings
    from app.graph.nodes import collect_node

    config = tmp_path / "sources.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "rss": [{"id": "digest", "name": "Digest", "url": "http://8.8.8.8/feed", "max_items": 2}],
                "bsky": {
                    "enabled": True,
                    "accounts": ["simonwillison.net", "bad handle!"],
                    "posts_per_account": 15,
                    "min_likes": 10,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOURCES_CONFIG", str(config))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'radar.db'}")
    monkeypatch.setenv("SSRF_GUARD", "false")  # the AppView hostname would need DNS
    get_settings.cache_clear()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("http://8.8.8.8/"):
            return httpx.Response(200, text=MINI_FEED)
        if url.startswith("https://public.api.bsky.app/"):
            return httpx.Response(200, json=AUTHOR_FEED)
        return httpx.Response(404, json={"error": f"unexpected url {url}"})

    transport = httpx.MockTransport(handler)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)

    try:
        out = await collect_node({"errors": []})
    finally:
        get_settings.cache_clear()

    by_source = {row["source"]: row for row in out["stats"]["source_results"]}
    assert by_source["digest"]["articles"] == 2  # newest two, not the first two
    assert by_source["bsky:simonwillison.net"]["articles"] == 1  # min_likes=10 keeps one
    assert any("invalid bsky account" in str(err["error"]) for err in out["errors"])
