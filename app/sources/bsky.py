"""Bluesky (AT Protocol) author timelines: free, credential-free, engagement-aware.

Why this exists: X/Twitter has no free *read* API (the free tier is write-only) and
the free profile mirrors that once fronted RSS for X accounts (Nitter and its
successors) are behind bot walls as of 2026 — measured from this deployment: 451 /
403 / anti-bot challenge on every instance tried. Bluesky is the open network where
much of the same AI crowd posts, and its public AppView endpoint needs no account
at all: one request per author returns recent posts **plus like / repost / reply /
quote / bookmark counts**, which is exactly the hotness signal this pipeline needs.

Two deliberate limits:

* Only the public AppView host is used, and only ``getAuthorFeed``. Bluesky's search
  endpoint is WAF-blocked from datacenter exits and its trending endpoints answer
  501, so "hot" here means *high engagement from accounts you chose*, not "the
  platform's trending list" — no scraping of someone else's aggregator page.
* Engagement counts are recorded in ``metadata`` and echoed into the tail of
  ``content`` so the analysis model can weigh reach; ``min_likes`` drops chatter
  below a threshold before it costs an LLM call.

Routing follows every other source: the shared client factory applies ``FETCH_PROXY``
when configured, and the source exposes ``url`` so the collect-time SSRF guard
validates it like any configured feed.
"""

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client

APPVIEW = "https://public.api.bsky.app"
# AT-identifier handles: DNS-like labels (also accepts DID-form actors loosely via
# the same character class; the API is the authority on whether it resolves).
HANDLE_RE = re.compile(r"^[A-Za-z0-9._:~-]{3,253}$")
POST_TYPE = "app.bsky.feed.post"
FEED_FILTERS = {
    "posts_no_replies",
    "posts_with_replies",
    "posts_with_media",
    "posts_and_author_threads",
}
USER_AGENT = "AI-Intelligence-Radar/0.1 (self-hosted intelligence digest)"


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def parse_author_feed(payload: Any, account: str, *, min_likes: int = 0) -> list[Article]:
    """Turn one getAuthorFeed response into articles.

    Repost entries carry a ``app.bsky.feed.repost`` record (its own text is empty),
    so they are skipped by type rather than by emptiness: the original post is
    already in the feed as its own entry.
    """
    feed = (payload or {}).get("feed") or []
    articles: list[Article] = []
    for item in feed:
        post = (item or {}).get("post") or {}
        record = post.get("record") or {}
        uri = str(post.get("uri") or "").strip()
        text = str(record.get("text") or "").strip()
        if not uri or not text or record.get("$type") not in (None, POST_TYPE):
            continue
        likes = int(post.get("likeCount") or 0)
        if likes < max(0, min_likes):
            continue
        author = post.get("author") or {}
        author_handle = str(author.get("handle") or account).strip()
        cid = uri.rsplit("/", 1)[-1]
        url = f"https://bsky.app/profile/{author_handle}/post/{cid}"
        counts = {
            "likes": likes,
            "reposts": int(post.get("repostCount") or 0),
            "replies": int(post.get("replyCount") or 0),
            "quotes": int(post.get("quoteCount") or 0),
            "bookmarks": int(post.get("bookmarkCount") or 0),
        }
        engagement = f"[互动 赞/转/回复/引用: {counts['likes']}/{counts['reposts']}/{counts['replies']}/{counts['quotes']}]"
        articles.append(
            Article(
                id=hashlib.sha256(f"bsky:{uri}".encode()).hexdigest()[:20],
                title=text.splitlines()[0][:200],
                url=url,
                # The source identity is the configured timeline, not the post's
                # author. getAuthorFeed does hand back posts whose `author.handle`
                # is someone else (observed live: bsky:fry69.dev and
                # bsky:timkellogg.me under swyx.io's feed), and an author-derived id
                # invents source ids the config never defined — which then look like
                # retired sources to `airadar retire` and split the health counters.
                # The real author stays visible in source_name and metadata.
                source_id=f"bsky:{account}",
                source_name=f"Bluesky · {author.get('displayName') or author_handle}",
                publisher_domain="bsky.app",
                content=f"{text}\n\n{engagement}"[:12000],
                author=str(author.get("displayName") or author_handle) or None,
                published_at=_parse_ts(record.get("createdAt")),
                category="community",
                metadata={
                    "account": author_handle,
                    "feed_account": account,
                    "at_uri": uri,
                    **counts,
                },
            )
        )
    return articles


class BlueskySource(BaseSource):
    """Recent posts of one Bluesky account via the public AppView (no credentials)."""

    source_type = "bsky"

    def __init__(
        self,
        account: str,
        limit: int = 20,
        timeout: float = 20.0,
        post_filter: str = "posts_no_replies",
        min_likes: int = 0,
    ) -> None:
        if not HANDLE_RE.match(account or ""):
            raise ValueError(f"invalid Bluesky handle: {account!r}")
        if post_filter not in FEED_FILTERS:
            raise ValueError(f"unsupported bsky filter: {post_filter!r} (use {'/'.join(sorted(FEED_FILTERS))})")
        self.account = account
        self.limit = max(1, min(100, limit))
        self.timeout = timeout
        self.post_filter = post_filter
        self.min_likes = max(0, int(min_likes))
        self.source_id = f"bsky:{account}"
        self.source_name = f"Bluesky · {account}"
        # Exposed for the collect-time SSRF guard, which validates configured URLs.
        self.url = f"{APPVIEW}/xrpc/app.bsky.feed.getAuthorFeed"

    async def fetch(self) -> list[Article]:
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            response = await client.get(
                self.url,
                params={"actor": self.account, "limit": self.limit, "filter": self.post_filter},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            )
            response.raise_for_status()
            payload = response.json()
        return parse_author_feed(payload, self.account, min_likes=self.min_likes)
