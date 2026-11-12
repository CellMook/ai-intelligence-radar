import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client

SUBREDDIT_RE = re.compile(r"^[A-Za-z0-9_]{2,30}$")
SORTS = {"hot", "new", "top"}
USER_AGENT = "AI-Intelligence-Radar/0.1 (self-hosted intelligence digest)"


def parse_reddit_listing(payload: Any, subreddit: str) -> list[Article]:
    children = ((payload or {}).get("data") or {}).get("children") or []
    articles: list[Article] = []
    for child in children:
        post = (child or {}).get("data") or {}
        post_id = str(post.get("id") or post.get("name") or "").strip()
        title = str(post.get("title") or "").strip()
        permalink = str(post.get("permalink") or "").strip()
        if not post_id or not title or not permalink:
            continue
        external_url = str(post.get("url") or "").strip()
        url = f"https://www.reddit.com{permalink}"
        is_self_post = external_url.startswith(f"https://www.reddit.com/r/{subreddit}")
        content = str(post.get("selftext") or "") if is_self_post else ""
        created_utc = post.get("created_utc")
        published_at = None
        if isinstance(created_utc, (int, float)):
            published_at = datetime.fromtimestamp(float(created_utc), tz=UTC)
        author = str(post.get("author") or "") or None
        flair = str(post.get("link_flair_text") or "") or None
        articles.append(
            Article(
                id=hashlib.sha256(f"reddit:{post_id}".encode()).hexdigest()[:20],
                title=title,
                url=url,
                source_id=f"reddit:{subreddit}",
                source_name=f"Reddit · r/{subreddit}",
                publisher_domain="reddit.com",
                content=content[:12000],
                author=author,
                published_at=published_at,
                category="community",
                metadata={
                    "subreddit": subreddit,
                    "score": post.get("score"),
                    "num_comments": post.get("num_comments"),
                    "flair": flair,
                    "external_url": external_url if not is_self_post else "",
                },
            )
        )
    return articles


class RedditSource(BaseSource):
    """Fetches top listings for one subreddit via Reddit's public JSON API.

    Reddit blocks many datacenter IPs (HTTP 403/empty); the per-source
    isolation in collect turns that into a recorded error, not a failed run.
    """

    source_type = "reddit"

    def __init__(self, subreddit: str, sort: str = "hot", limit: int = 15, timeout: float = 20.0) -> None:
        if not SUBREDDIT_RE.match(subreddit):
            raise ValueError(f"invalid subreddit name: {subreddit!r}")
        if sort not in SORTS:
            raise ValueError(f"unsupported reddit sort: {sort!r} (use hot/new/top)")
        self.subreddit = subreddit
        self.sort = sort
        self.limit = max(1, min(50, limit))
        self.timeout = timeout
        self.source_id = f"reddit:{subreddit}"
        self.source_name = f"Reddit · r/{subreddit}"

    async def fetch(self) -> list[Article]:
        url = f"https://www.reddit.com/r/{self.subreddit}/{self.sort}.json"
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            response = await client.get(url, params={"limit": self.limit, "raw_json": 1}, headers={"User-Agent": USER_AGENT})
            response.raise_for_status()
            payload = response.json()
        return parse_reddit_listing(payload, self.subreddit)
