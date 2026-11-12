import hashlib
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from app.domains import registrable_domain_from_url
from app.models import Article
from app.security import UnsafeURL, ensure_public_http_url
from app.sources.base import BaseSource
from app.sources.client import source_client
from app.sources.limiter import HostRateLimiter, get_host_limiter

REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
USER_AGENT = "AI-Intelligence-Radar/0.1 (+RSS reader)"


def _parse_date(entry: Any) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        return datetime(*parsed[:6], tzinfo=UTC)
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            dt = parsedate_to_datetime(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (TypeError, ValueError, OverflowError):
            return None
    return None


class RSSSource(BaseSource):
    source_type = "rss"

    def __init__(
        self,
        source_id: str,
        source_name: str,
        url: str,
        category: str = "general",
        timeout: float = 20.0,
        max_redirects: int = 5,
        host_min_interval: float = 1.0,
        ssrf_guard: bool = True,
        limiter: HostRateLimiter | None = None,
    ) -> None:
        self.source_id = source_id
        self.source_name = source_name
        self.url = url
        self.category = category
        self.timeout = timeout
        self.max_redirects = max(0, int(max_redirects))
        self.host_min_interval = host_min_interval
        self.ssrf_guard = ssrf_guard
        self.limiter = limiter or get_host_limiter()

    async def _get_feed(self, client: httpx.AsyncClient) -> httpx.Response:
        """GET the feed, following redirects by hand so every hop is revalidated.

        httpx's own redirect support would fetch the ``Location`` target before this
        application sees it, which turns a public feed URL into an SSRF pivot. Here
        each hop goes through ``ensure_public_http_url`` (when the guard is on) and
        through the shared per-host limiter, and the chain is capped.
        """
        url = self.url
        for _ in range(self.max_redirects + 1):
            if self.ssrf_guard:
                await ensure_public_http_url(url)
            host = (urlparse(url).hostname or "").lower()
            await self.limiter.acquire(host, self.host_min_interval)
            response = await client.get(
                url,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=False,
            )
            if response.status_code not in REDIRECT_STATUSES:
                response.raise_for_status()
                return response
            location = response.headers.get("location", "").strip()
            await response.aclose()
            if not location:
                raise UnsafeURL(f"redirect without Location from {url}")
            url = urljoin(url, location)
        raise UnsafeURL(f"too many redirects (max {self.max_redirects}) from {self.url}")

    async def fetch(self) -> list[Article]:
        async with source_client(timeout=self.timeout, follow_redirects=False) as client:
            response = await self._get_feed(client)

        import feedparser

        feed = feedparser.parse(response.text)
        host = registrable_domain_from_url(self.url)
        articles: list[Article] = []
        for entry in feed.entries:
            title = str(entry.get("title") or "").strip()
            url = str(entry.get("link") or self.url).strip()
            if not title or not url:
                continue
            raw_id = str(entry.get("id") or url)
            article_id = hashlib.sha256(f"{self.source_id}:{raw_id}".encode()).hexdigest()[:20]
            content = str(entry.get("summary") or entry.get("description") or "")
            articles.append(
                Article(
                    id=article_id,
                    title=title,
                    url=url,
                    source_id=self.source_id,
                    source_name=self.source_name,
                    publisher_domain=registrable_domain_from_url(url) or host,
                    content=content[:12000],
                    author=entry.get("author"),
                    published_at=_parse_date(entry),
                    category=self.category,
                    metadata={"feed_url": self.url},
                )
            )
        return articles
