import hashlib
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from app.models import Article
from app.sources.base import BaseSource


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
    ) -> None:
        self.source_id = source_id
        self.source_name = source_name
        self.url = url
        self.category = category
        self.timeout = timeout

    async def fetch(self) -> list[Article]:
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            response = await client.get(
                self.url,
                headers={"User-Agent": "AI-Intelligence-Radar/0.1 (+RSS reader)"},
            )
            response.raise_for_status()

        import feedparser

        feed = feedparser.parse(response.text)
        host = (urlparse(self.url).hostname or "").lower().removeprefix("www.")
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
                    publisher_domain=(urlparse(url).hostname or host).lower().removeprefix("www."),
                    content=content[:12000],
                    author=entry.get("author"),
                    published_at=_parse_date(entry),
                    category=self.category,
                    metadata={"feed_url": self.url},
                )
            )
        return articles
