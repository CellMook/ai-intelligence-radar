import hashlib
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx

from app.models import Article
from app.sources.base import BaseSource


class HackerNewsSource(BaseSource):
    def __init__(
        self,
        query: str,
        max_results: int = 20,
        timeout: float = 20.0,
    ) -> None:
        self.query = query
        self.max_results = max_results
        self.timeout = timeout
        self.source_id = f"hackernews:{query.lower().replace(' ', '-') }"
        self.source_name = f"Hacker News · {query}"

    async def fetch(self) -> list[Article]:
        endpoint = "https://hn.algolia.com/api/v1/search_by_date"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                endpoint,
                params={"query": self.query, "tags": "story", "hitsPerPage": self.max_results},
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()

        articles: list[Article] = []
        for hit in payload.get("hits", []):
            title = str(hit.get("title") or "").strip()
            story_url = str(hit.get("url") or "").strip()
            object_id = str(hit.get("objectID") or "")
            if not title or not object_id:
                continue
            url = story_url or f"https://news.ycombinator.com/item?id={object_id}"
            host = (urlparse(url).hostname or "news.ycombinator.com").lower().removeprefix("www.")
            created = hit.get("created_at")
            try:
                published_at = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                published_at = None
            article_id = hashlib.sha256(f"hn:{object_id}".encode()).hexdigest()[:20]
            articles.append(
                Article(
                    id=article_id,
                    title=title,
                    url=url,
                    source_id=self.source_id,
                    source_name=self.source_name,
                    publisher_domain=host,
                    content=str(hit.get("story_text") or "")[:12000],
                    author=hit.get("author"),
                    published_at=published_at,
                    category="community",
                    metadata={
                        "hn_object_id": object_id,
                        "points": hit.get("points"),
                        "num_comments": hit.get("num_comments"),
                        "hn_url": f"https://news.ycombinator.com/item?id={object_id}",
                    },
                )
            )
        return articles
