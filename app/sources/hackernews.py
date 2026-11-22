import hashlib
from datetime import UTC, datetime
from typing import Any

from app.domains import registrable_domain_from_url
from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client


class HackerNewsSource(BaseSource):
    source_type = "hackernews"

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

    async def fetch(
        self, *, window: tuple[datetime, datetime] | None = None,
    ) -> list[Article]:
        path = "search" if window else "search_by_date"
        endpoint = f"https://hn.algolia.com/api/v1/{path}"
        params = {"query": self.query, "tags": "story", "hitsPerPage": self.max_results}
        if window:
            start, end = window
            params["numericFilters"] = f"created_at_i>={int(start.timestamp())},created_at_i<={int(end.timestamp())}"
        async with source_client(timeout=self.timeout) as client:
            response = await client.get(endpoint, params=params)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
            raise TypeError("unexpected Hacker News search payload")

        articles: list[Article] = []
        for hit in payload.get("hits", []):
            title = str(hit.get("title") or "").strip()
            story_url = str(hit.get("url") or "").strip()
            object_id = str(hit.get("objectID") or "")
            if not title or not object_id:
                continue
            url = story_url or f"https://news.ycombinator.com/item?id={object_id}"
            host = registrable_domain_from_url(url) or "ycombinator.com"
            created = hit.get("created_at")
            try:
                published_at = datetime.fromisoformat(str(created))
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=UTC)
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
