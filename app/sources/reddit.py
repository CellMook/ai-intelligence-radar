import asyncio
import hashlib
import re
import time
from datetime import UTC, datetime
from typing import Any

from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client

SUBREDDIT_RE = re.compile(r"^[A-Za-z0-9_]{2,30}$")
SORTS = {"hot", "new", "top"}
USER_AGENT = "AI-Intelligence-Radar/0.1 (self-hosted intelligence digest)"
OAUTH_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
OAUTH_API_ROOT = "https://oauth.reddit.com"


class RedditAuthError(RuntimeError):
    """Reddit OAuth failed before a listing could be requested."""


def parse_reddit_listing(
    payload: Any,
    subreddit: str,
    source_id: str | None = None,
) -> list[Article]:
    children = ((payload or {}).get("data") or {}).get("children") or []
    article_source_id = source_id or f"reddit:{subreddit}"
    articles: list[Article] = []
    for child in children:
        post = (child or {}).get("data") or {}
        post_id = str(post.get("id") or "").strip()
        post_name = str(post.get("name") or "").strip()
        if not post_id and post_name.startswith("t3_"):
            post_id = post_name[3:]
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
                # Reddit's RSS feed exposed t3_<id> as the raw entry id. Keep the
                # same source-id/raw-id hash so switching from RSS to OAuth does
                # not duplicate posts already stored by earlier production runs.
                id=hashlib.sha256(
                    f"{article_source_id}:{post_name or f't3_{post_id}'}".encode()
                ).hexdigest()[:20],
                title=title,
                url=url,
                source_id=article_source_id,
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
    """Fetch one subreddit through app-only OAuth, or the public JSON fallback.

    Reddit's public endpoint blocks many datacenter IPs. Operators that set both
    ``REDDIT_CLIENT_ID`` and ``REDDIT_CLIENT_SECRET`` use the official
    client-credentials flow instead. The fallback preserves backwards
    compatibility for local installs that have not created a Reddit app.
    """

    source_type = "reddit"

    def __init__(
        self,
        subreddit: str,
        sort: str = "hot",
        limit: int = 15,
        timeout: float = 20.0,
        client_id: str = "",
        client_secret: str = "",
        user_agent: str = USER_AGENT,
        source_id: str | None = None,
    ) -> None:
        if not SUBREDDIT_RE.match(subreddit):
            raise ValueError(f"invalid subreddit name: {subreddit!r}")
        if sort not in SORTS:
            raise ValueError(f"unsupported reddit sort: {sort!r} (use hot/new/top)")
        client_id = client_id.strip()
        client_secret = client_secret.strip()
        if bool(client_id) != bool(client_secret):
            raise ValueError("Reddit OAuth requires both client ID and client secret")
        self.subreddit = subreddit
        self.sort = sort
        self.limit = max(1, min(50, limit))
        self.timeout = timeout
        self.client_id = client_id
        self.client_secret = client_secret
        self.user_agent = user_agent.strip() or USER_AGENT
        self.source_id = source_id or f"reddit:{subreddit}"
        self.source_name = f"Reddit · r/{subreddit}"
        self._access_token = ""
        self._access_token_expires_at = 0.0
        self._token_lock = asyncio.Lock()

    async def _get_access_token(self, client: Any) -> str:
        now = time.monotonic()
        if self._access_token and now < self._access_token_expires_at:
            return self._access_token
        async with self._token_lock:
            now = time.monotonic()
            if self._access_token and now < self._access_token_expires_at:
                return self._access_token
            response = await client.post(
                OAUTH_TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret),
                headers={"User-Agent": self.user_agent},
            )
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError as exc:
                raise RedditAuthError("Reddit OAuth returned a non-JSON response") from exc
            token = str(payload.get("access_token") or "").strip()
            if not token:
                raise RedditAuthError("Reddit OAuth response did not contain access_token")
            try:
                expires_in = float(payload.get("expires_in") or 3600)
            except (TypeError, ValueError):
                expires_in = 3600.0
            self._access_token = token
            self._access_token_expires_at = now + max(1.0, expires_in - 60.0)
            return token

    async def _fetch_oauth_listing(self, client: Any) -> Any:
        url = f"{OAUTH_API_ROOT}/r/{self.subreddit}/{self.sort}"
        params = {"limit": self.limit, "raw_json": 1}
        for attempt in range(2):
            token = await self._get_access_token(client)
            response = await client.get(
                url,
                params=params,
                headers={
                    "Authorization": f"Bearer {token}",
                    "User-Agent": self.user_agent,
                },
            )
            if response.status_code == 401 and attempt == 0:
                self._access_token = ""
                self._access_token_expires_at = 0.0
                continue
            response.raise_for_status()
            return response.json()
        raise RedditAuthError("Reddit OAuth listing failed after token refresh")

    async def _fetch_public_listing(self, client: Any) -> Any:
        url = f"https://www.reddit.com/r/{self.subreddit}/{self.sort}.json"
        response = await client.get(
            url,
            params={"limit": self.limit, "raw_json": 1},
            headers={"User-Agent": self.user_agent},
        )
        response.raise_for_status()
        return response.json()

    async def fetch(self) -> list[Article]:
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            if self.client_id:
                payload = await self._fetch_oauth_listing(client)
            else:
                payload = await self._fetch_public_listing(client)
        return parse_reddit_listing(payload, self.subreddit, self.source_id)
