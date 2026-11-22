import hashlib
import re
from datetime import UTC, datetime
from typing import Any

import httpx

from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client

REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}/[A-Za-z0-9._-]{1,100}$")


def parse_releases(payload: list[dict[str, Any]], repo: str) -> list[Article]:
    articles: list[Article] = []
    for release in payload:
        if not isinstance(release, dict) or release.get("draft"):
            continue
        tag = str(release.get("tag_name") or "").strip()
        release_id = release.get("id")
        if not tag or release_id is None:
            continue
        title = str(release.get("name") or "").strip() or f"{repo} {tag}"
        project = repo.rsplit("/", 1)[-1]
        action = "预发布" if release.get("prerelease") else "发布"
        html_url = str(release.get("html_url") or "").strip() or f"https://github.com/{repo}/releases/tag/{tag}"
        published_at = None
        published_raw = release.get("published_at")
        if published_raw:
            try:
                published_at = datetime.fromisoformat(str(published_raw))
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=UTC)
            except ValueError:
                published_at = None
        articles.append(
            Article(
                id=hashlib.sha256(f"ghrelease:{repo}:{release_id}".encode()).hexdigest()[:20],
                title=title,
                title_zh=title if re.search(r"[\u3400-\u9fff]", title) else f"{project} {action} {tag}",
                url=html_url,
                source_id=f"github:{repo}",
                source_name=f"GitHub · {repo}",
                publisher_domain="github.com",
                content=str(release.get("body") or "")[:12000],
                author=str((release.get("author") or {}).get("login") or "") or None,
                published_at=published_at,
                category="developer_tools",
                metadata={"repo": repo, "tag": tag, "prerelease": bool(release.get("prerelease"))},
            )
        )
    return articles


class GitHubSource(BaseSource):
    """Fetches releases of watched repositories via the GitHub REST API.

    Unauthenticated rate limit is 60 requests/hour per IP; set GITHUB_TOKEN
    to raise it to 5000/hour when many repos are watched.
    """

    source_type = "github"

    def __init__(self, repo: str, max_releases: int = 3, timeout: float = 20.0, token: str = "") -> None:
        if not REPO_RE.match(repo):
            raise ValueError(f"invalid GitHub repo (expected owner/name): {repo!r}")
        self.repo = repo
        self.max_releases = max(1, min(30, max_releases))
        self.timeout = timeout
        self.token = token
        self.source_id = f"github:{repo}"
        self.source_name = f"GitHub · {repo}"

    async def fetch(self) -> list[Article]:
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            articles, _ = await self._page(client, self.max_releases)
        return articles

    async def _page(
        self, client: httpx.AsyncClient, size: int, page: int | None = None,
    ) -> tuple[list[Article], bool]:
        params = {"per_page": size}
        if page is not None:
            params["page"] = page
        response = await client.get(
            f"https://api.github.com/repos/{self.repo}/releases", headers=self._headers(), params=params,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"unexpected GitHub releases payload for {self.repo}")  # noqa: TRY004 - surfaced as source isolation error
        return parse_releases(payload, self.repo), "next" in response.links

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "AI-Intelligence-Radar/0.1"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def _public_repo_id(self, client: httpx.AsyncClient) -> int:
        response = await client.get(f"https://api.github.com/repos/{self.repo}", headers=self._headers())
        response.raise_for_status()
        data = response.json()
        if (
            not isinstance(data, dict) or data.get("private") is not False
            or data.get("visibility") != "public" or not isinstance(data.get("id"), int)
        ):
            raise PermissionError("Custom topics require a public GitHub repository")
        return data["id"]

    async def fetch_stable_window(
        self, start: datetime, end: datetime, *, max_pages: int = 5, public_only: bool = False,
    ) -> tuple[list[Article], bool]:
        """Read bounded pages, including pages dominated by prereleases."""
        stable: list[Article] = []
        partial = True
        verify_public = public_only and bool(self.token)
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            repo_id = await self._public_repo_id(client) if verify_public else None
            for page in range(1, max_pages + 1):
                try:
                    articles, has_next = await self._page(client, 30, page)
                except (httpx.HTTPError, ValueError):
                    if page == 1:
                        raise
                    break
                stable.extend(
                    article for article in articles
                    if article.published_at and start <= article.published_at < end
                    and not article.metadata["prerelease"]
                )
                if not has_next or (
                    articles and all(item.published_at and item.published_at < start for item in articles)
                ):
                    partial = False
                    break
            # Authenticated reads can access private repositories. Keep the fetched
            # rows only if the same repository still reports public visibility.
            if verify_public and await self._public_repo_id(client) != repo_id:
                raise PermissionError("GitHub repository identity changed during the query")
        return stable, partial
