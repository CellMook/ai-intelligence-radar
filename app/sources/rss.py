import hashlib
import html
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin, urlparse

import feedparser
import httpx

from app.domains import registrable_domain_from_url
from app.models import Article
from app.security import UnsafeURL, ensure_public_http_url
from app.sources.base import BaseSource
from app.sources.client import fetch_proxy_configured, source_client
from app.sources.limiter import HostRateLimiter, get_host_limiter

REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
USER_AGENT = "AI-Intelligence-Radar/0.1 (+RSS reader)"


class FeedUnavailable(RuntimeError):
    """Every URL configured for one RSS source (primary + fallback_urls) failed."""


class InvalidFeed(ValueError):
    """An HTTP response did not contain a usable RSS or Atom document."""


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


_TAG_RE = re.compile(r"<[^>]+>")


def _entry_title(entry: Any) -> str:
    """Title for a feed entry, derived from its body when the feed carries none.

    Microblog feeds (Mastodon hashtag timelines and the like) publish untitled
    items where the whole message is the body; requiring a title silently dropped
    such a whole source. So the body, tags stripped and whitespace collapsed,
    becomes the title (capped, and the full text still goes into ``content``).
    """
    title = str(entry.get("title") or "").strip()
    if title:
        return title
    body = str(entry.get("summary") or entry.get("description") or "")
    return re.sub(r"\s+", " ", html.unescape(_TAG_RE.sub(" ", body))).strip()[:200]


def _newest_entries(entries: list[Any], limit: int) -> list[Any]:
    """Keep the newest ``limit`` entries, by parsed date, newest first.

    Aggregator feeds are cumulative documents: the AINews digest ships 700+ daily
    issues, oldest-last. Taking the first N of that would silently pick the oldest
    entries, so the cap sorts first. Python's sort is stable, so entries without a
    usable date keep their feed order behind the dated ones.
    """
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    ordered = sorted(enumerate(entries), key=lambda pair: _parse_date(pair[1]) or epoch, reverse=True)
    return [entry for _, entry in ordered[:limit]]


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
        fallback_urls: Sequence[str] | None = None,
        redirect_override: str | None = None,
        max_items: int | None = None,
        retry_rounds: int = 1,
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
        self.fallback_urls: list[str] = list(dict.fromkeys(u.strip() for u in fallback_urls or [] if u.strip()))
        # Address learned from a previous run's successful redirect (feed_overrides
        # table); tried before the configured URL while the primary keeps redirecting.
        self.redirect_override = redirect_override
        # What the last successful fetch actually read from, for the collect node
        # to learn (or forget) redirects. Only set once a fetch succeeds.
        self.last_used_url: str | None = None
        self.last_final_url: str | None = None
        # Cap for aggregator feeds that ship years of history in one document (the
        # AINews digest RSS carries 700+ daily issues). None means "take everything".
        self.max_items = max_items if max_items and max_items > 0 else None
        # Some public microblog mirrors intermittently return a 404 before their
        # upstream cache is warm. X sources opt into a second full candidate pass;
        # ordinary feeds keep the original one-pass behaviour.
        self.retry_rounds = max(1, int(retry_rounds))

    def _candidate_urls(self) -> list[str]:
        """Learned redirect target first, then primary, then fallbacks; deduplicated."""
        front = [self.redirect_override] if self.redirect_override else []
        return list(dict.fromkeys([*front, self.url, *self.fallback_urls]))

    async def _fetch_first_available(self, client: httpx.AsyncClient) -> Any:
        """Try each configured URL in order; use the first that answers.

        With only the primary URL configured the exception propagates untouched,
        exactly as before. Fallbacks only change behaviour once they exist: an
        unreachable (or unsafe) URL becomes a per-candidate failure that moves on
        to the next URL, and only an all-URL failure is reported upstream.
        """
        candidates = self._candidate_urls()
        failures: list[str] = []
        last_error: Exception | None = None
        for _ in range(self.retry_rounds):
            for candidate in candidates:
                try:
                    response, final_url = await self._get_feed(client, candidate)
                    feed = feedparser.parse(response.content)
                    if not feed.version or (feed.bozo and not feed.entries):
                        raise InvalidFeed("expected an RSS or Atom document")
                except (httpx.HTTPError, UnsafeURL, InvalidFeed) as exc:
                    last_error = exc
                    failures.append(f"{candidate} [{type(exc).__name__}]")
                    continue
                self.last_used_url, self.last_final_url = candidate, final_url
                return feed
        if len(candidates) == 1 and last_error is not None:
            raise last_error
        raise FeedUnavailable(f"all feed URLs failed for {self.source_id}: {'; '.join(failures)}")

    async def _get_feed(self, client: httpx.AsyncClient, url: str) -> tuple[httpx.Response, str]:
        """GET one feed URL, following redirects by hand so every hop is revalidated.

        Returns the final response plus the URL it was actually fetched from, so
        the caller can learn where a feed really lives. httpx's own redirect
        support would fetch the ``Location`` target before this application sees
        it, which turns a public feed URL into an SSRF pivot. Here each hop goes
        through ``ensure_public_http_url`` (when the guard is on) and through the
        shared per-host limiter, and the chain is capped.
        """
        start_url = url
        for _ in range(self.max_redirects + 1):
            if self.ssrf_guard:
                # With a proxy the exit resolves the name; only literal IP hosts stay checked locally.
                await ensure_public_http_url(url, resolve_dns=not fetch_proxy_configured())
            host = (urlparse(url).hostname or "").lower()
            await self.limiter.acquire(host, self.host_min_interval)
            response = await client.get(
                url,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=False,
            )
            if response.status_code not in REDIRECT_STATUSES:
                response.raise_for_status()
                return response, url
            location = response.headers.get("location", "").strip()
            await response.aclose()
            if not location:
                raise UnsafeURL(f"redirect without Location from {url}")
            url = urljoin(url, location)
        raise UnsafeURL(f"too many redirects (max {self.max_redirects}) from {start_url}")

    async def fetch(self) -> list[Article]:
        async with source_client(timeout=self.timeout, follow_redirects=False) as client:
            feed = await self._fetch_first_available(client)
        host = registrable_domain_from_url(self.url)
        entries = list(feed.entries)
        if self.max_items and len(entries) > self.max_items:
            entries = _newest_entries(entries, self.max_items)
        articles: list[Article] = []
        for entry in entries:
            title = _entry_title(entry)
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
