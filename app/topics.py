"""Read-only topic research over a fixed, rolling publication window."""

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html import unescape
from math import log1p
from time import monotonic
from typing import Literal

from app.config import get_settings
from app.evidence import classify_article, is_trusted, load_evidence_policy
from app.graph.nodes import _merge_groups, normalize_url
from app.models import Article
from app.sources.github import GitHubSource
from app.sources.hackernews import HackerNewsSource
from app.storage.database import Database

log = logging.getLogger(__name__)
TopicId = Literal["openclaw", "codex", "claude-code"]
WINDOW_DAYS = 30
HN_LIMIT = 25
SECTION_LIMIT = 10


@dataclass(frozen=True)
class Topic:
    name: str
    repo: str
    aliases: str
    queries: tuple[str, ...]


TOPICS: dict[TopicId, Topic] = {
    "openclaw": Topic(
        "OpenClaw", "openclaw/openclaw", r"\bopen[\s-]?claw\b",
        ("OpenClaw", "openclaw/openclaw"),
    ),
    "codex": Topic("Codex", "openai/codex", r"\bcodex\b", ("OpenAI Codex", "Codex CLI")),
    "claude-code": Topic(
        "Claude Code", "anthropics/claude-code", r"\bclaude[\s-]?code\b",
        ("Claude Code", "Anthropic Claude Code"),
    ),
}


def topic_options() -> list[dict]:
    return [{"id": key, "name": topic.name, "repo": topic.repo} for key, topic in TOPICS.items()]


def _matches(article: Article, topic: Topic) -> bool:
    headline = f"{article.title} {article.title_zh} {article.url}"
    return (
        str(article.metadata.get("repo", "")).lower() == topic.repo
        or bool(re.search(topic.aliases, headline, re.IGNORECASE | re.ASCII))
    )


def _url_key(url: str) -> str:
    try:
        return normalize_url(url).split("://", 1)[1]
    except ValueError:
        return ""


def _discussion_score(article: Article, end: datetime) -> float:
    def count(key: str) -> int:
        value = article.metadata.get(key)
        return max(0, value) if isinstance(value, int) else 0

    age_days = (end - article.published_at).total_seconds() / 86400
    return log1p(count("points")) + 1.5 * log1p(count("num_comments")) + 2 * (1 - age_days / WINDOW_DAYS)


def _release_excerpt(article: Article) -> str:
    for line in article.content.splitlines():
        if line.lstrip().startswith(("- ", "* ")):
            text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line.strip()[2:])
            return text.replace("**", "").replace("`", "")[:220]
    return ""


def _quoted_passages(article: Article) -> set[tuple[str, ...]]:
    """Long verbatim passages catch reposts with different HN titles or intros."""
    if not article.metadata.get("hn_object_id"):
        return set()
    text = unescape(re.sub(r"<[^>]*>", " ", article.content))
    words = re.findall(r"\w+", text.casefold())[:400]
    size = 12
    return set(zip(*(words[offset:] for offset in range(size)))) if len(words) >= 75 else set()


def _deduplicated(
    articles: list[Article], end: datetime,
) -> tuple[list[dict], list[dict], int]:
    def priority(article: Article) -> tuple:
        official = article.source_id.startswith("github:")
        trusted = is_trusted(article.evidence_tier)
        return (
            -int(trusted), -int(official),
            -(_discussion_score(article, end) if not trusted else 0),
            -article.published_at.timestamp(), article.id,
        )

    # Start with the preferred representative. Shared IDs/URLs attach evidence
    # to it, including HN threads that link directly to a release.
    ordered = sorted(articles, key=priority)
    pairs: list[tuple[int, int]] = []
    by_key: dict[tuple[str, str], int] = {}
    passages: list[tuple[int, set[tuple[str, ...]]]] = []
    for index, article in enumerate(ordered):
        keys = [("id", article.id)]
        url_key = _url_key(article.url)
        if url_key:
            keys.append(("url", url_key))
        if not is_trusted(article.evidence_tier):
            title_key = re.sub(r"[^\w]+", " ", article.title.casefold()).strip()
            if title_key:
                keys.append(("discussion", title_key))
        for key in keys:
            previous = by_key.setdefault(key, index)
            if previous != index:
                pairs.append((previous, index))
        quoted = _quoted_passages(article)
        if quoted:
            for previous, other in passages:
                if len(quoted & other) >= 0.8 * min(len(quoted), len(other)):
                    pairs.append((previous, index))
            passages.append((index, quoted))

    verified, discussion = [], []
    groups = _merge_groups([[article] for article in ordered], pairs)
    for group in groups:
        article = group[0]
        official = article.source_id.startswith("github:")
        threads = list(dict.fromkeys(
            item.metadata["hn_url"] for item in group if item.metadata.get("hn_url")
        ))
        record = {
            "id": article.id, "title": article.title_zh or article.title, "url": article.url,
            "source": article.source_name, "published_at": article.published_at,
            "evidence_tier": article.evidence_tier, "kind": "release" if official else "article",
            "summary": _release_excerpt(article) if official else article.summary[:220],
            "threads": threads[:3], "comments": article.metadata.get("num_comments"),
        }
        (verified if is_trusted(article.evidence_tier) else discussion).append(record)
    # Use publication time across official updates, including local corroboration.
    verified.sort(key=lambda record: record["published_at"], reverse=True)
    return verified[:SECTION_LIMIT], discussion[:SECTION_LIMIT], len(articles) - len(groups)


def _load_local(database: Database, topic: Topic, start: datetime, end: datetime) -> list[Article]:
    return [
        item for payload in database.articles_published_between(start.isoformat(), end.isoformat())
        if _matches(item := Article.model_validate(payload), topic)
        and not (item.source_id.startswith("github:") and item.metadata.get("prerelease"))
    ]


async def research_topic(database: Database, topic_id: TopicId, *, now: datetime | None = None) -> dict:
    topic = TOPICS[topic_id]
    end = now or datetime.now(UTC)
    start = end - timedelta(days=WINDOW_DAYS)
    settings = get_settings()
    github = GitHubSource(topic.repo, timeout=8, token=settings.github_token)
    hn = [HackerNewsSource(query, max_results=HN_LIMIT, timeout=8) for query in topic.queries]
    results = await asyncio.gather(
        asyncio.to_thread(_load_local, database, topic, start, end),
        github.fetch_stable_window(start, end),
        *(source.fetch(window=(start, end)) for source in hn),
        return_exceptions=True,
    )

    candidates: list[Article] = []
    coverage = []
    policy = load_evidence_policy()
    groups = {"local": results[:1], "github": results[1:2], "hn": results[2:]}
    for source, outcomes in groups.items():
        found = []
        failures = 0
        limited = False
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                log.warning("Topic %s source %s failed: %s", topic_id, source, type(outcome).__name__)
                failures += 1
                continue
            if source == "github":
                items, limited = outcome
            else:
                items = outcome
                limited |= source == "hn" and len(items) >= HN_LIMIT
            for article in items:
                if not article.published_at or not start <= article.published_at < end:
                    continue
                if source == "hn" and not _matches(article, topic):
                    continue
                tier = classify_article(article, policy).tier
                if source == "github":
                    # Exact upstream repository queried by the operator-managed preset.
                    tier = "primary"
                elif article.source_id.startswith("hackernews:"):
                    # The timestamp and text belong to the submission. Linking to
                    # an official site does not verify when the original was published.
                    tier = "aggregator" if tier == "aggregator" else "social"
                article.evidence_tier = tier
                found.append(article)
        candidates.extend(found)
        if failures == len(outcomes):
            status = "error"
        elif failures or limited:
            status = "partial"
        else:
            status = "ok" if found else "empty"
        coverage.append({"source": source, "status": status, "count": len({item.id for item in found})})

    verified, discussion, duplicates = _deduplicated(candidates, end)
    return {
        "topic": topic_id, "name": topic.name, "start": start, "end": end,
        "verified": verified, "discussion": discussion, "coverage": coverage,
        "duplicates_merged": duplicates,
    }


_cache: dict[tuple[str, TopicId], tuple[float, dict]] = {}
_locks = {topic_id: asyncio.Lock() for topic_id in TOPICS}


async def cached_topic(database: Database, topic_id: TopicId) -> dict:
    key = (get_settings().database_url, topic_id)
    async with _locks[topic_id]:
        cached = _cache.get(key)
        if cached and cached[0] > monotonic():
            return cached[1]
        result = await research_topic(database, topic_id)
        ttl = 60 if any(row["status"] == "error" for row in result["coverage"]) else 600
        _cache[key] = (monotonic() + ttl, result)
        return result
