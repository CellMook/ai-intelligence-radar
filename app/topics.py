"""Topic research over a rolling publication window and saved custom-topic snapshots."""

import asyncio
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html import unescape
from math import log1p
from time import monotonic
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.config import get_settings
from app.evidence import classify_article, is_trusted, load_evidence_policy
from app.graph.nodes import _merge_groups, normalize_url
from app.models import Article
from app.sources.github import REPO_RE, GitHubSource
from app.sources.hackernews import HackerNewsSource
from app.storage.database import Database

log = logging.getLogger(__name__)
WINDOW_DAYS = 30
HN_LIMIT = 25
SECTION_LIMIT = 10
TopicText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class TopicInput(BaseModel):
    name: TopicText
    repo: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=230)]
    keywords: list[TopicText] = Field(min_length=1, max_length=4)

    @field_validator("repo")
    @classmethod
    def validate_repo(cls, value: str) -> str:
        repo = value.removeprefix("https://github.com/").removesuffix("/")
        if not REPO_RE.fullmatch(repo) or any(part in {".", ".."} for part in repo.split("/")):
            raise ValueError("GitHub 仓库请填写 owner/repo 或仓库首页链接")
        return repo.lower()

    @field_validator("keywords")
    @classmethod
    def unique_keywords(cls, values: list[str]) -> list[str]:
        unique = {}
        for value in values:
            unique.setdefault(value.casefold(), value)
        return list(unique.values())


@dataclass(frozen=True)
class Topic:
    name: str
    repo: str
    aliases: str
    queries: tuple[str, ...]
    revision: str = ""


TOPICS: dict[str, Topic] = {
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


def custom_topic_option(row: dict) -> dict:
    return {
        "id": row["id"], "name": row["name"], "repo": row["repo"],
        "keywords": json.loads(row["keywords"]), "preset": False,
    }


def topic_options(database: Database) -> list[dict]:
    presets = [
        {"id": key, "name": topic.name, "repo": topic.repo, "keywords": topic.queries, "preset": True}
        for key, topic in TOPICS.items()
    ]
    return presets + [custom_topic_option(row) for row in database.list_custom_topics()]


def _get_topic(database: Database, topic_id: str) -> Topic | None:
    if topic_id in TOPICS:
        return TOPICS[topic_id]
    row = database.get_custom_topic(topic_id)
    if row is None:
        return None
    keywords = tuple(json.loads(row["keywords"]))
    aliases = []
    for keyword in keywords:
        escaped = re.escape(keyword)
        # ASCII word boundaries protect names like "Go" without breaking matches
        # embedded in Chinese text or punctuation-led keywords like ".NET".
        start = r"\b" if re.match(r"\w", keyword, re.ASCII) else ""
        end = r"\b" if re.search(r"\w$", keyword, re.ASCII) else ""
        aliases.append(f"{start}{escaped}{end}")
    return Topic(row["name"], row["repo"], "|".join(aliases), keywords, row["revision"])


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


async def research_topic(
    database: Database, topic_id: str, *, topic: Topic | None = None, now: datetime | None = None,
) -> dict:
    topic = topic or TOPICS[topic_id]
    end = now or datetime.now(UTC)
    start = end - timedelta(days=WINDOW_DAYS)
    settings = get_settings()
    github = GitHubSource(topic.repo, timeout=8, token=settings.github_token)
    hn = [HackerNewsSource(query, max_results=HN_LIMIT, timeout=8) for query in topic.queries]
    results = await asyncio.gather(
        asyncio.to_thread(_load_local, database, topic, start, end),
        github.fetch_stable_window(start, end, public_only=bool(topic.revision)),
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
                    # Direct release from the configured upstream repository.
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


_cache: OrderedDict[tuple[str, str, str], tuple[float, dict]] = OrderedDict()
_locks = tuple(asyncio.Lock() for _ in range(32))


async def cached_topic(database: Database, topic_id: str, *, trigger: str | None = None) -> dict | None:
    topic = await asyncio.to_thread(_get_topic, database, topic_id)
    if topic is None:
        return None
    key = (str(database.path.resolve()), topic_id, topic.revision)
    async with _locks[hash(key) % len(_locks)]:
        if topic.revision and trigger is None:
            saved = await asyncio.to_thread(database.get_custom_topic_report, topic_id, topic.revision)
            if saved is not None:
                return saved
        cached = _cache.get(key)
        if trigger is None and cached and cached[0] > monotonic():
            _cache.move_to_end(key)
            return cached[1]
        started = datetime.now(UTC)
        result = await research_topic(database, topic_id, topic=topic, now=started)
        attempted = datetime.now(UTC).isoformat(timespec="microseconds")
        upstream_ok = any(
            row["source"] in ("github", "hn") and row["status"] != "error" for row in result["coverage"]
        )
        result.update(
            attempted_at=attempted, updated_at=attempted if upstream_ok else None,
            trigger=trigger or "initial",
        )
        if topic.revision:
            return await asyncio.to_thread(
                database.save_custom_topic_report, topic_id, topic.revision,
                started.isoformat(timespec="microseconds"), result,
            )
        ttl = 60 if any(row["status"] == "error" for row in result["coverage"]) else 600
        _cache[key] = (monotonic() + ttl, result)
        _cache.move_to_end(key)
        if len(_cache) > 64:
            _cache.popitem(last=False)
        return result


async def refresh_custom_topics(database: Database) -> None:
    """Run from the existing CLI timer, independently of the model approval gate."""
    for row in await asyncio.to_thread(database.list_custom_topics):
        try:
            await cached_topic(database, row["id"], trigger="scheduled")
        except Exception:
            log.exception("Scheduled topic refresh failed for %s", row["id"])
