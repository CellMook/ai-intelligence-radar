"""Build a bounded, evidence-labelled homepage snapshot after collection."""

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from app.domains import registrable_domain_from_url
from app.evidence import EvidencePolicy, classify_article, load_evidence_policy
from app.models import Article
from app.publishers import PublisherMap, load_publishers
from app.sources.hackernews import HackerNewsSource
from app.storage.database import Database
from app.urls import normalize_url

log = logging.getLogger(__name__)
WINDOW = timedelta(hours=72)
MATCH_WINDOW = timedelta(hours=36)
LIMIT = 3
WORDS = re.compile(r"[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*|\d+(?:\.\d+)+", re.IGNORECASE)
VERSIONS = re.compile(r"\d+(?:\.\d+)+")
ACTIONS = {
    "return": re.compile(
        r"\b(?:reinstat\w*|reappoint\w*|return\w*|back as|back at|resumes?)\b|复任|复职|重返|回归",
        re.IGNORECASE,
    ),
    "departure": re.compile(
        r"\b(?:resign\w*|oust\w*|fir(?:ed|es|ing)|remov\w*|step\w* down|depart\w*|retir\w*)\b|辞职|卸任|离任|解职",
        re.IGNORECASE,
    ),
    "appointment": re.compile(
        r"\b(?:appoint\w*|names?|elect\w*|succeed\w*|succession|new (?:ceo|cto|cfo))\b|任命|接任|继任|出任",
        re.IGNORECASE,
    ),
}
PRICE_ACCESS = re.compile(
    r"\b(?:price cut|price increase|pricing chang\w*|ends? free access|opens? access|general availability)\b"
    r"|降价|涨价|定价调整|开放访问|停止免费", re.IGNORECASE,
)
STOP = {
    "a", "an", "and", "announced", "announcements", "announces", "are", "as", "at", "be", "board", "by",
    "ceo", "chief", "company", "coo", "cto", "cfo", "director", "directors", "for", "from", "has", "have",
    "helped", "how", "in", "its", "is", "new", "news", "of", "on", "or", "president", "that", "the", "their",
    "to", "was", "were", "what", "when", "who", "why", "will", "with", "launches", "released", "releases",
    "introduces", "introducing", "model", "access",
}


@dataclass
class Candidate:
    anchor: Article
    reason: str
    score: float
    points: int = 0
    comments: int = 0


def _number(value: Any) -> int:
    return max(0, value) if type(value) is int else 0


def _date(article: Article) -> datetime | None:
    stamp = article.published_at
    return stamp.replace(tzinfo=UTC) if stamp and stamp.tzinfo is None else stamp


def _action(title: str) -> str | None:
    return next((name for name, expression in ACTIONS.items() if expression.search(title)), None)


def _keywords(title: str) -> list[str]:
    return list(dict.fromkeys(
        word for word in WORDS.findall(title.lower())
        if len(word) > 1 and word not in STOP and not _action(word)
    ))


def _key(url: str) -> str:
    try:
        return normalize_url(url).split("://", 1)[1]
    except (TypeError, ValueError):
        return ""


def _matches(anchor: Article, material: Article, *, executive: bool = False) -> bool:
    first, second = _date(anchor), _date(material)
    if not first or not second or abs(first - second) > MATCH_WINDOW:
        return False
    link = _key(anchor.url)
    if link and link == _key(material.url):
        return True
    anchor_version = set(VERSIONS.findall(anchor.title))
    material_version = set(VERSIONS.findall(material.title))
    if anchor_version and material_version and anchor_version != material_version:
        return False
    action, other_action = _action(anchor.title), _action(material.title)
    if action and other_action and action != other_action:
        return False
    if anchor.event_id and anchor.event_id == material.event_id:
        return True
    words = set(_keywords(anchor.title))
    shared = words.intersection(_keywords(material.title))
    if executive:
        return bool(action) and action == other_action and len(shared) >= min(len(words), 3) and len(shared) >= 2
    return len(shared) >= 2 and len(shared) >= len(words) * 0.75


def _candidates(articles: list[Article], policy: EvidencePolicy) -> list[Candidate]:
    eligible = []
    for article in articles:
        if "high_engagement_hn" in article.reasons and article.source_id.startswith("hackernews:"):
            eligible.append(Candidate(
                article, "high_engagement_hn", 0.80,
                _number(article.metadata.get("points")), _number(article.metadata.get("num_comments")),
            ))
            continue
        if article.source_id.startswith("hackernews:") or classify_article(article, policy).tier != "primary":
            continue
        if "official_executive_change" in article.reasons:
            eligible.append(Candidate(article, "official_executive_change", 1.0))
        elif article.importance_score >= 0.85 and (
            article.category == "model_release" or PRICE_ACCESS.search(article.title)
        ):
            eligible.append(Candidate(article, "high_impact", 0.90))
    eligible.sort(key=lambda item: (item.score, item.points, item.comments, _date(item.anchor), item.anchor.id), reverse=True)
    selected: list[Candidate] = []
    for candidate in eligible:
        if any(_matches(
            kept.anchor, candidate.anchor, executive=kept.reason == "official_executive_change",
        ) for kept in selected):
            continue
        selected.append(candidate)
        if len(selected) == LIMIT:
            break
    return selected


def _sources(
    matches: list[Article], policy: EvidencePolicy, publishers: PublisherMap,
) -> dict[str, list[dict[str, Any]]]:
    sources: dict[str, list[dict[str, Any]]] = {"official": [], "reporting": [], "community": []}
    publication_keys: set[str] = set()
    owners: set[str] = set()
    texts: set[str] = set()
    discussions: dict[str, dict[str, Any]] = {}
    classified = [(article, classify_article(article, policy)) for article in matches]
    # Prefer directly collected reports to links discovered in a discussion.
    classified.sort(key=lambda item: (item[0].source_id.startswith("hackernews:"), item[1].tier != "primary"))
    for article, evidence in classified:
        hn = article.source_id.startswith("hackernews:")
        if hn or evidence.tier == "social":
            item_id = str(article.metadata.get("hn_object_id") or "")
            url = f"https://news.ycombinator.com/item?id={item_id}" if hn and item_id.isdecimal() else ""
            if not hn:
                url = article.url
            key = _key(url)
            if key:
                candidate = {
                    "url": url,
                    "name": "Hacker News" if hn else article.source_name,
                    "title": article.title,
                    "points": _number(article.metadata.get("points")) if hn else 0,
                    "comments": _number(article.metadata.get("num_comments")) if hn else 0,
                }
                previous = discussions.get(key, {"points": -1, "comments": -1})
                if (candidate["points"], candidate["comments"]) > (previous["points"], previous["comments"]):
                    discussions[key] = candidate
        key = _key(article.url)
        domain = registrable_domain_from_url(article.url)
        if hn:
            # The submission itself is community material. Its outbound URL can
            # link to a newsroom, even when the submitter added a comment.
            if policy.tier_for(domain) != "authoritative" or policy.is_farm(domain) or domain in policy.mirror_targets:
                continue
            kind = "reporting"
        else:
            if evidence.tier not in {"primary", "authoritative"} or {"mirror", "relayed_claim"}.intersection(evidence.flags):
                continue
            kind = "official" if evidence.tier == "primary" else "reporting"
        owner = publishers.owner_for(domain)
        # Identical headlines and verbatim bodies catch press release copies even
        # when the domains are registered to separate publishers.
        title = " ".join(WORDS.findall(article.title.lower()))
        body = " ".join(article.content.lower().split())[:2000] if not hn and len(article.content) >= 120 else ""
        if not key or not owner or key in publication_keys or owner in owners or title in texts or (body and body in texts):
            continue
        publication_keys.add(key)
        owners.add(owner)
        texts.add(title)
        if body:
            texts.add(body)
        sources[kind].append({
            "url": article.url, "name": domain if owner == domain else owner,
            "title": article.title, "via_hn": hn,
        })
    sources["community"] = sorted(discussions.values(), key=lambda item: (item["points"], item["comments"]), reverse=True)
    return {key: links[:LIMIT] for key, links in sources.items()}


async def _card(
    candidate: Candidate, articles: list[Article], until: datetime, policy: EvidencePolicy,
    publishers: PublisherMap, previous: dict[str, Any],
) -> dict[str, Any]:
    anchor = candidate.anchor
    published = _date(anchor)
    assert published is not None
    executive = candidate.reason == "official_executive_change"
    start = max(until - WINDOW, published - MATCH_WINDOW)
    end = min(until, published + MATCH_WINDOW)
    query = " ".join(_keywords(anchor.title)[:6])
    supplemental = []
    failed = False
    if query:
        try:
            async with asyncio.timeout(10):
                supplemental = await HackerNewsSource(query, max_results=25, timeout=8).fetch(window=(start, end))
        except (httpx.HTTPError, TimeoutError, TypeError, ValueError) as exc:
            log.warning("Breakout follow-up for %s failed: %s", anchor.id, type(exc).__name__)
            failed = True
    matches = [anchor, *(
        article for article in (*articles, *supplemental)
        if article is not anchor and _matches(anchor, article, executive=executive)
    )]
    sources = _sources(matches, policy, publishers)
    if failed:
        for kind, links in previous.get("sources", {}).items():
            if not sources.get(kind):
                sources[kind] = links
    official = sources["official"]
    direct_reporting = [link for link in sources["reporting"] if not link["via_hn"]]
    status = "official" if official else "reported" if direct_reporting else "unverified"
    return {
        "id": anchor.id,
        "event_id": anchor.event_id,
        "title": anchor.title_zh or anchor.title,
        "summary": anchor.summary if anchor.summary not in {anchor.title, anchor.title_zh} else "",
        "published_at": published.isoformat(),
        "reason": candidate.reason,
        "status": status,
        "points": max((link["points"] for link in sources["community"]), default=0),
        "sources": sources,
        "follow_up": "failed" if failed else "searched" if query else "local_only",
    }


async def refresh_breakouts(database: Database, started_at: str, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    recent = await asyncio.to_thread(
        database.articles_published_between, (now - WINDOW).isoformat(), now.isoformat(),
    )
    articles = [Article.model_validate(raw) for raw in recent]
    policy = load_evidence_policy()
    publishers = load_publishers()
    candidates = _candidates(articles, policy)
    snapshot = await asyncio.to_thread(database.get_breakouts)
    previous = {item["id"]: item for item in snapshot["items"]}
    items = await asyncio.gather(*(
        _card(candidate, articles, now, policy, publishers, previous.get(candidate.anchor.id, {}))
        for candidate in candidates
    ))
    updated_at = datetime.now(UTC).isoformat()
    await asyncio.to_thread(database.save_breakouts, started_at, updated_at, items)
    return {
        "items": len(items),
        "followups_searched": sum(item["follow_up"] == "searched" for item in items),
        "followups_failed": sum(item["follow_up"] == "failed" for item in items),
    }


def current_breakouts(database: Database, *, now: datetime | None = None) -> dict[str, Any]:
    cutoff = (now or datetime.now(UTC)) - WINDOW
    snapshot = database.get_breakouts()
    snapshot["items"] = [
        item for item in snapshot["items"] if datetime.fromisoformat(item["published_at"]) >= cutoff
    ][:LIMIT]
    return snapshot
