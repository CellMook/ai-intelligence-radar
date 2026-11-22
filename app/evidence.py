"""Deterministic evidence tiering: where a claim comes from, not what it says.

Why this exists
---------------
The pipeline used to rank events by an LLM score plus "independent domains". That
made a content farm's page, a Mastodon bot relaying it, and an official release
look alike: the model scored the *claim*, and the corroboration counter counted
*domains*, which mirrors and farms can multiply. The operator's complaint about a
"GLM 5.3 price cut" item was exactly this: a model-info site wrote a page, a
Mastodon account tooted it, the hashtag feed ingested the toot, and the item
entered the brief as if it were news.

This module adds the missing dimension. It classifies every article into one of
five tiers using only reproducible string evidence:

``primary``
    First-party release: vendor/lab/government/paper/official repository.
``authoritative``
    Edited publication with editorial responsibility (wire service, newspaper,
    professional tech media). A reprint is not authoritative; the original is.
``social``
    Microblog/forum/video/personal publishing: named, but not institutional
    evidence. Useful as a lead, never as proof.
``aggregator``
    Content farm, model-info/SEO site, newsletter digest: a second-hand summary
    or a page built to be indexed. Also the tier for a social post whose only
    substantive link points at a farm.
``unknown``
    Unlisted domain. Treated as unverifiable on purpose: the conservative default
    is what keeps a new, unvetted feed from silently entering the trusted list.

Decision order (all deterministic, no model call):

1. Domain whitelist from ``configs/publishers.yaml`` (``evidence:`` section).
2. Social-source detection for microblog adapters and Mastodon status URLs, which
   covers arbitrary instances without listing every one of them.
3. Outbound links in the body: a social/unknown item whose evidence link points at
   a farm is downgraded to ``aggregator``.
4. Relay markers ("来源称", "reportedly", ...) flag a claim as relayed. They never
   upgrade a tier; an unlisted domain carrying one becomes ``social`` rather than
   ``unknown`` because the text itself says it is second-hand.

The tier is stored on the article and event payloads, so it is visible in the
dashboard, usable as an API filter, and measurable in ``eval/labels.yaml``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from app.config import get_settings
from app.domains import registrable_domain, registrable_domain_from_url
from app.models import Article

TIERS = ("primary", "authoritative", "social", "aggregator", "unknown")
TIER_RANK = {tier: index for index, tier in enumerate(TIERS)}
TIER_LABELS = {
    "primary": "官方一手",
    "authoritative": "权威媒体",
    "social": "社交转述",
    "aggregator": "聚合/农场",
    "unknown": "未知出处",
}
TRUSTED_TIERS = frozenset({"primary", "authoritative"})

_HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_MASTODON_STATUS_RE = re.compile(r"/@[^/]+/\d+")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Evidence:
    """One article's provenance verdict plus the flags that explain it."""

    tier: str
    flags: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class EventEvidence:
    """Aggregate provenance for an event: best tier, trusted chains, flags."""

    tier: str
    verified_owners: tuple[str, ...]
    verified_domains: tuple[str, ...]
    flags: tuple[str, ...]


@dataclass(frozen=True)
class EvidencePolicy:
    """Domain -> tier map plus farm/mirror/relay markers, loaded from YAML."""

    by_domain: Mapping[str, str]
    farm_domains: frozenset[str]
    mirror_targets: Mapping[str, str]
    relay_markers: tuple[str, ...]

    def tier_for(self, domain: str) -> str | None:
        normalized = registrable_domain(domain)
        return self.by_domain.get(normalized) if normalized else None

    def canonical_domain(self, domain: str) -> str:
        normalized = registrable_domain(domain)
        if not normalized:
            return ""
        return self.mirror_targets.get(normalized, normalized)

    def is_farm(self, domain: str) -> bool:
        normalized = registrable_domain(domain)
        return bool(normalized) and normalized in self.farm_domains


def tier_label(tier: str | None) -> str:
    return TIER_LABELS.get(str(tier or "unknown"), TIER_LABELS["unknown"])


def best_tier(tiers: Iterable[str]) -> str:
    """The most trustworthy tier in a collection (unknown when empty)."""
    ranked = [tier for tier in tiers if tier in TIER_RANK]
    return min(ranked, key=TIER_RANK.__getitem__) if ranked else "unknown"


def is_trusted(tier: str | None) -> bool:
    return str(tier or "unknown") in TRUSTED_TIERS


def event_importance_score(signal: float, verified_owner_count: int) -> float:
    """Rank an event on its own signal plus independent, *trusted* publishers.

    Shared by the pipeline, ``backfill-evidence`` and ``retire`` on purpose: the
    stored column must never keep a boost the current rules would not grant, and
    three copies of the formula is how that inconsistency appears.
    """
    return min(1.0, float(signal) * 0.8 + min(int(verified_owner_count), 4) * 0.05)


def _normalize_domain(value: Any, path: Path, section: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{path}: evidence.{section} contains an empty domain")
    if "://" in text:
        domain = registrable_domain_from_url(text)
    else:
        domain = registrable_domain(text.split("/", 1)[0])
    if not domain:
        raise ValueError(f"{path}: evidence.{section} contains an invalid domain: {value!r}")
    return domain


@lru_cache(maxsize=8)
def _load(path_str: str, mtime_ns: int, size: int) -> EvidencePolicy:
    """Parse the ``evidence:`` section. Stat arguments are cache-key material only."""
    path = Path(path_str)
    if not path.is_file():
        return EvidencePolicy(MappingProxyType({}), frozenset(), MappingProxyType({}), ())
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a mapping with an 'evidence' section")
    raw = payload.get("evidence") or {}
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: 'evidence' must be a mapping of tier -> domain list")

    by_domain: dict[str, str] = {}
    for tier in TIERS:
        if tier == "unknown":
            continue
        values = raw.get(tier) or []
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            raise TypeError(f"{path}: evidence.{tier} must be a domain list")
        for value in values:
            domain = _normalize_domain(value, path, tier)
            previous = by_domain.get(domain)
            if previous and previous != tier:
                raise ValueError(
                    f"{path}: evidence domain {domain!r} is assigned to both {previous!r} and {tier!r}"
                )
            by_domain[domain] = tier

    raw_farm = raw.get("farm") or []
    if isinstance(raw_farm, str):
        raw_farm = [raw_farm]
    if not isinstance(raw_farm, list):
        raise TypeError(f"{path}: evidence.farm must be a domain list")
    farm_domains = frozenset(_normalize_domain(value, path, "farm") for value in raw_farm)

    raw_mirror = raw.get("mirror") or {}
    if not isinstance(raw_mirror, dict):
        raise TypeError(f"{path}: evidence.mirror must map a mirror domain to its original")
    mirror_targets: dict[str, str] = {}
    for raw_domain, raw_target in raw_mirror.items():
        domain = _normalize_domain(raw_domain, path, "mirror")
        target = _normalize_domain(raw_target, path, "mirror")
        if domain == target:
            raise ValueError(f"{path}: evidence.mirror maps {domain!r} to itself")
        mirror_targets[domain] = target

    raw_markers = raw.get("relay_markers") or []
    if isinstance(raw_markers, str):
        raw_markers = [raw_markers]
    if not isinstance(raw_markers, list):
        raise TypeError(f"{path}: evidence.relay_markers must be a list of phrases")
    relay_markers = tuple(
        dict.fromkeys(str(marker).strip() for marker in raw_markers if str(marker).strip())
    )

    return EvidencePolicy(
        MappingProxyType(by_domain),
        farm_domains,
        MappingProxyType(mirror_targets),
        relay_markers,
    )


def load_evidence_policy(path: str | Path | None = None) -> EvidencePolicy:
    """Load the tier map, defaulting to the same file as the publisher map.

    A missing file means "nothing configured": every article is ``unknown``, which
    is below the trusted gate. A malformed file is an error, because silently
    ignoring it would make every event look unverified for an unexplained reason.
    """
    target = Path(path) if path is not None else get_settings().publishers_path
    resolved = target.resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError:
        return _load(str(resolved), 0, 0)
    return _load(str(resolved), stat.st_mtime_ns, stat.st_size)


def outbound_domains(content: str) -> list[str]:
    """Registrable domains of links in a body, in first-seen order.

    Handles both HTML (``href``) and plain-text URLs (Mastodon bodies often carry
    the latter). Capped: a link farm at the bottom of a page must not turn the
    scan into an unbounded loop.
    """
    text = content or ""
    links = [*_HREF_RE.findall(text), *_URL_RE.findall(text)]
    domains: list[str] = []
    for link in links:
        cleaned = link.strip().rstrip(").,;!?]}\"'")
        domain = registrable_domain_from_url(cleaned)
        if domain:
            domains.append(domain)
    return list(dict.fromkeys(domains))[:30]


def _is_social_article(article: Article, domain: str) -> bool:
    """Microblog/forum adapters and Mastodon status URLs, without listing instances."""
    source_id = str(article.source_id or "")
    if source_id.startswith(("bsky:", "reddit:", "reddit_")):
        return True
    if str(article.source_name or "").lower().startswith("mastodon"):
        return True
    path = str(article.url or "")
    return bool(_MASTODON_STATUS_RE.search(path))


def _content_fingerprint(article: Article) -> str:
    """Stable identity for "the same text republished", used to collapse mirrors.

    Only trusted articles reach this function. Exact normalization catches a
    verbatim reprint; a lightly edited copy is what the explicit ``mirror:`` map
    in the config is for. Empty bodies fall back to the title so two empty-body
    items from different owners do not collapse accidentally.
    """
    text = article.content or ""
    if not text.strip():
        text = article.title or ""
    normalized = _WS_RE.sub(" ", _TAG_RE.sub(" ", text).lower()).strip()
    return hashlib.sha256(normalized[:2000].encode("utf-8", "ignore")).hexdigest()[:20]


def classify_article(article: Article, policy: EvidencePolicy) -> Evidence:
    """Deterministic provenance verdict for one article."""
    domain = registrable_domain(article.publisher_domain) or registrable_domain_from_url(article.url)
    # A content-farm domain is an aggregator by definition; listing it in ``farm``
    # is enough, operators do not have to repeat it in the ``aggregator`` list.
    tier = "aggregator" if policy.is_farm(domain) else policy.tier_for(domain)
    flags: list[str] = []
    reason = f"domain:{domain}" if tier else ""

    if tier is None and _is_social_article(article, domain):
        tier = "social"
        reason = f"social_source:{article.source_id}"
    if str(article.source_id or "").startswith("hackernews:"):
        flags.append("via_hackernews")
        # Link submissions can point directly to first-party evidence. For a
        # community post, the title/body we analyze came from HN's submitter.
        is_community_post = article.content.strip() or article.title.lower().startswith(("show hn:", "ask hn:", "tell hn:"))
        if is_community_post and (tier is None or is_trusted(tier)):
            tier = "social"
            reason = "hackernews_community_post"

    links = outbound_domains(article.content)
    farm_hits = [link for link in links if policy.is_farm(link)]
    if farm_hits:
        flags.append("farm_link")
        if tier in (None, "social", "unknown"):
            tier = "aggregator"
            reason = f"farm_link:{farm_hits[0]}"
    elif any(is_trusted(policy.tier_for(link)) for link in links):
        flags.append("cites_trusted_source")

    mirror = policy.mirror_targets.get(domain or "")
    if mirror:
        flags.append("mirror")
        if tier is None:
            tier = policy.tier_for(mirror) or "aggregator"
            reason = f"mirror:{mirror}"

    text = f"{article.title}\n{article.content}".lower()
    markers = [marker for marker in policy.relay_markers if marker.lower() in text]
    if markers:
        flags.append("relayed_claim")
        if tier is None:
            tier = "social"
            reason = f"relay_marker:{markers[0]}"

    return Evidence(
        tier=tier or "unknown",
        flags=tuple(dict.fromkeys(flags)),
        reason=reason or f"unlisted:{domain or 'no-domain'}",
    )


def summarize_event(
    articles: Iterable[Article],
    policy: EvidencePolicy,
    publishers: Any,
) -> EventEvidence:
    """Aggregate article verdicts into an event's provenance.

    ``verified_owners`` is the corroboration unit. Only trusted tiers contribute,
    mirrors are mapped to their original domain, and two owners publishing the
    *same normalized text* collapse to one chain (a syndicated copy is not an
    independent confirmation). Social and farm items remain visible as leads but
    can never raise this count.
    """
    members = list(articles)
    tiers: list[str] = []
    flags: set[str] = set()
    trusted: list[tuple[str, str, str]] = []  # (owner, canonical domain, fingerprint)
    for article in members:
        # ``unknown`` is the model default for an unclassified payload, not a stored
        # verdict: re-derive it so callers that never ran analyze_node (eval scripts,
        # tests) still get a real classification. A deliberately unknown verdict is
        # also cheap to re-derive and stays unknown.
        evidence = (
            Evidence(article.evidence_tier, tuple(article.evidence_flags), article.evidence_reason)
            if article.evidence_tier and article.evidence_tier != "unknown"
            else classify_article(article, policy)
        )
        tiers.append(evidence.tier)
        flags.update(evidence.flags)
        if not is_trusted(evidence.tier):
            continue
        domain = registrable_domain(article.publisher_domain) or registrable_domain_from_url(article.url)
        canonical = policy.canonical_domain(domain) or domain
        owner = str(publishers.owner_for(canonical) or canonical)
        trusted.append((owner, domain, _content_fingerprint(article)))

    # Identical text from several owners is one chain; different text from the
    # same owner is also one chain. Keep the lexicographically first owner of a
    # shared fingerprint so the result is stable across runs.
    by_fingerprint: dict[str, list[tuple[str, str]]] = {}
    for owner, domain, fingerprint in trusted:
        by_fingerprint.setdefault(fingerprint, []).append((owner, domain))
    verified_owners: set[str] = set()
    verified_domains: set[str] = set()
    for copies in by_fingerprint.values():
        owner = min(item[0] for item in copies)
        verified_owners.add(owner)
        verified_domains.update(domain for _, domain in copies)

    if not verified_owners:
        flags.add("unverified_sources_only")
    if any(tier == "aggregator" for tier in tiers):
        flags.add("aggregator_evidence")
    if any(tier == "social" for tier in tiers):
        flags.add("social_evidence")

    return EventEvidence(
        tier=best_tier(tiers),
        verified_owners=tuple(sorted(verified_owners)),
        verified_domains=tuple(sorted(verified_domains)),
        flags=tuple(sorted(flags)),
    )
