"""Publisher ownership groups layered on top of registrable domains.

Registrable-domain counting answers "how many sites", not "how many publishers":
``google.com`` and ``blog.google`` are the same company, and one company can run
several registrable domains. ``configs/publishers.yaml`` maps domains to an owner
label; a domain that is not listed is its own publisher.

The map is deliberately hand-maintained. Entity resolution from page text is a
different (and much larger) problem; this layer only applies facts an operator
has chosen to record. Lookups use the registrable domain, so a subdomain never
needs its own entry. Platform domains (``github.com``, ``arxiv.org``,
``reddit.com``) should stay ungrouped: they host independent publishers, even
when the platform itself belongs to a larger company.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from app.config import get_settings
from app.domains import registrable_domain, registrable_domain_from_url


@dataclass(frozen=True)
class PublisherMap:
    """Domain -> owner label lookup with a stable fallback for unmapped domains."""

    by_domain: Mapping[str, str]

    def owner_for(self, domain: str) -> str:
        """Owner label for a domain, or the registrable domain itself when unmapped."""
        normalized = registrable_domain(domain)
        if not normalized:
            return ""
        return self.by_domain.get(normalized, normalized)

    def owners_for(self, domains: Iterable[str]) -> list[str]:
        """Sorted distinct owner labels for a collection of domains."""
        return sorted({owner for domain in domains if (owner := self.owner_for(domain))})


def _normalize_domain(value: Any, path: Path, owner: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{path}: owner {owner!r} contains an empty domain")
    if "://" in text:
        domain = registrable_domain_from_url(text)
    else:
        domain = registrable_domain(text.split("/", 1)[0])
    if not domain:
        raise ValueError(f"{path}: owner {owner!r} contains an invalid domain: {value!r}")
    return domain


@lru_cache(maxsize=8)
def _load(path_str: str, mtime_ns: int, size: int) -> PublisherMap:
    """Parse one config file. The stat arguments are cache-key material, not data."""
    path = Path(path_str)
    if not path.is_file():
        return PublisherMap(MappingProxyType({}))
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a mapping with an 'owners' key")
    raw_owners = payload.get("owners") or {}
    if not isinstance(raw_owners, dict):
        raise TypeError(f"{path}: 'owners' must map owner names to domain lists")

    by_domain: dict[str, str] = {}
    for raw_owner, raw_domains in raw_owners.items():
        owner = str(raw_owner).strip()
        if not owner:
            raise ValueError(f"{path}: owner names must be non-empty")
        domains = [raw_domains] if isinstance(raw_domains, str) else raw_domains
        if not isinstance(domains, list):
            raise TypeError(f"{path}: owner {owner!r} must have a domain list")
        for raw_domain in domains:
            domain = _normalize_domain(raw_domain, path, owner)
            previous = by_domain.get(domain)
            if previous and previous != owner:
                raise ValueError(
                    f"{path}: domain {domain!r} is assigned to both {previous!r} and {owner!r}"
                )
            by_domain[domain] = owner
    return PublisherMap(MappingProxyType(by_domain))


def load_publishers(path: str | Path | None = None) -> PublisherMap:
    """Load the ownership map, defaulting to ``PUBLISHERS_CONFIG``.

    A missing file means "no ownership groups configured" and is not an error.
    A malformed file is an error: silently ignoring it would produce plausible
    but wrong independent-source counts. Edits are picked up without a restart
    because the cache key includes the file's mtime and size.
    """
    target = Path(path) if path is not None else get_settings().publishers_path
    resolved = target.resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError:
        return _load(str(resolved), 0, 0)
    return _load(str(resolved), stat.st_mtime_ns, stat.st_size)
