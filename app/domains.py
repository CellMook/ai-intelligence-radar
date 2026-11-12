"""Registrable-domain resolution (eTLD+1) from the Public Suffix List.

The list is vendored at ``app/data/public_suffix_list.dat`` so resolution is offline
and deterministic: no network call and no extra runtime dependency. Two consequences
matter for independent-publisher counting:

- ``news.example.co.uk`` and ``blog.example.co.uk`` both resolve to ``example.co.uk``
  (one publisher, not two).
- ``foo.github.io`` and ``bar.github.io`` stay separate because ``github.io`` is a
  private-section suffix (two publishers, not one).

The data file is MPL 2.0; see the header inside it and the README's license section.
Refresh it from https://publicsuffix.org/list/public_suffix_list.dat when needed.
"""

from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlparse

PSL_PATH = Path(__file__).resolve().parent / "data" / "public_suffix_list.dat"


def _to_ascii(label: str) -> str:
    """Best-effort IDNA form, so punycode hosts match the Unicode PSL rules."""
    try:
        return label.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return label


@lru_cache(maxsize=1)
def _rules() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Load exact, wildcard and exception rules, in Unicode and ASCII forms."""
    exact: set[str] = set()
    wildcard: set[str] = set()
    exception: set[str] = set()
    for raw in PSL_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("!"):
            rule, target = line[1:], exception
        elif line.startswith("*."):
            rule, target = line[2:], wildcard
        else:
            rule, target = line, exact
        rule = rule.lower().rstrip(".")
        target.add(rule)
        target.add(_to_ascii(rule))
    return frozenset(exact), frozenset(wildcard), frozenset(exception)


def _is_ip(host: str) -> bool:
    try:
        ip_address(host)
        return True
    except ValueError:
        return False


def _normalize_host(host: str) -> str:
    host = host.strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host or _is_ip(host):
        return host
    return _to_ascii(host)


def _suffix_label_count(labels: list[str]) -> int:
    """Number of labels in the public suffix (PSL prevailing-rule algorithm)."""
    exact, wildcard, exception = _rules()
    best = 0
    for index in range(len(labels)):
        candidate = ".".join(labels[index:])
        if candidate in exception:
            # Exception rules always prevail and lose their leftmost label.
            return len(labels) - index - 1
        if candidate in exact:
            best = max(best, len(labels) - index)
        if index + 1 < len(labels):
            parent = ".".join(labels[index + 1:])
            if parent in wildcard:  # a "*.parent" rule matches one more label
                best = max(best, len(labels) - index)
    return best or 1  # implicit "*" rule: the TLD is the public suffix


def registrable_domain(host: str) -> str:
    """Return the registrable domain (eTLD+1) for a hostname.

    IP literals, single-label hosts (``localhost``) and public suffixes themselves
    are returned unchanged: there is no registrable domain below them.
    """
    normalized = _normalize_host(host)
    if not normalized or _is_ip(normalized):
        return normalized
    labels = normalized.split(".")
    if len(labels) < 2:
        return normalized
    suffix = _suffix_label_count(labels)
    if len(labels) <= suffix:
        return normalized
    return ".".join(labels[-(suffix + 1):])


def registrable_domain_from_url(url: str) -> str:
    """Registrable domain of a URL's host; empty string when there is no host."""
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return ""
    return registrable_domain(host)
