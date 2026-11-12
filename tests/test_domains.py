"""Tests for the vendored Public Suffix List resolver.

The resolver is the difference between counting hosts and counting publishers:
``news.example.co.uk`` and ``blog.example.co.uk`` are one publisher, while
``foo.github.io`` and ``bar.github.io`` are two. These tests pin the PSL
prevailing-rule algorithm, the private-section rules, IDN handling, and the
vendored data file itself.
"""

import pytest

from app.domains import PSL_PATH, _rules, registrable_domain, registrable_domain_from_url


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        # Ordinary domains and host-level noise.
        ("example.com", "example.com"),
        ("www.example.com", "example.com"),
        ("NEWS.Example.COM", "example.com"),
        ("example.com.", "example.com"),
        ("  example.com  ", "example.com"),
        # Multi-label public suffixes collapse to one registrable domain.
        ("news.example.co.uk", "example.co.uk"),
        ("blog.example.co.uk", "example.co.uk"),
        ("a.b.example.co.uk", "example.co.uk"),
        # Private-section suffixes keep user pages separate.
        ("foo.github.io", "foo.github.io"),
        ("bar.github.io", "bar.github.io"),
        ("bar.foo.github.io", "foo.github.io"),
        # Public suffixes and single-label hosts have no registrable domain.
        ("co.uk", "co.uk"),
        ("github.io", "github.io"),
        ("com", "com"),
        ("localhost", "localhost"),
        # IP literals pass through unchanged.
        ("127.0.0.1", "127.0.0.1"),
        ("::1", "::1"),
        ("[::1]", "::1"),
        # Empty input stays empty rather than becoming an exception.
        ("", ""),
        ("   ", ""),
    ],
)
def test_registrable_domain(host: str, expected: str) -> None:
    assert registrable_domain(host) == expected


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        # PSL wildcard rule *.ck: bar.ck is itself a public suffix.
        ("bar.ck", "bar.ck"),
        ("foo.bar.ck", "foo.bar.ck"),
        # Exception rule !www.ck: www.ck is registrable again.
        ("www.ck", "www.ck"),
        ("foo.www.ck", "www.ck"),
    ],
)
def test_wildcard_and_exception_rules(host: str, expected: str) -> None:
    assert registrable_domain(host) == expected


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("公司.cn", "xn--55qx5d.cn"),
        ("foo.公司.cn", "foo.xn--55qx5d.cn"),
        ("xn--55qx5d.cn", "xn--55qx5d.cn"),
        ("foo.xn--55qx5d.cn", "foo.xn--55qx5d.cn"),
    ],
)
def test_idn_rules_match_both_unicode_and_punycode(host: str, expected: str) -> None:
    assert registrable_domain(host) == expected


def test_registrable_domain_from_url() -> None:
    assert registrable_domain_from_url("https://user:pass@news.example.co.uk:8443/a?b=1#c") == (
        "example.co.uk"
    )
    assert registrable_domain_from_url("https://foo.github.io/x") == "foo.github.io"
    assert registrable_domain_from_url("http://127.0.0.1:8000/x") == "127.0.0.1"
    assert registrable_domain_from_url("not a url") == ""
    assert registrable_domain_from_url("") == ""


def test_vendored_psl_is_present_and_has_the_expected_structure() -> None:
    text = PSL_PATH.read_text(encoding="utf-8")
    assert "// VERSION:" in text
    assert "// COMMIT:" in text
    assert "===BEGIN ICANN DOMAINS===" in text
    assert "===BEGIN PRIVATE DOMAINS===" in text

    exact, wildcard, exception = _rules()
    assert {"com", "co.uk", "公司.cn", "xn--55qx5d.cn"} <= exact
    assert "github.io" in exact  # private section is intentionally included
    assert "ck" in wildcard
    assert "www.ck" in exception
