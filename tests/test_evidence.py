"""Deterministic provenance tiering: what a claim came from, not what it says.

These tests are the regression gate for the failure the tiering exists to fix:
a content-farm page relayed by a microblog post must not look like an official
release, and it must not be able to raise the "independent publishers" count.
Everything here is pure string evidence — no network, no model.
"""

import pytest

from app.evidence import (
    best_tier,
    classify_article,
    is_trusted,
    load_evidence_policy,
    outbound_domains,
    summarize_event,
    tier_label,
)
from app.models import Article
from app.publishers import load_publishers

POLICY_YAML = """
owners:
  GitHub:
    - github.com
  OpenAI:
    - openai.com
    - openai.blog
evidence:
  primary:
    - openai.com
    - openai.blog
    - github.com
  authoritative:
    - techcrunch.com
  social:
    - bsky.app
  aggregator:
    - tldr.tech
  farm:
    - olud.ai
  mirror:
    syndicate.example.com: techcrunch.com
  relay_markers:
    - 来源称
    - reportedly
"""


def _policy(tmp_path):
    path = tmp_path / "publishers.yaml"
    path.write_text(POLICY_YAML, encoding="utf-8")
    return load_evidence_policy(path)


def _publishers(tmp_path):
    path = tmp_path / "publishers.yaml"
    path.write_text(POLICY_YAML, encoding="utf-8")
    return load_publishers(path)


def _article(
    article_id: str,
    url: str,
    *,
    domain: str = "",
    source_id: str = "feed-a",
    source_name: str = "Feed A",
    title: str = "Agent framework reaches 1.0",
    content: str = "Release notes and benchmarks.",
    **overrides,
) -> Article:
    return Article(
        id=article_id,
        title=title,
        url=url,
        source_id=source_id,
        source_name=source_name,
        publisher_domain=domain,
        content=content,
        **overrides,
    )


# ------------------------------------------------------------- tier assignment ---


def test_domain_lists_decide_the_basic_tiers(tmp_path):
    policy = _policy(tmp_path)

    assert classify_article(_article("a", "https://openai.com/index/x"), policy).tier == "primary"
    assert classify_article(_article("b", "https://techcrunch.com/2026/x"), policy).tier == "authoritative"
    assert classify_article(_article("c", "https://tldr.tech/ai/x"), policy).tier == "aggregator"
    # A farm domain is an aggregator by definition; it does not need to be listed twice.
    assert classify_article(_article("d", "https://olud.ai/glm-5-3"), policy).tier == "aggregator"
    # Unlisted domains stay below the trusted gate on purpose.
    verdict = classify_article(_article("e", "https://some-new-blog.example/post"), policy)
    assert verdict.tier == "unknown"
    assert verdict.reason == "unlisted:some-new-blog.example"


def test_subdomains_and_urls_resolve_to_the_registrable_domain(tmp_path):
    policy = _policy(tmp_path)

    verdict = classify_article(_article("a", "https://blog.openai.com/x", domain="blog.openai.com"), policy)
    assert verdict.tier == "primary"
    # publisher_domain empty: the URL decides.
    assert classify_article(_article("b", "https://github.com/vllm-project/releases"), policy).tier == "primary"


def test_social_adapters_and_mastodon_urls_are_social(tmp_path):
    policy = _policy(tmp_path)

    assert (
        classify_article(
            _article("a", "https://bsky.app/profile/x/post/1", source_id="bsky:alice", source_name="Bluesky"), policy
        ).tier
        == "social"
    )
    assert (
        classify_article(
            _article("b", "https://old.reddit.com/r/LocalLLaMA/x", source_id="reddit:localllama"), policy
        ).tier
        == "social"
    )
    assert (
        classify_article(
            _article("b2", "https://old.reddit.com/r/LocalLLaMA/x", source_id="reddit_localllama"), policy
        ).tier
        == "social"
    )
    # Arbitrary Mastodon instances: recognised by the status URL, no instance list needed.
    verdict = classify_article(_article("c", "https://mastodon.sayzard.org/@sayzard/117630469893038392"), policy)
    assert verdict.tier == "social"
    assert verdict.reason == "social_source:feed-a"
    assert classify_article(_article("d", "https://unknown.instance/x", source_name="Mastodon"), policy).tier == "social"


def test_farm_link_downgrades_a_social_relay(tmp_path):
    """The exact GLM 5.3 shape: a toot whose only substance is a link to a model-info farm."""
    policy = _policy(tmp_path)
    article = _article(
        "a",
        "https://mastodon.social/@aiwatcher/117630",
        source_name="Mastodon",
        title="GLM 5.3 降价",
        content="GLM 5.3 价格调整，详情见 https://olud.ai/glm-5-3-price-cut",
    )

    verdict = classify_article(article, policy)
    assert verdict.tier == "aggregator"
    assert "farm_link" in verdict.flags
    assert verdict.reason == "farm_link:olud.ai"


def test_citing_a_trusted_source_is_flagged_but_not_upgraded(tmp_path):
    policy = _policy(tmp_path)
    article = _article(
        "a",
        "https://mastodon.social/@aiwatcher/117631",
        source_name="Mastodon",
        content="See the official note: https://openai.com/index/release",
    )

    verdict = classify_article(article, policy)
    assert verdict.tier == "social"
    assert "cites_trusted_source" in verdict.flags


def test_hackernews_is_discovery_not_the_publisher(tmp_path):
    policy = _policy(tmp_path)

    listed = classify_article(
        _article("a", "https://openai.com/index/safety", source_id="hackernews:llm", source_name="Hacker News · LLM", content=""),
        policy,
    )
    assert listed.tier == "primary"  # the link itself is the first-party evidence
    assert "via_hackernews" in listed.flags

    unlisted = classify_article(
        _article(
            "b",
            "https://skein-js.github.io/skein-js",
            source_id="hackernews:langgraph",
            source_name="Hacker News · LangGraph",
            content="",
        ),
        policy,
    )
    assert unlisted.tier == "unknown"
    assert "via_hackernews" in unlisted.flags

    community = _article(
        "c", "https://github.com/example/project", source_id="hackernews:llm",
        content="I built a tool and wanted to share it.",
    )
    assert classify_article(community, policy).tier == "social"


def test_relay_markers_flag_secondhand_claims_without_changing_a_trusted_tier(tmp_path):
    policy = _policy(tmp_path)

    unlisted = classify_article(
        _article("a", "https://some-new-blog.example/post", content="来源称该公司将在下月发布新模型。"), policy
    )
    assert unlisted.tier == "social"
    assert "relayed_claim" in unlisted.flags

    official = classify_article(
        _article("b", "https://openai.com/index/x", content="Reportedly the launch slips a week."), policy
    )
    assert official.tier == "primary"
    assert "relayed_claim" in official.flags


def test_mirror_maps_to_the_original_and_stays_visible(tmp_path):
    policy = _policy(tmp_path)

    verdict = classify_article(_article("a", "https://syndicate.example.com/reprint"), policy)
    assert verdict.tier == "authoritative"
    assert "mirror" in verdict.flags
    assert verdict.reason == "mirror:techcrunch.com"


def test_outbound_domains_reads_html_and_plain_text(tmp_path):
    links = outbound_domains(
        '<a href="https://olud.ai/x">farm</a> and https://openai.com/index/y, plus mail to nope@example'
    )
    assert links == ["olud.ai", "openai.com"]


# ------------------------------------------------------------- policy loading ---


def test_missing_policy_leaves_everything_unverified(tmp_path):
    policy = load_evidence_policy(tmp_path / "absent.yaml")

    verdict = classify_article(_article("a", "https://openai.com/index/x"), policy)
    assert verdict.tier == "unknown"
    assert not is_trusted(verdict.tier)


def test_a_domain_in_two_tiers_is_a_config_error(tmp_path):
    path = tmp_path / "publishers.yaml"
    path.write_text(
        POLICY_YAML.replace("    - techcrunch.com", "    - techcrunch.com\n    - openai.com"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="assigned to both"):
        load_evidence_policy(path)


def test_shipped_policy_covers_the_real_sources():
    policy = load_evidence_policy()

    assert policy.tier_for("openai.com") == "primary"
    assert policy.tier_for("huggingface.co") == "primary"
    assert policy.tier_for("arxiv.org") == "primary"
    assert policy.tier_for("techcrunch.com") == "authoritative"
    assert policy.tier_for("reddit.com") == "social"
    assert policy.tier_for("tldr.tech") == "aggregator"
    assert policy.is_farm("olud.ai")
    assert tier_label("aggregator") == "聚合/农场"
    assert best_tier(["social", "authoritative", "aggregator"]) == "authoritative"
    assert best_tier([]) == "unknown"


# ------------------------------------------------------------- event aggregation ---


def test_event_counts_only_trusted_independent_publishers(tmp_path):
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [
        _article("a1", "https://openai.com/index/release", content="Official announcement text."),
        _article("b1", "https://techcrunch.com/2026/release", content="Independent reporting of the launch."),
        _article(
            "c1",
            "https://mastodon.social/@watcher/1",
            source_name="Mastodon",
            content="Did you see this? https://olud.ai/glm",
        ),
        _article("d1", "https://olud.ai/glm", content="Farm summary."),
    ]

    summary = summarize_event(members, policy, publishers)
    assert summary.tier == "primary"  # best tier among members
    assert summary.verified_owners == ("OpenAI", "techcrunch.com")
    # The toot is counted as a farm relay, not as social evidence: its only
    # substance is the farm link.
    assert "farm_link" in summary.flags
    assert "aggregator_evidence" in summary.flags
    assert "social_evidence" not in summary.flags


def test_identical_text_from_two_publishers_is_one_evidence_chain(tmp_path):
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    body = "Wire copy published verbatim by both sites."
    members = [
        _article("a1", "https://openai.com/index/x", content=body),
        _article("b1", "https://techcrunch.com/2026/x", content=body),
    ]

    summary = summarize_event(members, policy, publishers)
    assert summary.verified_owners == ("OpenAI",)  # one chain, lexicographically first owner


def test_two_domains_of_one_owner_are_one_publisher(tmp_path):
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [
        _article("a1", "https://openai.com/index/x", content="Announcement A."),
        _article("a2", "https://openai.blog/x", content="Announcement B."),
    ]

    summary = summarize_event(members, policy, publishers)
    assert summary.verified_owners == ("OpenAI",)


def test_mirror_does_not_add_a_second_publisher(tmp_path):
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [
        _article("a1", "https://techcrunch.com/2026/x", content="Original reporting."),
        _article("a2", "https://syndicate.example.com/x", content="Syndicated reprint."),
    ]

    summary = summarize_event(members, policy, publishers)
    assert summary.verified_owners == ("techcrunch.com",)


def test_social_and_farm_only_events_stay_unverified(tmp_path):
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [
        _article("a1", "https://bsky.app/profile/x/post/1", source_id="bsky:alice", content="Heard via a toot."),
        _article("a2", "https://olud.ai/glm", content="Farm page."),
    ]

    summary = summarize_event(members, policy, publishers)
    assert summary.tier == "social"  # best of social/aggregator, still below the gate
    assert not is_trusted(summary.tier)
    assert summary.verified_owners == ()
    assert summary.verified_domains == ()
    assert "unverified_sources_only" in summary.flags


def test_stored_verdict_survives_until_the_next_classification(tmp_path):
    """analyze_node always re-stamps, but a payload that already carries a verdict
    (eval scripts, cross-run merges) must not be re-derived from a stale domain."""
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [_article("a1", "https://unlisted.example/x", evidence_tier="authoritative", evidence_reason="manual")]

    summary = summarize_event(members, policy, publishers)
    assert summary.tier == "authoritative"
    assert summary.verified_owners == ("unlisted.example",)


def test_unknown_stored_tier_is_re_derived(tmp_path):
    """``unknown`` is the model default for an unclassified payload, not a verdict."""
    policy, publishers = _policy(tmp_path), _publishers(tmp_path)
    members = [_article("a1", "https://openai.com/index/x", evidence_tier="unknown")]

    summary = summarize_event(members, policy, publishers)
    assert summary.tier == "primary"
    assert summary.verified_owners == ("OpenAI",)
