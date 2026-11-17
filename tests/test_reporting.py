from app.reporting import build_brief_markdown, fallback_commentary


def _event(
    title: str,
    score: float,
    count: int,
    domains: list[str],
    summary: str = "",
    owners: list[str] | None = None,
    tier: str = "primary",
    verified: list[str] | None = None,
) -> dict:
    owners = owners if owners is not None else domains
    verified = owners if verified is None else verified
    return {
        "id": title,
        "title": title,
        "summary": summary,
        "category": "developer_tool",
        "importance_score": score,
        "source_count": count,
        "source_domains": domains,
        "source_owners": owners,
        "evidence_tier": tier,
        "verified_source_count": len(verified),
        "verified_source_owners": verified,
        "corroborated": len(verified) >= 2,
    }


def test_build_brief_markdown_renders_ranked_trusted_events():
    events = [
        _event(
            "OpenAI 发布新模型",
            0.81,
            3,
            ["a.com", "b.com", "c.com"],
            "多家公司报道了这次发布。",
            tier="authoritative",
        ),
        _event("小工具上线", 0.4, 1, ["x.com"]),
    ]
    markdown = build_brief_markdown("2026-11-10", 24, events, "趋势综述文本。", {"raw_articles": 70})
    assert markdown.startswith("# AI 情报日报 · 2026-11-10")
    assert "可信事件 2 个" in markdown
    assert "多源印证 1 个" in markdown
    assert "可信发布方 4 个（域名 4 个）" in markdown
    assert "1. **[0.81] OpenAI 发布新模型**" in markdown
    assert "出处 权威媒体；可信发布方 3：a.com、b.com、c.com" in markdown
    assert "已获多源印证" in markdown
    assert "> 多家公司报道了这次发布。" in markdown
    assert "2. **[0.40] 小工具上线**" in markdown
    assert "出处 官方一手；可信发布方 1：x.com" in markdown
    assert "原始采集 70 条" in markdown
    # The old "independent sources" wording is exactly what made a relay look
    # like evidence; it must not come back.
    assert "独立信源" not in markdown


def test_build_brief_markdown_handles_empty_window():
    markdown = build_brief_markdown("2026-11-10", 24, [], fallback_commentary([]), None)
    assert "（窗口内没有达到可信门槛的事件；未证实线索见下）" in markdown
    assert "没有达到可信门槛" in markdown


def test_brief_counts_cover_the_trusted_window_not_only_listed_events():
    """The header must not shrink to the top-N subset (all top events shared one host before)."""
    listed = [
        _event("arXiv paper one", 0.8, 1, ["arxiv.org"], owners=["arXiv"]),
        _event("arXiv paper two", 0.7, 1, ["arxiv.org"], owners=["arXiv"]),
    ]
    window = listed + [
        _event(
            "GitHub release",
            0.6,
            2,
            ["github.com", "news.example.org"],
            owners=["GitHub", "Example News"],
        )
    ]
    markdown = build_brief_markdown("2026-11-10", 24, listed, "综述。", None, window)
    assert "可信事件 3 个（列出前 2 个）" in markdown
    assert "多源印证 1 个" in markdown
    assert "可信发布方 3 个（域名 3 个）" in markdown
    assert "3. **" not in markdown  # only the listed events are rendered


def test_fallback_commentary_mentions_multi_source_count():
    events = [
        _event("事件甲", 0.9, 2, ["a.com", "b.com"]),
        _event("事件乙", 0.5, 1, ["c.com"]),
    ]
    text = fallback_commentary(events)
    assert "共收录 2 个可信事件" in text
    assert "1 个获得两个及以上可信发布方印证" in text
    assert "事件甲" in text


def test_fallback_commentary_without_trusted_events_explains_the_gate():
    text = fallback_commentary([])
    assert "没有达到可信门槛" in text
    assert "未证实线索单独列出" in text


def test_brief_shows_owner_group_and_keeps_domain_evidence():
    event = _event(
        "Google 发布新模型",
        0.8,
        1,
        ["google.com", "googleblog.com"],
        owners=["Google"],
    )
    markdown = build_brief_markdown("2026-11-10", 24, [event], "综述。")

    assert "可信发布方 1 个（域名 2 个）" in markdown
    assert "出处 官方一手；可信发布方 1：Google（域名 google.com、googleblog.com）" in markdown


def test_brief_lists_unverified_leads_separately_and_never_counts_them():
    trusted = _event("官方发布", 0.8, 1, ["openai.com"], owners=["OpenAI"])
    leads = [
        _event("论坛传闻", 0.7, 2, ["reddit.com"], owners=["Reddit"], tier="social"),
        _event("农场解读", 0.6, 1, ["olud.ai"], owners=["olud.ai"], tier="aggregator"),
    ]
    markdown = build_brief_markdown(
        "2026-11-10", 24, [trusted], "综述。", None, [trusted], leads=leads
    )

    assert "可信事件 1 个" in markdown
    assert "多源印证 0 个" in markdown
    assert "可信发布方 1 个" in markdown
    assert "未证实线索：2 条" in markdown
    assert "## 未证实线索" in markdown
    assert "- [社交转述] 论坛传闻（域名 reddit.com）" in markdown
    assert "- [聚合/农场] 农场解读（域名 olud.ai）" in markdown
    # Leads never enter the ranked hot list or the headline counts.
    assert "论坛传闻**" not in markdown


def test_brief_caps_leads_but_reports_the_full_count():
    leads = [
        _event(f"线索 {index}", 0.5, 1, ["reddit.com"], tier="social")
        for index in range(3)
    ]
    markdown = build_brief_markdown(
        "2026-11-10", 24, [], "综述。", None, [], leads=leads, max_leads=2
    )

    assert "未证实线索：3 条（列出前 2 条）" in markdown
    assert "线索 0" in markdown and "线索 1" in markdown
    assert "线索 2" not in markdown


def test_unverified_event_cannot_inherit_owners_as_verified_sources():
    """The old bug in one assertion: a social event has source_owners but no evidence."""
    event = _event(
        "Mastodon 转述",
        0.9,
        3,
        ["mastodon.social", "olud.ai"],
        owners=["Mastodon", "olud.ai"],
        tier="social",
        verified=[],
    )
    markdown = build_brief_markdown("2026-11-10", 24, [event], "综述。")

    assert "可信发布方 0 个" in markdown
    assert "出处 社交转述；可信发布方 0：未知" in markdown
    assert "Mastodon、olud.ai" not in markdown
