from app.reporting import build_brief_markdown, fallback_commentary


def _event(
    title: str,
    score: float,
    count: int,
    domains: list[str],
    summary: str = "",
    owners: list[str] | None = None,
) -> dict:
    return {
        "id": title,
        "title": title,
        "summary": summary,
        "category": "developer_tool",
        "importance_score": score,
        "source_count": count,
        "source_domains": domains,
        "source_owners": owners if owners is not None else domains,
    }


def test_build_brief_markdown_renders_ranked_events():
    events = [
        _event("OpenAI 发布新模型", 0.81, 3, ["a.com", "b.com", "c.com"], "多家公司报道了这次发布。"),
        _event("小工具上线", 0.4, 1, ["x.com"]),
    ]
    markdown = build_brief_markdown("2026-11-10", 24, events, "趋势综述文本。", {"raw_articles": 70})
    assert markdown.startswith("# AI 情报日报 · 2026-11-10")
    assert "事件 2 个" in markdown
    assert "多源印证 1 个" in markdown
    assert "独立发布方 4 个（域名 4 个）" in markdown
    assert "1. **[0.81] OpenAI 发布新模型**" in markdown
    assert "独立信源 3：a.com、b.com、c.com" in markdown
    assert "> 多家公司报道了这次发布。" in markdown
    assert "2. **[0.40] 小工具上线**" in markdown
    assert "原始采集 70 条" in markdown


def test_build_brief_markdown_handles_empty_window():
    markdown = build_brief_markdown("2026-11-10", 24, [], fallback_commentary([]), None)
    assert "（窗口内无事件）" in markdown
    assert "过滤条件过严" in markdown


def test_brief_counts_cover_the_window_not_only_listed_events():
    """The header must not shrink to the top-N subset (all top events shared one host before)."""
    listed = [_event("arXiv paper one", 0.8, 1, ["arxiv.org"]), _event("arXiv paper two", 0.7, 1, ["arxiv.org"])]
    window = listed + [_event("GitHub release", 0.6, 2, ["github.com", "news.example.org"])]
    markdown = build_brief_markdown("2026-11-10", 24, listed, "综述。", None, window)
    assert "事件 3 个（列出前 2 个）" in markdown
    assert "独立发布方 3 个（域名 3 个）" in markdown
    assert "多源印证 1 个" in markdown
    assert "3. **" not in markdown  # only the listed events are rendered


def test_fallback_commentary_mentions_multi_source_count():
    events = [
        _event("事件甲", 0.9, 2, ["a.com", "b.com"]),
        _event("事件乙", 0.5, 1, ["c.com"]),
    ]
    text = fallback_commentary(events)
    assert "共收录 2 个事件" in text
    assert "1 个获得两个及以上独立发布方印证" in text
    assert "事件甲" in text


def test_brief_shows_owner_group_and_keeps_domain_evidence():
    event = _event(
        "Google 发布新模型",
        0.8,
        1,
        ["google.com", "googleblog.com"],
        owners=["Google"],
    )
    markdown = build_brief_markdown("2026-11-10", 24, [event], "综述。")

    assert "独立发布方 1 个（域名 2 个）" in markdown
    assert "独立信源 1：Google（域名 google.com、googleblog.com）" in markdown
