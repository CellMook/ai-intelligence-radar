"""Deterministic rendering for the daily intelligence brief.

Pure functions only: no database or model access, so rendering and
fallback text stay unit-testable.

The brief is gated on provenance: only events whose best evidence tier is
``primary`` (official first-party) or ``authoritative`` (edited publication) are
listed as events. Everything else is rendered under "未证实线索" and never
counted in the headline totals. Corroboration uses ``verified_source_count``,
which only trusted, non-syndicated publishers can raise.
"""

from typing import Any

from app.evidence import tier_label

CATEGORY_LABELS = {
    "research": "研究论文",
    "model_release": "模型发布",
    "product_update": "产品更新",
    "developer_tool": "开发者工具",
    "developer_tools": "开发者工具",
    "models_and_tools": "模型与工具",
    "business": "商业动态",
    "community": "社区讨论",
    "general": "综合",
    "other": "其他",
}


def _category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category or "综合")


def _event_owners(event: dict[str, Any]) -> list[str]:
    """All publisher owner labels, falling back to domains for older payloads."""
    return [
        str(owner)
        for owner in (event.get("source_owners") or event.get("source_domains") or [])
        if owner
    ]


def _verified_owners(event: dict[str, Any]) -> list[str]:
    """Owners that count as evidence. Never falls back to all publishers.

    Falling back would recreate the bug this gate exists to fix: a social relay
    would be printed as a "verified source" just because it has a domain.
    """
    return [str(owner) for owner in (event.get("verified_source_owners") or []) if owner]


def _is_corroborated(event: dict[str, Any]) -> bool:
    return bool(event.get("corroborated")) or (event.get("verified_source_count") or 0) >= 2


def _join_limited(values: list[str], limit: int = 4) -> str:
    label = "、".join(values[:limit])
    return label + ("…" if len(values) > limit else "")


def fallback_commentary(events: list[dict[str, Any]]) -> str:
    if not events:
        return (
            "今日窗口内没有达到可信门槛（官方一手或权威媒体）的事件；"
            "未证实线索单独列出，不计入热点与统计。若可信信源本身正常，说明今天没有可核实的新情报。"
        )
    multi_source = [event for event in events if _is_corroborated(event)]
    top = events[0]
    return (
        f"本窗口共收录 {len(events)} 个可信事件，其中 {len(multi_source)} 个获得两个及以上可信发布方印证。"
        f"当前热度最高：{top.get('title', '')}（{float(top.get('importance_score', 0)):.2f} 分，"
        f"可信发布方 {top.get('verified_source_count', 0)} 个）。"
        "未证实线索见文末，不计入上述统计。本综述由规则生成；启用本地 Qwen 后将由模型给出趋势解读。"
    )


def build_brief_markdown(
    brief_date: str,
    window_hours: int,
    events: list[dict[str, Any]],
    commentary: str,
    run_stats: dict[str, Any] | None = None,
    window_events: list[dict[str, Any]] | None = None,
    leads: list[dict[str, Any]] | None = None,
    max_leads: int = 10,
) -> str:
    # Counts describe the whole trusted window; only the top events are listed.
    counted = window_events if window_events is not None else events
    multi_source = sum(1 for event in counted if _is_corroborated(event))
    owners = {owner for event in counted for owner in _verified_owners(event)}
    domains = {domain for event in counted for domain in event.get("source_domains", [])}
    all_leads = leads or []
    lead_rows = all_leads[: max(0, max_leads)]
    listed_note = f"（列出前 {len(events)} 个）" if len(counted) > len(events) else ""
    lines = [
        f"# AI 情报日报 · {brief_date}",
        "",
        (
            f"- 时间窗口：最近 {window_hours} 小时 · 可信事件 {len(counted)} 个{listed_note} "
            f"· 多源印证 {multi_source} 个 · 可信发布方 {len(owners)} 个（域名 {len(domains)} 个）"
        ),
    ]
    if all_leads:
        shown = f"（列出前 {len(lead_rows)} 条）" if len(all_leads) > len(lead_rows) else ""
        lines.append(
            f"- 未证实线索：{len(all_leads)} 条{shown}（社交转述 / 聚合农场 / 未知出处；只作线索，"
            "不计入热点、印证与发布方统计）"
        )
    if run_stats:
        lines.append(
            f"- 本轮运行：原始采集 {run_stats.get('raw_articles', 0)} 条 · 过滤后 {run_stats.get('filtered_articles', 0)} 条 "
            f"· 复用历史分析 {run_stats.get('analysis_reused', 0)} 条"
        )
    lines += ["", "## 趋势综述", commentary.strip(), "", "## 热点事件"]
    if not events:
        lines.append("_（窗口内没有达到可信门槛的事件；未证实线索见下）_")
    for rank, event in enumerate(events, start=1):
        owners = _verified_owners(event)
        domains = [str(domain) for domain in event.get("source_domains", []) if domain]
        owners_label = _join_limited(owners)
        domains_label = _join_limited(domains)
        score = float(event.get("importance_score", 0))
        title = str(event.get("title", "")).strip() or "(无标题)"
        evidence = ""
        if domains and len(domains) != len(owners):
            evidence = f"（域名 {domains_label}）"
        corroborated = "；已获多源印证" if _is_corroborated(event) else ""
        lines.append(
            f"{rank}. **[{score:.2f}] {title}**（类别 {_category_label(str(event.get('category', 'general')))}；"
            f"出处 {tier_label(event.get('evidence_tier'))}；"
            f"可信发布方 {event.get('verified_source_count', 0)}：{owners_label or '未知'}{evidence}{corroborated}）"
        )
        summary = str(event.get("summary", "")).strip().replace("\n", " ")
        if summary:
            lines.append(f"   > {summary[:200]}")
    if lead_rows:
        lines += ["", "## 未证实线索", "_以下内容未达到可信门槛，只供人工跟进；不计入热点、印证与发布方统计。_", ""]
        for event in lead_rows:
            domains = [str(domain) for domain in event.get("source_domains", []) if domain]
            title = str(event.get("title", "")).strip() or "(无标题)"
            lines.append(
                f"- [{tier_label(event.get('evidence_tier'))}] {title}"
                f"（域名 {_join_limited(domains) or '未知'}）"
            )
    return "\n".join(lines) + "\n"
