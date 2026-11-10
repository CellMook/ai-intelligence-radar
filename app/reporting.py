"""Deterministic rendering for the daily intelligence brief.

Pure functions only: no database or model access, so rendering and
fallback text stay unit-testable.
"""

from typing import Any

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


def fallback_commentary(events: list[dict[str, Any]]) -> str:
    if not events:
        return (
            "今日窗口内没有达到相关性阈值的事件；可能是信源故障或过滤条件过严，请检查本轮运行的 errors 与过滤配置。"
        )
    multi_source = [event for event in events if event.get("source_count", 0) > 1]
    top = events[0]
    return (
        f"本窗口共收录 {len(events)} 个事件，其中 {len(multi_source)} 个获得两个及以上独立域名印证。"
        f"当前热度最高：{top.get('title', '')}（{float(top.get('importance_score', 0)):.2f} 分，"
        f"独立信源 {top.get('source_count', 0)} 个）。"
        "本综述由规则生成；启用本地 Qwen 后将由模型给出趋势解读。"
    )


def build_brief_markdown(
    brief_date: str,
    window_hours: int,
    events: list[dict[str, Any]],
    commentary: str,
    run_stats: dict[str, Any] | None = None,
    window_events: list[dict[str, Any]] | None = None,
) -> str:
    # Counts describe the whole window; only the top events are listed. Counting the
    # displayed subset made "独立发布域名" collapse to 1 when the top events shared a host.
    counted = window_events if window_events is not None else events
    multi_source = sum(1 for event in counted if event.get("source_count", 0) > 1)
    domains = {domain for event in counted for domain in event.get("source_domains", [])}
    listed_note = f"（列出前 {len(events)} 个）" if len(counted) > len(events) else ""
    lines = [
        f"# AI 情报日报 · {brief_date}",
        "",
        (
            f"- 时间窗口：最近 {window_hours} 小时 · 事件 {len(counted)} 个{listed_note} "
            f"· 多源印证 {multi_source} 个 · 独立发布域名 {len(domains)} 个"
        ),
    ]
    if run_stats:
        lines.append(
            f"- 本轮运行：原始采集 {run_stats.get('raw_articles', 0)} 条 · 过滤后 {run_stats.get('filtered_articles', 0)} 条 "
            f"· 复用历史分析 {run_stats.get('analysis_reused', 0)} 条"
        )
    lines += ["", "## 趋势综述", commentary.strip(), "", "## 热点事件"]
    if not events:
        lines.append("_（窗口内无事件）_")
    for rank, event in enumerate(events, start=1):
        domain_list = event.get("source_domains", [])
        domains_label = "、".join(domain_list[:4]) + ("…" if len(domain_list) > 4 else "")
        score = float(event.get("importance_score", 0))
        title = str(event.get("title", "")).strip() or "(无标题)"
        lines.append(
            f"{rank}. **[{score:.2f}] {title}**（类别 {_category_label(str(event.get('category', 'general')))}；"
            f"独立信源 {event.get('source_count', 0)}：{domains_label or '未知'}）"
        )
        summary = str(event.get("summary", "")).strip().replace("\n", " ")
        if summary:
            lines.append(f"   > {summary[:200]}")
    return "\n".join(lines) + "\n"
