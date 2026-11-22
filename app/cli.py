import argparse
import asyncio
import contextlib
import signal
import time
from datetime import UTC, datetime

import uvicorn

from app.config import get_settings
from app.evidence import (
    EventEvidence,
    classify_article,
    is_trusted,
    load_evidence_policy,
    summarize_event,
)
from app.freshness import data_freshness
from app.graph.nodes import build_sources, load_source_config, rebuild_event
from app.graph.runner import ApprovalRequired, RunNotFound, continue_run, inspect_run, start_run
from app.models import Article, Event
from app.publishers import load_publishers
from app.sources.health import health_report
from app.storage.database import Database
from app.topics import refresh_custom_topics
from app.users import UsersConfigError, load_api_users

ALL_SOURCES = "__all__"  # sentinel for `airadar sources --reset` without an id


async def run_once() -> dict:
    """Run the pipeline once; with REQUIRE_APPROVAL it stops before the model calls."""
    try:
        result = await start_run()
    finally:
        await _refresh_topics()
    _print_run(result)
    return result


async def _refresh_topics() -> None:
    try:
        database = Database(get_settings().database_url)
        await asyncio.to_thread(database.initialize)
        await refresh_custom_topics(database)
    except Exception as exc:  # noqa: BLE001 - the topic batch must not change the main run's outcome
        print(f"专题更新失败：{type(exc).__name__}: {exc}")


async def resume_once(run_id: str | None, *, approve: bool | None = None, note: str = "") -> None:
    """Continue an interrupted run, or decide one that is paused at the approval gate."""
    settings = get_settings()
    database = Database(settings.database_url)
    await asyncio.to_thread(database.initialize)
    if not run_id:
        unfinished = await asyncio.to_thread(database.list_unfinished_runs, 5)
        if not unfinished:
            print("没有未完成的运行需要恢复。")
            return
        run_id = str(unfinished[0]["run_id"])
        others = ", ".join(str(row["run_id"]) for row in unfinished[1:])
        print(f"恢复最近的未完成运行 {run_id}（开始于 {unfinished[0]['started_at']}）" + (f"；其余未完成：{others}" if others else ""))

    snapshot = await inspect_run(run_id)
    if not snapshot.has_checkpoint:
        print(f"运行 {run_id} 没有检查点记录，无法恢复（可能是 CHECKPOINT_PATH 变更或已被清理）。")
        return
    decision = None if approve is None else {"approved": approve, "note": note, "actor": "cli"}
    if snapshot.approval is not None:
        if decision is None:
            _print_approval(snapshot.approval)
            print(
                f"运行 {run_id} 停在分析前，等待审批。批准：airadar resume {run_id} --approve；"
                "拒绝：--reject；也可以在看板「运维」页操作。"
            )
            return
    elif decision is not None:
        print(f"运行 {run_id} 没有待审批的步骤，--approve/--reject 被忽略。")
        decision = None
    if not snapshot.next:
        print(f"运行 {run_id} 已完成，无需恢复。")
        return
    if decision is None:
        # `snapshot.next` names the next superstep; everything before it is already
        # checkpointed and will not be re-executed (a node that was mid-flight re-runs).
        print(f"从检查点恢复 {run_id}：检查点显示待执行 {', '.join(snapshot.next)}，之前的节点结果直接复用（采集与分析不会重跑）")
    else:
        print(f"提交审批（{'批准' if approve else '拒绝'}）：继续运行 {run_id}")
    try:
        result = await continue_run(run_id, decision=decision)
    except RunNotFound:
        print(f"运行 {run_id} 没有检查点记录，无法恢复（可能是 CHECKPOINT_PATH 变更或已被清理）。")
        return
    except ApprovalRequired as exc:
        _print_approval(exc.approval)
        print(f"运行 {run_id} 仍在等待审批：加 --approve 或 --reject 再试一次。")
        return
    _print_run(result)


def _print_approval(payload: dict) -> None:
    print(f"待审批：{payload.get('articles', 0)} 篇候选（{payload.get('source_count', 0)} 个信源）")
    for title in payload.get("top_titles", []):
        print(f" - {title}")


def _print_run(result: dict) -> None:
    print(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] Run: {result['run_id']} → {result['status']}")
    stats = result.get("stats", {})
    llm = stats.get("llm")
    if llm:
        print(
            f"LLM: {llm['calls']} calls ({llm['failures']} failed), {llm['total_tokens']} tokens "
            f"(prompt {llm['prompt_tokens']} / completion {llm['completion_tokens']}), "
            f"{llm['latency_seconds_total']:.1f}s total, max {llm['latency_seconds_max']:.1f}s"
        )
    configured = stats.get("sources_configured")
    if configured is not None:
        parked = stats.get("sources_in_backoff", 0)
        line = f"Sources: {configured} configured, {stats.get('sources_active', configured)} fetched"
        if parked:
            line += f", {parked} in backoff（airadar sources 查看详情）"
        print(line)
    print(f"Stats: {stats}")
    if result.get("errors"):
        print(f"Warnings/errors: {len(result['errors'])}")
        for error in result["errors"][:10]:
            print(f" - {error}")
    if result.get("status") == "awaiting_approval":
        _print_approval(result.get("approval") or {})
        print(f"运行停在分析前，未消耗模型算力；批准：airadar resume {result['run_id']} --approve")
    elif result.get("status") == "rejected":
        print("运行已被拒绝，未进入分析，也没有写入事件或日报。")


async def run_schedule() -> None:
    settings = get_settings()
    interval_seconds = max(15 * 60, settings.schedule_interval_minutes * 60)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows loop; Ctrl-C still works
            loop.add_signal_handler(sig, stop.set)
    print(f"Scheduler started: one pipeline run every {interval_seconds // 60} minutes")
    unfinished = Database(settings.database_url).list_unfinished_runs(10)
    waiting = [row for row in unfinished if row.get("status") == "awaiting_approval"]
    crashed = [row for row in unfinished if row.get("status") != "awaiting_approval"]
    if waiting:
        ids = ", ".join(str(row["run_id"]) for row in waiting)
        print(f"提示：{len(waiting)} 个运行在等审批（{ids}）；审批前每轮都会跳过，不会重复采集")
    if crashed:
        ids = ", ".join(str(row["run_id"]) for row in crashed)
        print(f"提示：{len(crashed)} 个运行未正常结束（{ids}）；可用 airadar resume <run_id> 从断点恢复")
    parked = [
        row
        for row in health_report(
            Database(settings.database_url).get_source_health(),
            after_failures=settings.source_backoff_after_failures,
            backoff_seconds=settings.source_backoff_seconds,
        )
        if row["status"] == "backoff"
    ]
    if parked:
        ids = ", ".join(str(row["source_id"]) for row in parked[:5])
        print(f"提示：{len(parked)} 个信源处于退避中（{ids}）；airadar sources --reset <id> 可立即重试")
    while not stop.is_set():
        started = time.monotonic()
        try:
            waiting = [
                row
                for row in Database(settings.database_url).list_unfinished_runs(20)
                if row.get("status") == "awaiting_approval"
            ]
            if waiting:
                ids = ", ".join(str(row["run_id"]) for row in waiting)
                print(
                    f"[{datetime.now(UTC).isoformat(timespec='seconds')}] 跳过本轮：运行 {ids} 等待审批"
                    "（看板「运维」页或 airadar resume <run_id> --approve）"
                )
                await _refresh_topics()
            else:
                await run_once()
        except Exception as exc:  # noqa: BLE001 - scheduler must survive failed runs
            print(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] Run failed: {type(exc).__name__}: {exc}")
        delay = max(60.0, interval_seconds - (time.monotonic() - started))
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
        except TimeoutError:
            continue
    print("Scheduler stopped")


def sources_command(reset_source: str | None = None, reset_all: bool = False) -> None:
    """Print source health, and optionally clear counters to retry immediately."""
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()

    if reset_all:
        removed = database.reset_source_health()
        database.clear_feed_overrides()
        print(f"已清空 {removed} 条信源健康计数（含学习到的重定向地址），下一轮全部重试")
    elif reset_source:
        removed = database.reset_source_health(reset_source)
        if removed == 0:
            print(f"没有找到信源 {reset_source} 的健康记录")
            return
        database.clear_feed_overrides(reset_source)
        print(f"已清除信源 {reset_source} 的失败计数、退避与学习到的重定向地址")

    report = health_report(
        database.get_source_health(),
        after_failures=settings.source_backoff_after_failures,
        backoff_seconds=settings.source_backoff_seconds,
        overrides=database.get_feed_overrides_map(),
    )
    # Printed before the per-source table: a library that has not been refreshed at
    # all is a bigger fact than any single feed being degraded, and it is the one
    # answer an operator needs when the dashboard "hasn't changed".
    freshness = data_freshness(database, max_age_hours=settings.data_freshness_hours)
    print(f"{'⚠' if freshness['stale'] else '·'} 数据新鲜度：{freshness['message']}")
    if not report:
        print("还没有信源健康记录（先跑一次 airadar run）。")
        return
    print(f"{'SOURCE':38} {'TYPE':11} {'OK':>4} {'FAIL':>4} {'CONSEC':>6} {'AVG_MS':>8}  STATUS")
    for row in report:
        average = f"{row['avg_latency_ms']:.0f}" if row["avg_latency_ms"] is not None else "-"
        suffix = f"（{row['retry_in_seconds']}s 后重试）" if row["status"] == "backoff" else ""
        print(
            f"{row['source_id'][:38]:38} {row['source_type']:11} {row['successes']:>4} {row['failures']:>4} "
            f"{row['consecutive_failures']:>6} {average:>8}  {row['status']}{suffix}"
        )
        if row["last_error"]:
            print(f"    last_error: {str(row['last_error'])[:120]}")
        if row.get("redirect_override"):
            print(f"    redirect_override: 实际按 {row['redirect_override']} 抓取（主地址重定向所学，--reset 清除）")


def backfill_evidence(dry_run: bool = False) -> None:
    """Recompute provenance for every stored article and event.

    The tier rules are deterministic, so old rows can be upgraded in place
    without re-running collection or the model. Event scores are recomputed with
    the same formula as the pipeline (verified publishers only), otherwise the
    stored ``importance_score`` column would keep the old social-relay boost.
    """
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    policy = load_evidence_policy()
    publishers = load_publishers()

    articles: dict[str, Article] = {}
    article_updates: list[dict] = []
    article_tiers: dict[str, int] = {}
    for payload in database.list_article_payloads():
        article = Article.model_validate(payload)
        evidence = classify_article(article, policy)
        article_tiers[evidence.tier] = article_tiers.get(evidence.tier, 0) + 1
        if (
            article.evidence_tier != evidence.tier
            or tuple(article.evidence_flags) != evidence.flags
            or article.evidence_reason != evidence.reason
        ):
            article.evidence_tier = evidence.tier
            article.evidence_flags = list(evidence.flags)
            article.evidence_reason = evidence.reason
            article_updates.append(article.model_dump(mode="json"))
        articles[article.id] = article

    event_updates: list[dict] = []
    event_tiers: dict[str, int] = {}
    trusted = corroborated = 0
    for payload in database.list_event_payloads():
        event = Event.model_validate(payload)
        members = [articles[article_id] for article_id in event.article_ids if article_id in articles]
        if members:
            event = Event.model_validate(rebuild_event(payload, members, policy, publishers))
        else:
            evidence = summarize_event(members, policy, publishers)
            evidence = EventEvidence(
                "unknown",
                (),
                (),
                tuple(sorted(set(evidence.flags) | {"missing_members"})),
            )
            event.evidence_tier = evidence.tier
            event.evidence_flags = list(evidence.flags)
            event.verified_source_count = 0
            event.verified_source_owners = []
            event.corroborated = False
            event.headline_article_id = None
            event.last_trusted_at = None
        event_tiers[event.evidence_tier] = event_tiers.get(event.evidence_tier, 0) + 1
        trusted += is_trusted(event.evidence_tier)
        corroborated += event.corroborated
        event_updates.append(event.model_dump(mode="json"))

    print(f"文章 {len(articles)} 篇：需更新 {len(article_updates)} 篇")
    print("文章分级：" + "，".join(f"{tier}={article_tiers.get(tier, 0)}" for tier in ("primary", "authoritative", "social", "aggregator", "unknown")))
    print(
        f"事件 {len(event_updates)} 个：可信 {trusted} / 未证实 {len(event_updates) - trusted} / "
        f"多源印证 {corroborated}"
    )
    print("事件分级：" + "，".join(f"{tier}={event_tiers.get(tier, 0)}" for tier in ("primary", "authoritative", "social", "aggregator", "unknown")))
    if dry_run:
        print("--dry-run：未写入数据库")
        return
    changed_articles = database.update_article_payloads(article_updates)
    changed_events = database.update_event_payloads(event_updates)
    print(f"已写入：文章 {changed_articles} 篇，事件 {changed_events} 个")


def retire_sources(source_ids: list[str], *, dry_run: bool = False, force: bool = False) -> None:
    """Delete library rows left behind by sources the config no longer defines.

    Without ``--source`` this is a read-only audit: it lists what the library holds
    that ``configs/sources.yaml`` no longer does. Deleting articles alone would
    leave events claiming publishers that are gone, so every event that loses a
    member is rebuilt from the members that remain, and an event whose members all
    go is deleted together with its embeddings. Redirect overrides and failure
    counters go too — a retired source must stop appearing on the dashboard.

    Old runs are not rewritten: resuming a checkpoint from before the retirement
    would store those articles again, so retire finishes a run first.
    """
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    config = load_source_config(settings.sources_path)
    configured = {str(source.source_id) for source in build_sources(settings, config, [])}
    stored = database.count_articles_by_source()

    if not source_ids:
        candidates = sorted((name for name in stored if name not in configured), key=lambda n: (-stored[n], n))
        print(f"配置在用信源 {len(configured)} 个，库里 {len(stored)} 个 source id。")
        if not candidates:
            print("没有退役信源遗留的文章。")
            return
        print("配置里已不存在的信源（退役信源），其遗留文章：")
        for name in candidates:
            print(f"  {name:36} {stored[name]:>4} 篇")
        print("确认后用 --source 逐个指定：airadar retire --source <id> --dry-run")
        return

    unknown = [name for name in source_ids if name not in stored and name not in configured]
    if unknown:
        print("这些 id 既不在配置里、库里也没有文章（拼错了？）：" + "、".join(unknown))
    still_active = [name for name in source_ids if name in configured]
    if still_active and not force:
        print(
            "这些信源仍在 configs/sources.yaml 里，删除的只是历史文章，下次运行会重新收回来："
            + "、".join(still_active)
            + "\n确定要这么做请加 --force。"
        )
        return

    grouped = database.get_article_ids_by_sources(source_ids)
    doomed = {article_id for ids in grouped.values() for article_id in ids}
    if not doomed:
        print("没有可删除的文章。")
        return

    articles = {str(payload["id"]): Article.model_validate(payload) for payload in database.list_article_payloads()}
    policy = load_evidence_policy()
    publishers = load_publishers()

    events = [Event.model_validate(payload) for payload in database.get_event_payloads_for_articles(sorted(doomed))]
    survivors: list[dict] = []
    orphaned: list[str] = []
    tier_moves: list[tuple[str, str, str]] = []
    lost_corroboration = 0
    for event in events:
        remaining = [articles[aid] for aid in event.article_ids if aid not in doomed and aid in articles]
        if not remaining:
            orphaned.append(event.id)
            continue
        rebuilt = rebuild_event(event.model_dump(mode="json"), remaining, policy, publishers)
        if rebuilt["evidence_tier"] != event.evidence_tier:
            tier_moves.append((event.id, event.evidence_tier, rebuilt["evidence_tier"]))
        if event.corroborated and not rebuilt["corroborated"]:
            lost_corroboration += 1
        survivors.append(rebuilt)

    print(f"将删除文章 {len(doomed)} 篇：" + "，".join(f"{name}={len(ids)}" for name, ids in sorted(grouped.items())))
    print(f"受影响事件 {len(events)} 个：整条删除 {len(orphaned)} 个，按剩余成员重建 {len(survivors)} 个")
    if lost_corroboration:
        print(f"  其中 {lost_corroboration} 个失去「多源印证」（被删的成员是第二个发布方）")
    for event_id, before, after in tier_moves:
        print(f"  分级变化 {event_id[:12]}…：{before} → {after}")
    if dry_run:
        print("--dry-run：未写入数据库")
        return

    updated = database.update_event_payloads(survivors)
    database.delete_events(orphaned)
    removed = database.delete_articles(sorted(doomed))
    overrides = sum(database.clear_feed_overrides(name) for name in source_ids)
    forgotten = sum(1 for name in source_ids if database.clear_source_health(name))
    print(
        f"已删除：文章 {removed} 篇，事件 {len(orphaned)} 个；重建事件 {updated} 个；"
        f"清理重定向学习 {overrides} 条、信源健康记录 {forgotten} 条"
    )
    print("提示：更早的运行若被 resume，会把退役文章写回；回填分级请在没有旧代码运行时进行。")



def main() -> None:
    parser = argparse.ArgumentParser(prog="airadar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("run", help="Run one intelligence collection and analysis cycle")
    subparsers.add_parser("schedule", help="Run the pipeline on SCHEDULE_INTERVAL_MINUTES until stopped")
    resume = subparsers.add_parser("resume", help="Resume an interrupted run, or decide a paused one")
    resume.add_argument("run_id", nargs="?", default=None, help="Run id to resume (default: newest unfinished run)")
    decision = resume.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true", help="Approve a run paused at the analysis gate")
    decision.add_argument("--reject", action="store_true", help="Reject a paused run: it ends before analysis")
    resume.add_argument("--note", default="", help="Note stored with the approval decision")
    sources = subparsers.add_parser("sources", help="Show per-source health, failures and backoff state")
    sources.add_argument(
        "--reset",
        metavar="SOURCE_ID",
        nargs="?",
        const=ALL_SOURCES,
        default=None,
        help="Clear counters so backoff stops (one source id, or all sources when the id is omitted)",
    )
    backfill = subparsers.add_parser(
        "backfill-evidence", help="Recompute stored article/event provenance tiers (one-off)"
    )
    backfill.add_argument("--dry-run", action="store_true", help="Report the change without writing")
    retire = subparsers.add_parser(
        "retire",
        help="Delete articles/events left by sources the config no longer defines",
    )
    retire.add_argument(
        "--source",
        dest="sources",
        action="append",
        default=[],
        metavar="SOURCE_ID",
        help="Source to retire (repeatable); without it, only list what the library holds that the config dropped",
    )
    retire.add_argument("--dry-run", action="store_true", help="Report the change without writing")
    retire.add_argument(
        "--force",
        action="store_true",
        help="Also accept a source that is still in configs/sources.yaml (history only; the next run re-collects it)",
    )
    serve = subparsers.add_parser("serve", help="Start the HTTP API and dashboard")
    serve.add_argument("--host", default=None, help="default: API_HOST setting (127.0.0.1; use 0.0.0.0 to expose)")
    serve.add_argument("--port", type=int, default=None, help="default: API_PORT setting (8000)")
    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_once())
    elif args.command == "schedule":
        asyncio.run(run_schedule())
    elif args.command == "resume":
        approve = True if args.approve else False if args.reject else None
        asyncio.run(resume_once(args.run_id, approve=approve, note=args.note))
    elif args.command == "sources":
        if args.reset == ALL_SOURCES:
            sources_command(reset_all=True)
        elif args.reset:
            sources_command(reset_source=args.reset)
        else:
            sources_command()
    elif args.command == "backfill-evidence":
        backfill_evidence(dry_run=args.dry_run)
    elif args.command == "retire":
        retire_sources(args.sources, dry_run=args.dry_run, force=args.force)
    elif args.command == "serve":
        settings = get_settings()
        try:
            users = load_api_users()
        except UsersConfigError as exc:
            print(f"错误：{exc}")
            raise SystemExit(1)
        host = args.host or settings.api_host
        port = args.port or settings.api_port
        if users:
            viewers = sum(1 for user in users if user.role == "viewer")
            print(f"用户令牌：{len(users)} 个（{viewers} 个只读），配置在 {settings.users_config}")
        if host not in {"127.0.0.1", "localhost", "::1"}:
            if settings.api_token:
                print(f"注意：绑定 {host}，API 已启用令牌保护（API_TOKEN），看板首次打开需要输入令牌")
            else:
                print(
                    f"警告：绑定 {host} 会把无鉴权的 API 与看板暴露到网络上"
                    "（POST /api/v1/runs 任何人都能调）；设 API_TOKEN 可要求令牌"
                )
        uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
