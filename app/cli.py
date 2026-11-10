import argparse
import asyncio
import contextlib
import signal
import time
from datetime import UTC, datetime
from uuid import uuid4

import uvicorn

from app.config import get_settings
from app.graph.workflow import get_graph, run_config
from app.sources.health import health_report
from app.storage.database import Database

ALL_SOURCES = "__all__"  # sentinel for `airadar sources --reset` without an id


async def run_once() -> None:
    settings = get_settings()
    Database(settings.database_url).initialize()
    run_id = uuid4().hex[:16]
    started_at = datetime.now(UTC).isoformat()
    # The run row is written before the graph starts so a crashed run stays discoverable.
    Database(settings.database_url).begin_run(run_id, started_at)
    result = await get_graph().ainvoke(
        {"run_id": run_id, "started_at": started_at, "articles": [], "events": [], "errors": [], "stats": {}},
        run_config(run_id),
    )
    _print_run(run_id, result)


async def resume_once(run_id: str | None) -> None:
    """Continue an interrupted run from its last completed node."""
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

    graph = get_graph()
    config = run_config(run_id)
    state = await graph.aget_state(config)
    if not state.values:
        print(f"运行 {run_id} 没有检查点记录，无法恢复（可能是 CHECKPOINT_PATH 变更或已被清理）。")
        return
    pending = list(state.next or ())
    if not pending:
        print(f"运行 {run_id} 已完成，无需恢复。")
        return
    # `state.next` names the next superstep; everything before it is already checkpointed
    # and will not be re-executed (a node that was mid-flight when the process died re-runs).
    print(f"从检查点恢复 {run_id}：检查点显示待执行 {', '.join(pending)}，之前的节点结果直接复用（采集与分析不会重跑）")
    result = await graph.ainvoke(None, config)
    _print_run(run_id, result)


def _print_run(run_id: str, result: dict) -> None:
    print(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] Run: {run_id}")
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


async def run_schedule() -> None:
    settings = get_settings()
    interval_seconds = max(15 * 60, settings.schedule_interval_minutes * 60)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows loop; Ctrl-C still works
            loop.add_signal_handler(sig, stop.set)
    print(f"Scheduler started: one pipeline run every {interval_seconds // 60} minutes")
    unfinished = Database(settings.database_url).list_unfinished_runs(3)
    if unfinished:
        ids = ", ".join(str(row["run_id"]) for row in unfinished)
        print(f"提示：{len(unfinished)} 个运行未正常结束（{ids}）；可用 airadar resume <run_id> 从断点恢复")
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
        print(f"已清空 {database.reset_source_health()} 条信源健康计数，下一轮全部重试")
    elif reset_source:
        removed = database.reset_source_health(reset_source)
        if removed == 0:
            print(f"没有找到信源 {reset_source} 的健康记录")
            return
        print(f"已清除信源 {reset_source} 的失败计数与退避")

    report = health_report(
        database.get_source_health(),
        after_failures=settings.source_backoff_after_failures,
        backoff_seconds=settings.source_backoff_seconds,
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="airadar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("run", help="Run one intelligence collection and analysis cycle")
    subparsers.add_parser("schedule", help="Run the pipeline on SCHEDULE_INTERVAL_MINUTES until stopped")
    resume = subparsers.add_parser("resume", help="Resume an interrupted run from its last completed node")
    resume.add_argument("run_id", nargs="?", default=None, help="Run id to resume (default: newest unfinished run)")
    sources = subparsers.add_parser("sources", help="Show per-source health, failures and backoff state")
    sources.add_argument(
        "--reset",
        metavar="SOURCE_ID",
        nargs="?",
        const=ALL_SOURCES,
        default=None,
        help="Clear counters so backoff stops (one source id, or all sources when the id is omitted)",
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
        asyncio.run(resume_once(args.run_id))
    elif args.command == "sources":
        if args.reset == ALL_SOURCES:
            sources_command(reset_all=True)
        elif args.reset:
            sources_command(reset_source=args.reset)
        else:
            sources_command()
    elif args.command == "serve":
        settings = get_settings()
        host = args.host or settings.api_host
        port = args.port or settings.api_port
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
