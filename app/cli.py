import argparse
import asyncio
import contextlib
import signal
import time
from datetime import UTC, datetime
from uuid import uuid4

import uvicorn

from app.config import get_settings
from app.graph.workflow import radar_graph
from app.storage.database import Database


async def run_once() -> None:
    settings = get_settings()
    Database(settings.database_url).initialize()
    run_id = uuid4().hex[:16]
    started_at = datetime.now(UTC).isoformat()
    result = await radar_graph.ainvoke(
        {"run_id": run_id, "started_at": started_at, "articles": [], "events": [], "errors": [], "stats": {}}
    )
    print(f"[{datetime.now(UTC).isoformat(timespec='seconds')}] Run: {run_id}")
    stats = result.get("stats", {})
    llm = stats.get("llm")
    if llm:
        print(
            f"LLM: {llm['calls']} calls ({llm['failures']} failed), {llm['total_tokens']} tokens "
            f"(prompt {llm['prompt_tokens']} / completion {llm['completion_tokens']}), "
            f"{llm['latency_seconds_total']:.1f}s total, max {llm['latency_seconds_max']:.1f}s"
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="airadar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("run", help="Run one intelligence collection and analysis cycle")
    subparsers.add_parser("schedule", help="Run the pipeline on SCHEDULE_INTERVAL_MINUTES until stopped")
    serve = subparsers.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_once())
    elif args.command == "schedule":
        asyncio.run(run_schedule())
    elif args.command == "serve":
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
