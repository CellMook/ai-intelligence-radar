"""Is the library actually being refreshed?

Source health answers "is this feed failing". Nothing answered the bigger failure
mode: **the pipeline itself never ran** — a systemd timer whose service cannot
exec (status=203/EXEC) fired every six hours for four days and the dashboard kept
showing the last good data as if nothing had happened. A stale library looks
exactly like a quiet news cycle, so the age of the last successful run has to be
part of the product, not something an operator discovers by reading journald.
"""

from datetime import UTC, datetime
from typing import Any

from app.storage.database import parse_run_time


def _format_age(age_hours: float) -> str:
    if age_hours < 1:
        return f"{age_hours * 60:.0f} 分钟"
    return f"{age_hours:.1f} 小时"


def data_freshness(
    database: Any,
    *,
    max_age_hours: float,
    now: datetime | None = None,
    unfinished_count: int | None = None,
) -> dict[str, Any]:
    """How old the newest successful run is, and whether that is out of bounds.

    `state` is the machine-readable verdict (`ok` / `stale` / `never_ran`); the
    dashboard turns `stale` into a red banner. `unfinished_count` is included by
    callers because a run in flight (or paused at the approval gate) explains an
    age that would otherwise look alarming.
    """
    moment = now or datetime.now(UTC)
    latest = database.get_latest_finished_run()
    if unfinished_count is None:
        unfinished_count = len(database.list_unfinished_runs(limit=20))
    finished_at = parse_run_time(latest.get("finished_at")) if latest else None

    if latest is None or finished_at is None:
        state = "never_ran"
        age_hours: float | None = None
        message = "库里没有任何成功完成的运行——流水线可能从没跑过，或每次都失败了"
    else:
        age_hours = max(0.0, (moment - finished_at).total_seconds() / 3600)
        state = "stale" if age_hours > max_age_hours else "ok"
        message = (
            f"最近一次成功运行在 {_format_age(age_hours)}前（阈值 {max_age_hours:g} 小时）"
            f"（{latest.get('run_id', '')[:12]}…，{latest.get('status', '')}）"
        )
        if state == "stale":
            message += "：定时任务可能没跑成，查 systemctl status airadar-run.timer 与 journalctl -u airadar-run.service"

    if unfinished_count:
        message += f"；另有 {unfinished_count} 个未完成的运行（正在执行或停在审批门）"

    return {
        "state": state,
        "stale": state != "ok",
        "age_hours": round(age_hours, 2) if age_hours is not None else None,
        "max_age_hours": max_age_hours,
        "last_run_id": latest.get("run_id") if latest else None,
        "last_run_status": latest.get("status") if latest else None,
        "last_finished_at": latest.get("finished_at") if latest else None,
        "last_run_errors": latest.get("error_count") if latest else None,
        "unfinished_runs": unfinished_count,
        "message": message,
    }
