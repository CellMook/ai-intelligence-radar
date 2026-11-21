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
    """Report the age of effective collection and coverage of the last attempt."""
    moment = now or datetime.now(UTC)
    latest, attempt = database.get_latest_finished_runs()
    coverage = attempt["coverage"] if attempt else None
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

    if coverage is not None and coverage["succeeded"] == 0:
        state = "no_coverage"
        message = "最近一轮没有成功采集的信源"
        if age_hours is not None:
            message += f"，距上次有效采集 {_format_age(age_hours)}"
    elif coverage is not None and coverage["succeeded"] < coverage["configured"]:
        message += f"；最近一轮信源成功 {coverage['succeeded']}/{coverage['configured']}"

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
        "last_attempt_at": attempt.get("finished_at") if attempt else None,
        "coverage": coverage,
        "unfinished_runs": unfinished_count,
        "message": message,
    }
