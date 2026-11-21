"""Backoff decision and reporting for the source_health counters.

Shared by the collect node (should this source be fetched?), the API and the CLI
so that "is this source in backoff" is answered one way everywhere.
"""

from datetime import UTC, datetime
from typing import Any


def collection_coverage(results: Any) -> dict[str, int] | None:
    """A run with a valid but empty response still covered that source."""
    if not isinstance(results, list):
        return None
    return {
        "configured": len(results),
        "succeeded": sum(isinstance(row, dict) and row.get("status") == "ok" for row in results),
        "failed": sum(isinstance(row, dict) and row.get("status") == "error" for row in results),
        "backoff": sum(isinstance(row, dict) and row.get("status") == "backoff" for row in results),
    }


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def backoff_seconds_left(
    row: dict[str, Any] | None,
    *,
    after_failures: int,
    backoff_seconds: int,
    now: datetime | None = None,
) -> int | None:
    """Seconds until this source should be tried again, or None when it is due now."""
    if after_failures <= 0 or backoff_seconds <= 0:
        return None
    if not row or row["consecutive_failures"] < after_failures:
        return None
    failed_at = _parse_timestamp(row.get("last_failure_at"))
    if failed_at is None:
        return None
    remaining = (failed_at.timestamp() + backoff_seconds) - (now or datetime.now(UTC)).timestamp()
    return int(remaining) if remaining > 1 else None


def health_report(
    rows: list[dict[str, Any]],
    *,
    after_failures: int,
    backoff_seconds: int,
    now: datetime | None = None,
    overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Counters plus a derived status an operator (or the dashboard) can act on.

    ``overrides`` maps source id to a learned feed_overrides row, so an operator
    can see that a feed is being fetched from a self-healed address.
    """
    now = now or datetime.now(UTC)
    report: list[dict[str, Any]] = []
    for row in rows:
        wait = backoff_seconds_left(row, after_failures=after_failures, backoff_seconds=backoff_seconds, now=now)
        if wait:
            status = "backoff"
        elif row["consecutive_failures"] >= after_failures:
            status = "due"  # backoff expired: the next run will retry it
        elif row["consecutive_failures"] > 0:
            status = "degraded"
        else:
            status = "healthy"
        entry = dict(row)
        entry["status"] = status
        entry["retry_in_seconds"] = wait or 0
        entry["backoff_after_failures"] = after_failures
        entry["backoff_seconds"] = backoff_seconds
        override = (overrides or {}).get(str(row["source_id"]))
        entry["redirect_override"] = str(override["feed_url"]) if override else None
        report.append(entry)
    return report
