"""Refresh one private snapshot of AIHOT's public editorial selection."""

import asyncio
import json
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.sources.client import source_client
from app.storage.database import Database

ENDPOINT = "https://aihot.news/api/v1/items"
WINDOW = {"mode": "selected", "window": "24h", "limit": 40}
MAX_AGE_SECONDS = 24 * 60 * 60


def _retry_delay(value: str, now: float) -> float:
    try:
        if value.isdecimal():
            return max(60, int(value))
        return max(60, parsedate_to_datetime(value).timestamp() - now)
    except (ValueError, TypeError, OverflowError):
        return 15 * 60


def _items(payload: Any) -> list[dict[str, Any]]:
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise TypeError("AIHOT response is missing items")
    fields = ("id", "title", "originalTitle", "summary", "source", "links", "attribution", "publishedAt", "discoveredAt", "category")
    valid = [
        {field: item.get(field) for field in fields}
        for item in items[:40]
        if isinstance(item, dict) and isinstance(item.get("id"), str) and isinstance(item.get("title"), str)
    ]
    if items and not valid:
        raise ValueError("AIHOT response contains no usable items")
    return list({item["id"]: item for item in valid}.values())


async def refresh_aihot(database: Database, *, timeout: float) -> None:
    now = time.time()
    claimed = await asyncio.to_thread(database.claim_aihot_refresh, now, now - MAX_AGE_SECONDS)
    if not claimed:
        return
    snapshot = await asyncio.to_thread(database.get_aihot_snapshot)
    etag = snapshot.get("etag") if snapshot else None
    headers = {"User-Agent": "aihot-api/2.0.0 AI-Intelligence-Radar"}
    if etag:
        headers["If-None-Match"] = etag
    try:
        async with source_client(timeout=min(timeout, 25)) as client:
            response = await client.get(ENDPOINT, params=WINDOW, headers=headers)
        if response.status_code == 304 and etag:
            await asyncio.to_thread(database.finish_aihot_refresh, time.time())
            return
        response.raise_for_status()
        items = _items(response.json())
        await asyncio.to_thread(database.finish_aihot_refresh, time.time(), etag=response.headers.get("etag"), items=items)
    except (httpx.HTTPError, TypeError, ValueError) as error:
        retry = _retry_delay(response.headers.get("Retry-After", ""), time.time()) if isinstance(error, httpx.HTTPStatusError) else 900
        message = f"HTTP {response.status_code}" if isinstance(error, httpx.HTTPStatusError) else type(error).__name__
        await asyncio.to_thread(database.finish_aihot_refresh, time.time(), error=message, retry_seconds=retry)


def aihot_snapshot(database: Database) -> dict[str, Any]:
    snapshot = database.get_aihot_snapshot() or {}
    saved_at = snapshot.get("saved_at")
    recent = saved_at is not None and time.time() - saved_at < MAX_AGE_SECONDS
    return {
        "enabled": True,
        "items": json.loads(snapshot["items"]) if recent else [],
        "updated_at": datetime.fromtimestamp(saved_at, UTC).isoformat() if saved_at is not None else None,
        "stale": not recent,
        "error": snapshot.get("error"),
    }
