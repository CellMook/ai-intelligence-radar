import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.breakouts import current_breakouts
from app.config import get_settings
from app.freshness import data_freshness
from app.graph.nodes import normalize_url
from app.graph.runner import ApprovalRequired, RunNotFound, continue_run, start_run
from app.sources.aihot import aihot_snapshot
from app.sources.health import health_report
from app.storage.database import Database
from app.topics import TOPICS, TopicInput, cached_topic, topic_options
from app.users import load_api_users

router = APIRouter()


def _db() -> Database:
    database = Database(get_settings().database_url)
    database.initialize()
    return database


def _principal(request: Request) -> tuple[str, str]:
    return getattr(request.state, "principal", None) or ("anonymous", "admin")


class ApprovalDecision(BaseModel):
    """A human decision at the model-spend gate. Omitting the body means approve."""

    approved: bool = True
    note: str = ""


@router.get("/health")
async def health():
    """Liveness plus whether the API is token-protected (the dashboard shows a token box on demand)."""
    settings = get_settings()
    auth_required = bool(settings.api_token) or bool(load_api_users())
    try:
        database = _db()
        # `freshness` belongs here rather than in a dedicated endpoint: it is the
        # answer to "is this dashboard alive or just showing yesterday?", and the
        # dashboard already calls health before anything needs a token.
        return {
            "status": "ok",
            "auth_required": auth_required,
            **database.health(),
            "freshness": data_freshness(database, max_age_hours=settings.data_freshness_hours),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc


@router.get("/whoami")
async def whoami(request: Request):
    """Who the caller's token maps to: name plus role (viewer tokens cannot mutate)."""
    name, role = _principal(request)
    return {"name": name, "role": role}


@router.get("/evaluation")
def evaluation():
    """Latest `scripts/evaluate.py` report, for the dashboard's 评测 tab.

    A missing report is a normal state on a fresh checkout, so it answers
    `available: false` instead of 404 and the dashboard shows how to generate it.
    """
    settings = get_settings()
    path = settings.eval_report_file
    try:
        modified_at = path.stat().st_mtime
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"available": False, "path": settings.eval_report_path, "modified_at": None, "report": None}
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Cannot read evaluation report: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="Evaluation report is not a JSON object")
    return {
        "available": True,
        "path": settings.eval_report_path,
        "modified_at": datetime.fromtimestamp(modified_at, UTC).isoformat(timespec="seconds"),
        "report": payload,
    }


@router.get("/articles")
async def articles(limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0)):
    page = _db()
    items = page.list_articles(limit=limit, offset=offset)
    return {"items": items, "total": page.count_articles(), "offset": offset, "limit": limit}


@router.get("/events")
async def events(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    sort: Literal["importance", "recent"] = Query(default="importance"),
    q: str | None = Query(default=None, min_length=1, max_length=200),
    category: str | None = Query(default=None, max_length=80),
    tier: Literal[
        "trusted", "unverified", "primary", "authoritative", "social", "aggregator", "unknown"
    ]
    | None = Query(default=None),
    hours: int | None = Query(default=None, ge=1, le=168),
):
    """Events for the dashboard: ranked by importance, or newest first for a timeline.

    ``q``, ``category`` and ``tier`` filter server-side so search covers the whole
    table, not just the loaded page. ``tier=trusted`` means official first-party or
    authoritative media; ``tier=unverified`` is everything else (including events
    stored before tiering existed). ``total`` is the filtered count (pagination runs
    over the filtered set) and ``library_total`` the unfiltered one.
    """
    page = _db()
    since = (datetime.now(UTC) - timedelta(hours=hours)).isoformat() if hours else None
    items = page.list_events(limit=limit, sort=sort, offset=offset, q=q, category=category, tier=tier, since=since)
    headline_ids = [event["headline_article_id"] for event in items if event.get("headline_article_id")]
    headlines = page.get_article_payloads(headline_ids)
    return {
        "items": items,
        "headline_urls": {
            event["id"]: normalize_url(headlines[event["headline_article_id"]]["url"])
            for event in items if event.get("headline_article_id") in headlines
        },
        "total": page.count_events(q=q, category=category, tier=tier, since=since),
        "library_total": page.count_events(),
        "categories": page.event_category_counts(q=q, tier=tier, since=since),
        "tiers": page.event_tier_counts(q=q, category=category, since=since),
        "offset": offset,
        "limit": limit,
    }


@router.get("/events/{event_id}")
def event_detail(event_id: str):
    database = _db()
    event = database.get_event_payload(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    member_ids = list(dict.fromkeys(event.get("article_ids") or []))
    articles = database.get_article_payloads(member_ids)
    return {"event": event, "articles": [articles[article_id] for article_id in member_ids if article_id in articles]}


@router.get("/breakouts")
def breakouts():
    return current_breakouts(_db())


@router.get("/aihot/selected")
def external_selection():
    if not get_settings().aihot_enabled:
        return {"enabled": False, "items": []}
    return aihot_snapshot(_db())


@router.get("/topics")
def topics():
    return {"items": topic_options(_db())}


@router.get("/topics/{topic_id}")
async def topic(topic_id: str):
    report = await cached_topic(await asyncio.to_thread(_db), topic_id)
    if report is None:
        raise HTTPException(status_code=404, detail="专题不存在")
    return report


@router.post("/topics/{topic_id}/refresh")
async def refresh_topic(topic_id: str):
    report = await cached_topic(await asyncio.to_thread(_db), topic_id, trigger="manual")
    if report is None:
        raise HTTPException(status_code=404, detail="专题不存在或配置已更改，请重新加载")
    return report


def _save_topic(topic_id: str, definition: TopicInput, *, creating: bool) -> dict:
    if topic_id in TOPICS:
        raise HTTPException(status_code=409, detail="预设专题不可修改")
    saved = _db().save_custom_topic(
        topic_id, definition.name, definition.repo, definition.keywords, uuid4().hex, creating=creating,
    )
    if not saved:
        raise HTTPException(status_code=404, detail="专题不存在")
    return {"id": topic_id, **definition.model_dump(), "preset": False}


@router.post("/topics", status_code=201)
def create_topic(definition: TopicInput):
    return _save_topic(f"custom-{uuid4().hex}", definition, creating=True)


@router.put("/topics/{topic_id}")
def update_topic(topic_id: str, definition: TopicInput):
    return _save_topic(topic_id, definition, creating=False)


@router.delete("/topics/{topic_id}", status_code=204)
def delete_topic(topic_id: str):
    if topic_id in TOPICS:
        raise HTTPException(status_code=409, detail="预设专题不可删除")
    if not _db().delete_custom_topic(topic_id):
        raise HTTPException(status_code=404, detail="专题不存在")


@router.get("/stream")
async def stream(request: Request):
    """Server-sent events: an ``update`` frame whenever dashboard data changed.

    The dashboard re-fetches its JSON endpoints on each frame rather than
    receiving row-level deltas: simple, and it keeps the stream correct for runs
    started in *other* processes (timers, CLI), which this process never sees
    in memory. The cost is ``stream_poll_seconds`` of staleness and one cheap
    aggregate query per connected client per poll.
    """
    settings = get_settings()
    database = _db()
    poll = max(0.5, settings.stream_poll_seconds)

    async def frames():
        seen: dict[str, object] | None = None
        while True:
            if await request.is_disconnected():
                return
            fingerprint = await asyncio.to_thread(database.change_fingerprint)
            if fingerprint != seen:
                yield f"event: update\ndata: {json.dumps(fingerprint, ensure_ascii=False)}\n\n"
                seen = fingerprint
            else:
                yield ": ping\n\n"  # keeps proxies from closing an idle stream
            await asyncio.sleep(poll)

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no"},  # nginx: no buffering
    )


@router.get("/runs")
async def runs(limit: int = Query(default=20, ge=1, le=200)):
    return {"items": _db().list_runs(limit=limit)}


@router.get("/briefs")
async def briefs(limit: int = Query(default=20, ge=1, le=200)):
    return {"items": _db().list_briefs(limit=limit)}


@router.get("/briefs/latest")
async def latest_brief():
    brief = _db().get_latest_brief()
    if brief is None:
        raise HTTPException(status_code=404, detail="No brief generated yet")
    return brief


@router.get("/briefs/{brief_date}")
async def brief_by_date(brief_date: str):
    """One brief by its date label, so the dashboard can page through history."""
    brief = _db().get_brief(brief_date)
    if brief is None:
        raise HTTPException(status_code=404, detail=f"No brief for {brief_date}")
    return brief


@router.post("/runs")
async def run_once():
    try:
        return await start_run()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Workflow failed: {exc}") from exc


@router.get("/runs/unfinished")
def unfinished_runs(limit: int = 10):
    """Runs that never recorded an end: crashed ones, and runs paused for approval."""
    return _db().list_unfinished_runs(limit)


@router.post("/runs/{run_id}/resume")
async def resume_run(run_id: str):
    """Continue a crashed run. A paused run is refused: it needs an explicit decision."""
    try:
        result = await continue_run(run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=f"No checkpoint found for run {run_id}") from exc
    except ApprovalRequired as exc:
        raise HTTPException(
            status_code=409,
            detail={"message": f"Run {run_id} is waiting for approval", "approval": exc.approval},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {**result, "resumed": result["status"] != "finished"}


@router.post("/runs/{run_id}/approval")
async def approve_run(run_id: str, request: Request, decision: ApprovalDecision | None = None):
    """Approve or reject the pending gate; approving continues the run inside this request.

    The deciding principal is recorded with the gate ("who approved this"), so a viewer
    can never be the audit entry — the middleware already refused their write.
    """
    choice = decision or ApprovalDecision()
    name, _role = _principal(request)
    try:
        result = await continue_run(
            run_id, decision={"approved": choice.approved, "note": choice.note, "actor": name}
        )
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=f"No checkpoint found for run {run_id}") from exc
    except ApprovalRequired as exc:  # pragma: no cover - a decision was supplied
        raise HTTPException(
            status_code=409, detail={"message": "approval still pending", "approval": exc.approval}
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {**result, "resumed": result["status"] != "finished"}


@router.get("/sources/health")
def sources_health():
    """Per-source counters plus the backoff decision the collect node will apply."""
    settings = get_settings()
    database = _db()
    report = health_report(
        database.get_source_health(),
        after_failures=settings.source_backoff_after_failures,
        backoff_seconds=settings.source_backoff_seconds,
        overrides=database.get_feed_overrides_map(),
    )
    return {
        "items": report,
        "summary": {
            "sources": len(report),
            "healthy": sum(1 for row in report if row["status"] == "healthy"),
            "degraded": sum(1 for row in report if row["status"] == "degraded"),
            "backoff": sum(1 for row in report if row["status"] == "backoff"),
            "due": sum(1 for row in report if row["status"] == "due"),
        },
    }


@router.post("/sources/reset")
def reset_sources(source_id: str | None = Query(default=None)):
    """Drop health counters (and learned feed redirects) so the next run starts fresh."""
    database = _db()
    removed = database.reset_source_health(source_id)
    database.clear_feed_overrides(source_id)
    if source_id and removed == 0:
        raise HTTPException(status_code=404, detail=f"No health record for source {source_id}")
    return {"reset_sources": removed}
