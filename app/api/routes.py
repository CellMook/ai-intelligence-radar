from datetime import UTC

from fastapi import APIRouter, HTTPException, Query

from app.config import get_settings
from app.graph.workflow import radar_graph
from app.storage.database import Database

router = APIRouter()


def _db() -> Database:
    database = Database(get_settings().database_url)
    database.initialize()
    return database


@router.get("/health")
async def health():
    try:
        return {"status": "ok", **_db().health()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc


@router.get("/articles")
async def articles(limit: int = Query(default=50, ge=1, le=500)):
    return {"items": _db().list_articles(limit=limit)}


@router.get("/events")
async def events(limit: int = Query(default=50, ge=1, le=500)):
    return {"items": _db().list_events(limit=limit)}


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


@router.post("/runs")
async def run_once():
    from datetime import datetime
    from uuid import uuid4

    run_id = uuid4().hex[:16]
    started_at = datetime.now(UTC).isoformat()
    try:
        result = await radar_graph.ainvoke(
            {"run_id": run_id, "started_at": started_at, "articles": [], "events": [], "errors": [], "stats": {}}
        )
        return {
            "run_id": run_id,
            "stats": result.get("stats", {}),
            "errors": result.get("errors", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Workflow failed: {exc}") from exc
