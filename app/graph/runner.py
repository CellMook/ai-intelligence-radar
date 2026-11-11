"""Run lifecycle: start, pause at the approval gate, resume, reject.

The CLI, the scheduler and the API all go through here so the `runs` table and the
LangGraph checkpoint cannot disagree about whether a run is running, waiting for a
human, finished or rejected. The checkpoint stays the source of truth for what has
executed; the `runs` row is the index the dashboard and `airadar resume` read.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from app.config import get_settings
from app.graph.workflow import get_graph, run_config
from app.storage.database import Database

AWAITING_APPROVAL = "awaiting_approval"
REJECTED = "rejected"


class RunNotFound(LookupError):
    """No checkpoint for this thread (wrong id, or CHECKPOINT_PATH changed)."""


class ApprovalRequired(RuntimeError):
    """The run is paused at the approval gate and needs a decision."""

    def __init__(self, run_id: str, approval: dict[str, Any]) -> None:
        super().__init__(f"run {run_id} is waiting for approval")
        self.run_id = run_id
        self.approval = approval


@dataclass
class RunSnapshot:
    run_id: str
    has_checkpoint: bool
    next: tuple[str, ...]
    approval: dict[str, Any] | None
    stats: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)


# One decision at a time per run inside this process: two dashboard clicks must not
# resume the same checkpoint twice. The timer and the API are separate processes, but
# only a human can resume, so this covers the realistic race.
_locks: dict[str, asyncio.Lock] = {}


def _lock(run_id: str) -> asyncio.Lock:
    lock = _locks.get(run_id)
    if lock is None:
        lock = _locks[run_id] = asyncio.Lock()
    return lock


def initial_state(run_id: str, started_at: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "started_at": started_at,
        "articles": [],
        "events": [],
        "errors": [],
        "stats": {},
    }


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {"value": value}


def pending_approval(result: dict[str, Any]) -> dict[str, Any] | None:
    """The interrupt payload from an `ainvoke` result, or None when the run did not pause."""
    interrupts = result.get("__interrupt__") or ()
    if not interrupts:
        return None
    return _as_dict(getattr(interrupts[0], "value", interrupts[0]))


def _state_approval(state: Any) -> dict[str, Any] | None:
    """The interrupt a paused checkpoint is waiting on, read from a StateSnapshot."""
    for task in state.tasks or ():
        for item in getattr(task, "interrupts", ()) or ():
            return _as_dict(getattr(item, "value", item))
    return None


def record_outcome(database: Database, run_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """Write the pause/finish transition and return one shape for CLI, API and dashboard."""
    stats = dict(result.get("stats") or {})
    errors = list(result.get("errors") or [])
    approval = pending_approval(result)
    if approval is not None:
        stats["approval"] = {**approval, "status": "pending"}
        database.patch_run(run_id, status=AWAITING_APPROVAL, stats=stats)
        return {
            "run_id": run_id,
            "status": AWAITING_APPROVAL,
            "approval": approval,
            "stats": stats,
            "errors": errors,
        }
    decision = stats.get("approval") or {}
    if decision.get("approved") is False:
        # Rejected before analysis: nothing was persisted, so close the row here.
        database.patch_run(run_id, status=REJECTED, stats=stats, finish=True)
        return {"run_id": run_id, "status": REJECTED, "approval": decision, "stats": stats, "errors": errors}
    status = "completed_with_errors" if errors else "completed"
    return {"run_id": run_id, "status": status, "approval": decision or None, "stats": stats, "errors": errors}


async def start_run() -> dict[str, Any]:
    """Run the pipeline once, stopping at the approval gate when it is enabled."""
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    run_id = uuid4().hex[:16]
    started_at = datetime.now(UTC).isoformat()
    database.begin_run(run_id, started_at)
    async with _lock(run_id):
        result = await get_graph().ainvoke(initial_state(run_id, started_at), run_config(run_id))
    return record_outcome(database, run_id, result)


async def inspect_run(run_id: str) -> RunSnapshot:
    """Read the checkpoint without executing anything (used for messages and decisions)."""
    state = await get_graph().aget_state(run_config(run_id))
    values = state.values or {}
    return RunSnapshot(
        run_id=run_id,
        has_checkpoint=bool(values),
        next=tuple(state.next or ()),
        approval=_state_approval(state),
        stats=dict(values.get("stats") or {}),
        errors=list(values.get("errors") or []),
    )


async def continue_run(run_id: str, *, decision: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resume a crashed run, or decide a paused one.

    A paused run is never resumed implicitly: without `decision` this raises
    ApprovalRequired, because resuming would silently spend the model time the gate
    exists to protect.
    """
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    graph = get_graph()
    config = run_config(run_id)
    async with _lock(run_id):
        state = await graph.aget_state(config)
        if not state.values:
            raise RunNotFound(run_id)
        pending = _state_approval(state)
        if pending is not None and decision is None:
            raise ApprovalRequired(run_id, pending)
        if pending is None and decision is not None:
            raise ValueError(f"run {run_id} is not waiting for approval")
        if not state.next:
            values = state.values or {}
            return {
                "run_id": run_id,
                "status": "finished",
                "approval": (values.get("stats") or {}).get("approval"),
                "stats": dict(values.get("stats") or {}),
                "errors": list(values.get("errors") or []),
            }
        database.patch_run(run_id, status="running")
        result = await graph.ainvoke(
            Command(resume=decision) if decision is not None else None, config
        )
    return record_outcome(database, run_id, result)
