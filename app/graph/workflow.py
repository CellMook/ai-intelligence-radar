"""Graph wiring plus durable checkpointing.

The checkpointer is what makes a pipeline run resumable: LangGraph stores the
state after every node in SQLite, so a process that dies mid-run (model endpoint
down, host reboot, Ctrl-C in the scheduler) can be continued from the last
completed node instead of collecting and analysing everything again.
"""

import sqlite3
import threading
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.checkpoint import ThreadedSqliteSaver
from app.graph.nodes import (
    analyze_node,
    approve_node,
    brief_node,
    cluster_node,
    collect_node,
    filter_node,
    normalize_articles,
    persist_node,
    route_after_approval,
)
from app.graph.state import RadarState


def normalize_node(state: RadarState) -> dict:
    articles = normalize_articles(state.get("articles", []))
    stats = dict(state.get("stats", {}))
    stats["normalized_articles"] = len(articles)
    return {"articles": articles, "stats": stats}


def build_graph(checkpointer: Any | None = None):
    builder = StateGraph(RadarState)
    builder.add_node("collect", collect_node)
    builder.add_node("normalize", normalize_node)
    builder.add_node("filter", filter_node)
    builder.add_node("approve", approve_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("cluster", cluster_node)
    builder.add_node("persist", persist_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "collect")
    builder.add_edge("collect", "normalize")
    builder.add_edge("normalize", "filter")
    builder.add_edge("filter", "approve")
    builder.add_conditional_edges(
        "approve", route_after_approval, {"analyze": "analyze", END: END}
    )
    builder.add_edge("analyze", "cluster")
    builder.add_edge("cluster", "persist")
    builder.add_edge("persist", "brief")
    builder.add_edge("brief", END)
    return builder.compile(checkpointer=checkpointer)


_graph_cache: dict[str, Any] = {}
_graph_lock = threading.Lock()


def checkpoint_path() -> Path:
    configured = Path(get_settings().checkpoint_path)
    if configured.is_absolute():
        return configured
    return Path(__file__).resolve().parent.parent.parent / configured


def clear_graph_cache() -> None:
    """Drop compiled graphs (used by tests after changing checkpoint settings)."""
    with _graph_lock:
        _graph_cache.clear()


def get_graph() -> Any:
    """Compiled graph with a SQLite checkpointer, one open connection per path."""
    settings = get_settings()
    if not settings.checkpoint_enabled:
        return build_graph()
    path = checkpoint_path()
    with _graph_lock:
        graph = _graph_cache.get(str(path))
        if graph is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(path), check_same_thread=False)
            graph = build_graph(ThreadedSqliteSaver(connection))
            _graph_cache[str(path)] = graph
        return graph


def run_config(run_id: str) -> dict[str, Any]:
    """LangGraph config for one run; the thread_id is what makes the run resumable."""
    return {"configurable": {"thread_id": run_id}}
