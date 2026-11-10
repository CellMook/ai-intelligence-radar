from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    analyze_node,
    brief_node,
    cluster_node,
    collect_node,
    filter_node,
    normalize_articles,
    persist_node,
)
from app.graph.state import RadarState


def normalize_node(state: RadarState) -> dict:
    articles = normalize_articles(state.get("articles", []))
    stats = dict(state.get("stats", {}))
    stats["normalized_articles"] = len(articles)
    return {"articles": articles, "stats": stats}


def build_graph():
    builder = StateGraph(RadarState)
    builder.add_node("collect", collect_node)
    builder.add_node("normalize", normalize_node)
    builder.add_node("filter", filter_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("cluster", cluster_node)
    builder.add_node("persist", persist_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "collect")
    builder.add_edge("collect", "normalize")
    builder.add_edge("normalize", "filter")
    builder.add_edge("filter", "analyze")
    builder.add_edge("analyze", "cluster")
    builder.add_edge("cluster", "persist")
    builder.add_edge("persist", "brief")
    builder.add_edge("brief", END)
    return builder.compile()


radar_graph = build_graph()
