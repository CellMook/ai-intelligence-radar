from typing import Any, TypedDict


class RadarState(TypedDict, total=False):
    run_id: str
    started_at: str
    articles: list[dict[str, Any]]
    events: list[dict[str, Any]]
    errors: list[dict[str, str]]
    stats: dict[str, Any]
    # Set by approve_node: the preview a human decided on, plus their decision.
    approval: dict[str, Any]
