from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class Article(BaseModel):
    id: str
    title: str
    # The model's Chinese rendering of the title; empty when analysis did not run
    # or the model omitted it. Event titles prefer this over the raw source title.
    title_zh: str = ""
    url: str
    source_id: str
    source_name: str
    publisher_domain: str = ""
    content: str = ""
    author: str | None = None
    published_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=utc_now)
    category: str = "general"
    summary: str = ""
    relevance_score: float = 0.0
    importance_score: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    event_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Deterministic provenance tier (app/evidence.py). Stored on the payload so the
    # dashboard, API filters and the brief can all read the same verdict.
    evidence_tier: str = "unknown"
    evidence_flags: list[str] = Field(default_factory=list)
    evidence_reason: str = ""


class Event(BaseModel):
    id: str
    title: str
    summary: str = ""
    category: str = "general"
    article_ids: list[str] = Field(default_factory=list)
    # Independent publishers after ownership grouping; source_domains keeps the
    # raw registrable-domain evidence behind that count.
    source_count: int = 0
    source_domains: list[str] = Field(default_factory=list)
    source_owners: list[str] = Field(default_factory=list)
    importance_score: float = 0.0
    first_seen: datetime = Field(default_factory=utc_now)
    last_seen: datetime = Field(default_factory=utc_now)
    last_trusted_at: datetime | None = None
    headline_article_id: str | None = None
    reasons: list[str] = Field(default_factory=list)
    # Provenance: the best tier among member articles, plus the corroboration count
    # that only trusted, non-syndicated publishers can raise.
    evidence_tier: str = "unknown"
    evidence_flags: list[str] = Field(default_factory=list)
    verified_source_count: int = 0
    verified_source_owners: list[str] = Field(default_factory=list)
    corroborated: bool = False


class AnalysisResult(BaseModel):
    title_zh: str = ""
    summary: str = ""
    category: str = "general"
    relevance_score: float = Field(default=0.5, ge=0, le=1)
    importance_score: float = Field(default=0.5, ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)
