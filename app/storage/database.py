import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


class Database:
    def __init__(self, database_url: str) -> None:
        if not database_url.startswith("sqlite:///"):
            raise ValueError("Version 0.1 supports SQLite only; use sqlite:///./data/radar.db")
        raw_path = database_url.removeprefix("sqlite:///")
        self.path = Path(raw_path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    published_at TEXT,
                    relevance_score REAL NOT NULL DEFAULT 0,
                    importance_score REAL NOT NULL DEFAULT 0,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_articles_published_at ON articles(published_at);
                CREATE INDEX IF NOT EXISTS idx_articles_source_id ON articles(source_id);

                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    source_count INTEGER NOT NULL DEFAULT 0,
                    importance_score REAL NOT NULL DEFAULT 0,
                    last_seen TEXT,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_last_seen ON events(last_seen);

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT,
                    finished_at TEXT,
                    status TEXT NOT NULL,
                    stats TEXT NOT NULL,
                    errors TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS briefs (
                    brief_date TEXT PRIMARY KEY,
                    generated_at TEXT,
                    window_hours INTEGER NOT NULL,
                    event_count INTEGER NOT NULL,
                    markdown TEXT NOT NULL,
                    payload TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_health (
                    source_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL DEFAULT 'other',
                    successes INTEGER NOT NULL DEFAULT 0,
                    failures INTEGER NOT NULL DEFAULT 0,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    last_success_at TEXT,
                    last_failure_at TEXT,
                    last_error TEXT,
                    last_latency_ms REAL,
                    avg_latency_ms REAL,
                    articles_total INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS article_vectors (
                    article_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    created_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_article_vectors_model ON article_vectors(model);

                CREATE TABLE IF NOT EXISTS event_vectors (
                    event_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    updated_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_event_vectors_model ON event_vectors(model);
                """
            )

    def begin_run(self, run_id: str, started_at: str) -> None:
        """Record an in-flight run so a crashed one stays discoverable for `airadar resume`."""
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO runs (run_id, started_at, finished_at, status, stats, errors)
                   VALUES (?, ?, NULL, 'running', '{}', '[]')
                   ON CONFLICT(run_id) DO NOTHING""",
                (run_id, started_at),
            )

    def list_unfinished_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Runs with no end yet: crashed, or paused at the approval gate.

        `stats` is included because a paused run keeps its approval preview there, which
        is what the dashboard needs to describe the decision before it is made.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT run_id, started_at, status, stats FROM runs
                WHERE finished_at IS NULL ORDER BY started_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [{**dict(row), "stats": json.loads(row["stats"] or "{}")} for row in rows]

    def patch_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        stats: dict[str, Any] | None = None,
        finish: bool = False,
    ) -> None:
        """Update the run index without touching the checkpoint (pause / resume / reject).

        The checkpoint stays the source of truth for what has executed; this keeps the
        `runs` row — which the dashboard and `airadar resume` read — in step with it.
        """
        fields: list[str] = []
        values: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if stats is not None:
            fields.append("stats = ?")
            values.append(json.dumps(stats, ensure_ascii=False))
        if finish:
            fields.append("finished_at = datetime('now')")
        if not fields:
            return
        values.append(run_id)
        with self.connection() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", values)

    def save_results(
        self,
        articles: list[dict[str, Any]],
        events: list[dict[str, Any]],
        run_id: str,
        started_at: str,
        stats: dict[str, Any],
        errors: list[dict[str, str]],
    ) -> None:
        with self.connection() as conn:
            for article in articles:
                conn.execute(
                    """INSERT OR REPLACE INTO articles
                    (id, url, source_id, published_at, relevance_score, importance_score, payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        article["id"], article["url"], article["source_id"], article.get("published_at"),
                        article.get("relevance_score", 0), article.get("importance_score", 0),
                        json.dumps(article, ensure_ascii=False),
                    ),
                )
            for event in events:
                conn.execute(
                    """INSERT OR REPLACE INTO events
                    (id, source_count, importance_score, last_seen, payload)
                    VALUES (?, ?, ?, ?, ?)""",
                    (
                        event["id"], event.get("source_count", 0), event.get("importance_score", 0),
                        event.get("last_seen"), json.dumps(event, ensure_ascii=False),
                    ),
                )
            conn.execute(
                """INSERT OR REPLACE INTO runs
                (run_id, started_at, finished_at, status, stats, errors)
                VALUES (?, ?, datetime('now'), ?, ?, ?)""",
                (
                    run_id, started_at, "completed_with_errors" if errors else "completed",
                    json.dumps(stats, ensure_ascii=False), json.dumps(errors, ensure_ascii=False),
                ),
            )

    def update_run_stats(self, run_id: str, stats: dict[str, Any], errors: list[dict[str, str]]) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE runs SET stats = ?, errors = ? WHERE run_id = ?",
                (json.dumps(stats, ensure_ascii=False), json.dumps(errors, ensure_ascii=False), run_id),
            )

    def get_article_payloads(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        if not ids:
            return result
        with self.connection() as conn:
            for start in range(0, len(ids), 400):
                chunk = ids[start : start + 400]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT id, payload FROM articles WHERE id IN ({placeholders})", chunk
                ).fetchall()
                for row in rows:
                    result[row["id"]] = json.loads(row["payload"])
        return result

    def get_recent_event_payloads(self, days: int = 14) -> list[dict[str, Any]]:
        cutoff = (datetime.now(UTC) - timedelta(days=max(1, days))).isoformat()
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT payload FROM events WHERE COALESCE(last_seen, '') >= ? ORDER BY last_seen DESC",
                (cutoff,),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def get_article_vectors(self, model: str, ids: list[str]) -> dict[str, list[float]]:
        result: dict[str, list[float]] = {}
        if not ids or not model:
            return result
        with self.connection() as conn:
            for start in range(0, len(ids), 400):
                chunk = ids[start : start + 400]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT article_id, vector FROM article_vectors WHERE model = ? AND article_id IN ({placeholders})",
                    (model, *chunk),
                ).fetchall()
                for row in rows:
                    vector = json.loads(row["vector"])
                    if isinstance(vector, list) and vector:
                        result[row["article_id"]] = [float(value) for value in vector]
        return result

    def upsert_article_vectors(self, model: str, vectors: dict[str, list[float]]) -> None:
        if not model or not vectors:
            return
        now = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO article_vectors (article_id, model, vector, created_at) VALUES (?, ?, ?, ?)",
                [(article_id, model, json.dumps(vector), now) for article_id, vector in vectors.items()],
            )

    def get_event_vectors(self, model: str, days: int = 14) -> dict[str, list[float]]:
        """Vectors for events still inside the linking window (recency comes from events.last_seen)."""
        result: dict[str, list[float]] = {}
        if not model:
            return result
        cutoff = (datetime.now(UTC) - timedelta(days=max(1, days))).isoformat()
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT ev.event_id, ev.vector FROM event_vectors ev
                JOIN events e ON e.id = ev.event_id
                WHERE ev.model = ? AND COALESCE(e.last_seen, '') >= ?
                """,
                (model, cutoff),
            ).fetchall()
            for row in rows:
                vector = json.loads(row["vector"])
                if isinstance(vector, list) and vector:
                    result[row["event_id"]] = [float(value) for value in vector]
        return result

    def upsert_event_vectors(self, model: str, vectors: dict[str, list[float]]) -> None:
        if not model or not vectors:
            return
        now = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO event_vectors (event_id, model, vector, updated_at) VALUES (?, ?, ?, ?)",
                [(event_id, model, json.dumps(vector), now) for event_id, vector in vectors.items()],
            )

    def delete_events(self, ids: list[str]) -> None:
        if not ids:
            return
        with self.connection() as conn:
            conn.executemany("DELETE FROM events WHERE id = ?", [(event_id,) for event_id in ids])
            conn.executemany("DELETE FROM event_vectors WHERE event_id = ?", [(event_id,) for event_id in ids])

    def record_source_result(
        self,
        source_id: str,
        source_type: str,
        *,
        ok: bool,
        latency_ms: float | None,
        articles: int = 0,
        error: str | None = None,
    ) -> None:
        """Accumulate one fetch outcome per source so a dead feed becomes visible."""
        now = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            row = conn.execute(
                """SELECT successes, failures, consecutive_failures, avg_latency_ms,
                          last_success_at, last_failure_at, last_error
                   FROM source_health WHERE source_id = ?""",
                (source_id,),
            ).fetchone()
            successes = row["successes"] if row else 0
            failures = row["failures"] if row else 0
            consecutive = row["consecutive_failures"] if row else 0
            avg_latency = row["avg_latency_ms"] if row else None
            attempts = successes + failures
            if latency_ms is not None:
                avg_latency = latency_ms if avg_latency is None else (avg_latency * attempts + latency_ms) / (attempts + 1)
            if ok:
                successes, consecutive = successes + 1, 0
                last_success_at, last_failure_at, last_error = now, (row["last_failure_at"] if row else None), (row["last_error"] if row else None)
            else:
                failures, consecutive = failures + 1, consecutive + 1
                last_success_at, last_failure_at, last_error = (row["last_success_at"] if row else None), now, error

            conn.execute(
                """INSERT INTO source_health
                   (source_id, source_type, successes, failures, consecutive_failures,
                    last_success_at, last_failure_at, last_error, last_latency_ms, avg_latency_ms,
                    articles_total, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                     source_type = excluded.source_type,
                     successes = excluded.successes,
                     failures = excluded.failures,
                     consecutive_failures = excluded.consecutive_failures,
                     last_success_at = excluded.last_success_at,
                     last_failure_at = excluded.last_failure_at,
                     last_error = excluded.last_error,
                     last_latency_ms = excluded.last_latency_ms,
                     avg_latency_ms = excluded.avg_latency_ms,
                     articles_total = source_health.articles_total + excluded.articles_total,
                     updated_at = excluded.updated_at""",
                (
                    source_id, source_type, successes, failures, consecutive,
                    last_success_at, last_failure_at, last_error, latency_ms, avg_latency,
                    articles, now,
                ),
            )

    def get_source_health(self) -> list[dict[str, Any]]:
        """Per-source counters, worst (most consecutive failures) first."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT source_id, source_type, successes, failures, consecutive_failures,
                          last_success_at, last_failure_at, last_error, last_latency_ms, avg_latency_ms,
                          articles_total, updated_at
                   FROM source_health
                   ORDER BY consecutive_failures DESC, failures DESC, source_id"""
            ).fetchall()
        return [dict(row) for row in rows]

    def get_source_health_map(self) -> dict[str, dict[str, Any]]:
        return {str(row["source_id"]): row for row in self.get_source_health()}

    def reset_source_health(self, source_id: str | None = None) -> int:
        """Clear counters so a repaired source is retried immediately. Returns rows removed."""
        with self.connection() as conn:
            if source_id:
                cursor = conn.execute("DELETE FROM source_health WHERE source_id = ?", (source_id,))
            else:
                cursor = conn.execute("DELETE FROM source_health")
            return cursor.rowcount

    def list_articles(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT payload FROM articles ORDER BY COALESCE(published_at, '') DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def list_events(self, limit: int = 50, sort: str = "importance") -> list[dict[str, Any]]:
        order = {
            "importance": "importance_score DESC, last_seen DESC",
            "recent": "last_seen DESC, importance_score DESC",
        }
        if sort not in order:
            raise ValueError(f"unknown event sort: {sort!r}")
        with self.connection() as conn:
            rows = conn.execute(f"SELECT payload FROM events ORDER BY {order[sort]} LIMIT ?", (limit,)).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT run_id, started_at, finished_at, status, stats, errors
                FROM runs ORDER BY COALESCE(finished_at, started_at) DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "status": row["status"],
                "stats": json.loads(row["stats"]),
                "errors": json.loads(row["errors"]),
            }
            for row in rows
        ]

    def get_events_in_window(self, hours: int, limit: int) -> list[dict[str, Any]]:
        cutoff = (datetime.now(UTC) - timedelta(hours=max(1, hours))).isoformat()
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT payload FROM events
                WHERE COALESCE(last_seen, '') >= ?
                ORDER BY importance_score DESC, last_seen DESC LIMIT ?""",
                (cutoff, limit),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def save_brief(
        self,
        brief_date: str,
        generated_at: str,
        window_hours: int,
        event_count: int,
        markdown: str,
        payload: str,
    ) -> None:
        conn_args = (brief_date, generated_at, window_hours, event_count, markdown, payload)
        with self.connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO briefs
                (brief_date, generated_at, window_hours, event_count, markdown, payload)
                VALUES (?, ?, ?, ?, ?, ?)""",
                conn_args,
            )

    def get_brief(self, brief_date: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT brief_date, generated_at, window_hours, event_count, markdown, payload
                   FROM briefs WHERE brief_date = ?""",
                (brief_date,),
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["payload"] = json.loads(record.pop("payload"))
        return record

    def get_latest_brief(self) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT brief_date, generated_at, window_hours, event_count, markdown, payload
                FROM briefs ORDER BY brief_date DESC LIMIT 1"""
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["payload"] = json.loads(record.pop("payload"))
        return record

    def list_briefs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT brief_date, generated_at, window_hours, event_count
                FROM briefs ORDER BY brief_date DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def health(self) -> dict[str, Any]:
        with self.connection() as conn:
            article_count = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            event_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            run_count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            brief_count = conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
        return {
            "database": "ok",
            "articles": article_count,
            "events": event_count,
            "runs": run_count,
            "briefs": brief_count,
        }
