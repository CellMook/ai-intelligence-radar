import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.sources.health import collection_coverage

EVENT_RECENCY = "COALESCE(json_extract(payload, '$.last_trusted_at'), last_seen)"


def parse_run_time(value: Any) -> datetime | None:
    """Parse a `runs.started_at` / `runs.finished_at` value into an aware datetime.

    The two columns are written by different code paths and shaped differently:
    Older `finished_at` values are naive UTC strings from SQLite's `datetime('now')`.
    String ordering across that shape and offset-aware ISO values is not chronological.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def _ensure_sqlite_vec(conn: sqlite3.Connection) -> bool:
    """Load sqlite-vec on this connection, or report that the JSON fallback is needed.

    The extension is optional at runtime even though it is a declared dependency:
    Python builds without extension loading, a missing platform wheel, or a damaged
    install must degrade to the existing JSON cosine scan instead of failing a run.
    """
    try:
        conn.execute("SELECT vec_version()").fetchone()
        return True
    except sqlite3.Error:
        pass
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return True
    except (AttributeError, ImportError, OSError, RuntimeError, sqlite3.Error):
        return False


class Database:
    def __init__(self, database_url: str, *, vector_index: bool | None = None) -> None:
        if not database_url.startswith("sqlite:///"):
            raise ValueError("Version 0.1 supports SQLite only; use sqlite:///./data/radar.db")
        raw_path = database_url.removeprefix("sqlite:///")
        self.path = Path(raw_path)
        # None means "follow VECTOR_INDEX_ENABLED"; an explicit value is useful for tests
        # and for callers that need to pin the JSON path.
        self.vector_index = vector_index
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

                CREATE TABLE IF NOT EXISTS custom_topics (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    repo TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    revision TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_topic_reports (
                    topic_id TEXT PRIMARY KEY REFERENCES custom_topics(id) ON DELETE CASCADE,
                    revision TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    attempted_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY,
                    source_count INTEGER NOT NULL DEFAULT 0,
                    importance_score REAL NOT NULL DEFAULT 0,
                    last_seen TEXT,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_last_seen ON events(last_seen);
                -- Expression index: the dashboard's trusted/unverified filters run on
                -- a JSON field, and a full scan would grow with the event library.
                CREATE INDEX IF NOT EXISTS idx_events_evidence_tier
                    ON events(json_extract(payload, '$.evidence_tier'));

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

                CREATE TABLE IF NOT EXISTS feed_overrides (
                    source_id TEXT PRIMARY KEY,
                    configured_url TEXT NOT NULL,
                    feed_url TEXT NOT NULL,
                    observed_at TEXT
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

                CREATE TABLE IF NOT EXISTS event_vector_indexes (
                    table_name TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    created_at TEXT,
                    UNIQUE(model, dimensions)
                );
                CREATE TABLE IF NOT EXISTS aihot_snapshot (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    next_check_at REAL NOT NULL DEFAULT 0,
                    saved_at REAL,
                    etag TEXT,
                    items TEXT NOT NULL DEFAULT '[]',
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS breakout_snapshot (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    run_started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    items TEXT NOT NULL
                );
                """
            )

    def get_breakouts(self) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute("SELECT updated_at, items FROM breakout_snapshot WHERE id = 1").fetchone()
        return {"updated_at": row["updated_at"], "items": json.loads(row["items"])} if row else {
            "updated_at": None, "items": [],
        }

    def save_breakouts(self, started_at: str, updated_at: str, items: list[dict[str, Any]]) -> None:
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO breakout_snapshot (id, run_started_at, updated_at, items) VALUES (1, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET run_started_at=excluded.run_started_at,
                     updated_at=excluded.updated_at, items=excluded.items
                   WHERE excluded.run_started_at >= breakout_snapshot.run_started_at""",
                (started_at, updated_at, json.dumps(items, ensure_ascii=False)),
            )

    def get_aihot_snapshot(self) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM aihot_snapshot WHERE id = 1").fetchone()
        return dict(row) if row else None

    def claim_aihot_refresh(self, now: float, expires_before: float) -> bool:
        with self.connection() as conn:
            cursor = conn.execute(
                """INSERT INTO aihot_snapshot (id, next_check_at) VALUES (1, ?)
                   ON CONFLICT (id) DO UPDATE SET next_check_at = excluded.next_check_at,
                       etag = CASE WHEN saved_at < ? THEN NULL ELSE etag END,
                       items = CASE WHEN saved_at < ? THEN '[]' ELSE items END
                   WHERE aihot_snapshot.next_check_at <= ?""",
                (now + 60, expires_before, expires_before, now),
            )
            return cursor.rowcount > 0

    def finish_aihot_refresh(
        self, now: float, *, etag: str | None = None, items: list[dict[str, Any]] | None = None,
        error: str | None = None, retry_seconds: float = 60,
    ) -> None:
        with self.connection() as conn:
            if error:
                conn.execute("UPDATE aihot_snapshot SET next_check_at = ?, error = ? WHERE id = 1", (now + retry_seconds, error))
            elif items is None:
                conn.execute("UPDATE aihot_snapshot SET next_check_at = ?, saved_at = ?, error = NULL WHERE id = 1", (now + 60, now))
            else:
                conn.execute(
                    "UPDATE aihot_snapshot SET next_check_at = ?, saved_at = ?, etag = ?, items = ?, error = NULL WHERE id = 1",
                    (now + 60, now, etag, json.dumps(items, ensure_ascii=False)),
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

    def get_latest_finished_runs(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return the latest effective collection and the latest finished attempt."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT run_id, started_at, finished_at, status,
                          CASE WHEN json_valid(stats) THEN CASE WHEN json_type(stats, '$.source_results') = 'array'
                               THEN json_extract(stats, '$.source_results') END END AS source_results,
                          CASE WHEN json_valid(errors) THEN json_array_length(errors) ELSE 0 END AS error_count
                   FROM runs WHERE finished_at IS NOT NULL AND status IN ('completed', 'completed_with_errors')"""
            ).fetchall()
        effective, effective_time = None, None
        attempt, attempt_time = None, None
        for row in rows:
            moment = parse_run_time(row["finished_at"])
            if moment is None:
                continue
            run = dict(row)
            raw_results = run.pop("source_results")
            coverage = collection_coverage(json.loads(raw_results)) if raw_results else None
            run["coverage"] = coverage
            if attempt_time is None or moment > attempt_time:
                attempt, attempt_time = run, moment
            # Legacy records predate per-source results. Preserve their historical
            # timestamps and expose unknown coverage until a measured run arrives.
            if (coverage is None or coverage["succeeded"]) and (effective_time is None or moment > effective_time):
                effective, effective_time = run, moment
        return effective, attempt

    def get_latest_finished_run(self) -> dict[str, Any] | None:
        return self.get_latest_finished_runs()[0]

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
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    run_id, started_at, datetime.now(UTC).isoformat(),
                    "completed_with_errors" if errors else "completed",
                    json.dumps(stats, ensure_ascii=False), json.dumps(errors, ensure_ascii=False),
                ),
            )

    def list_article_payloads(self) -> list[dict[str, Any]]:
        """Every stored article payload, for offline backfills and audits."""
        with self.connection() as conn:
            rows = conn.execute("SELECT payload FROM articles").fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def list_event_payloads(self) -> list[dict[str, Any]]:
        """Every stored event payload, including events outside the link window."""
        with self.connection() as conn:
            rows = conn.execute("SELECT payload FROM events").fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def get_event_payload(self, event_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT payload FROM events WHERE id = ?", (event_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def get_article_ids_by_sources(self, source_ids: Iterable[str]) -> dict[str, list[str]]:
        """Stored article ids grouped by source id, for retirement audits.

        Only ids are read: a retirement pass touches hundreds of articles whose
        full payloads (content included) would be pure memory waste.
        """
        wanted = sorted({str(source_id) for source_id in source_ids})
        grouped: dict[str, list[str]] = {}
        if not wanted:
            return grouped
        with self.connection() as conn:
            placeholders = ",".join("?" for _ in wanted)
            rows = conn.execute(
                f"SELECT id, source_id FROM articles WHERE source_id IN ({placeholders}) ORDER BY source_id, id",
                wanted,
            ).fetchall()
        for row in rows:
            grouped.setdefault(str(row["source_id"]), []).append(str(row["id"]))
        return grouped

    def count_articles_by_source(self) -> dict[str, int]:
        """Article counts per stored source id: the audit side of ``airadar retire``."""
        with self.connection() as conn:
            rows = conn.execute("SELECT source_id, COUNT(*) AS n FROM articles GROUP BY source_id").fetchall()
        return {str(row["source_id"]): int(row["n"]) for row in rows}

    def delete_articles(self, ids: list[str]) -> int:
        """Drop articles and their embeddings.

        Embeddings go with them: an orphan vector would keep an embedding job busy
        re-verifying text that no longer exists.
        """
        if not ids:
            return 0
        with self.connection() as conn:
            for start in range(0, len(ids), 400):  # stay under SQLITE_LIMIT_VARIABLE_NUMBER
                chunk = ids[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM articles WHERE id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM article_vectors WHERE article_id IN ({placeholders})", chunk)
        return len(ids)

    def clear_source_health(self, source_id: str) -> bool:
        """Forget a source's failure counters so the health panel stops showing it."""
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM source_health WHERE source_id = ?", (source_id,))
            return cursor.rowcount > 0

    def update_article_payloads(self, payloads: list[dict[str, Any]]) -> int:
        """Rewrite payloads in one transaction; columns that drive sorting stay untouched."""
        if not payloads:
            return 0
        with self.connection() as conn:
            conn.executemany(
                "UPDATE articles SET payload = ? WHERE id = ?",
                [(json.dumps(payload, ensure_ascii=False), payload["id"]) for payload in payloads],
            )
        return len(payloads)

    def update_event_payloads(self, payloads: list[dict[str, Any]]) -> int:
        """Rewrite event payloads plus the columns the dashboard sorts on."""
        if not payloads:
            return 0
        with self.connection() as conn:
            conn.executemany(
                "UPDATE events SET payload = ?, importance_score = ?, source_count = ?, last_seen = ? WHERE id = ?",
                [
                    (
                        json.dumps(payload, ensure_ascii=False),
                        payload.get("importance_score", 0),
                        payload.get("source_count", 0),
                        payload.get("last_seen"),
                        payload["id"],
                    )
                    for payload in payloads
                ],
            )
        return len(payloads)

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

    def get_event_payloads_for_articles(self, article_ids: list[str]) -> list[dict[str, Any]]:
        """Stored events that already own any of these articles, regardless of recency.

        ``get_recent_event_payloads`` only sees the link window, but feeds (GitHub
        release lists especially) keep publishing the same item for weeks: once the
        owning event ages out of the window, an article-id overlap match against it
        is what keeps ``_assemble_events`` linking instead of minting a duplicate
        event for the same story.
        """
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        with self.connection() as conn:
            for start in range(0, len(article_ids), 400):  # stay well under SQLITE_LIMIT_VARIABLE_NUMBER
                chunk = article_ids[start : start + 400]
                if not chunk:
                    continue
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    "SELECT payload FROM events WHERE EXISTS ("
                    f"SELECT 1 FROM json_each(json_extract(events.payload, '$.article_ids')) j "
                    f"WHERE j.value IN ({placeholders}))",
                    chunk,
                ).fetchall()
                for row in rows:
                    payload = json.loads(row["payload"])
                    event_id = str(payload.get("id") or "")
                    if event_id and event_id not in seen:
                        seen.add(event_id)
                        result.append(payload)
        return result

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

    def _vector_index_enabled(self) -> bool:
        if self.vector_index is not None:
            return self.vector_index
        from app.config import get_settings

        return bool(get_settings().vector_index_enabled)

    @staticmethod
    def _vector_table_name(model: str, dimensions: int) -> str:
        digest = hashlib.sha256(f"{model}\0{dimensions}".encode()).hexdigest()[:16]
        return f"event_vecidx_{digest}"

    def _ensure_vector_table(self, conn: sqlite3.Connection, model: str, dimensions: int) -> str | None:
        """Create/find the vec0 table for one (model, dimension) pair.

        A model can be re-pointed at a different embedding dimension, and two models
        can share a database, so each pair gets its own table instead of mixing
        vectors of incompatible width.
        """
        if dimensions <= 0:
            return None
        row = conn.execute(
            "SELECT table_name FROM event_vector_indexes WHERE model = ? AND dimensions = ?",
            (model, dimensions),
        ).fetchone()
        if row:
            table_name = str(row["table_name"])
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = ?", (table_name,)
            ).fetchone()
            if exists:
                return table_name
            conn.execute("DELETE FROM event_vector_indexes WHERE table_name = ?", (table_name,))
        table_name = self._vector_table_name(model, dimensions)
        conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {table_name} USING vec0("
            "event_id TEXT PRIMARY KEY, last_seen TEXT, "
            f"embedding FLOAT[{int(dimensions)}] distance_metric=cosine)"
        )
        conn.execute(
            """INSERT OR IGNORE INTO event_vector_indexes
               (table_name, model, dimensions, created_at) VALUES (?, ?, ?, ?)""",
            (table_name, model, dimensions, datetime.now(UTC).isoformat()),
        )
        return table_name

    def _backfill_vector_index(
        self,
        conn: sqlite3.Connection,
        model: str,
        dimensions: int,
        table_name: str,
    ) -> None:
        """Reconcile the vec0 table with the JSON source of truth.

        ``event_vectors`` remains authoritative: it works without the extension and
        is written by every run. The index is derived state, so a missing row, an
        outdated centroid, or a row for a deleted event is repaired here.
        """
        import sqlite_vec

        rows = conn.execute(
            """SELECT ev.event_id, ev.vector, COALESCE(e.last_seen, '') AS last_seen
               FROM event_vectors ev JOIN events e ON e.id = ev.event_id
               WHERE ev.model = ?""",
            (model,),
        ).fetchall()
        desired: dict[str, tuple[str, bytes]] = {}
        for row in rows:
            try:
                raw = json.loads(row["vector"])
                if not isinstance(raw, list) or len(raw) != dimensions:
                    continue
                vector = [float(value) for value in raw]
            except (TypeError, ValueError):
                continue
            desired[str(row["event_id"])] = (
                str(row["last_seen"] or ""),
                sqlite_vec.serialize_float32(vector),
            )

        existing = {
            str(row["event_id"]): (str(row["last_seen"] or ""), bytes(row["embedding"]))
            for row in conn.execute(
                f"SELECT event_id, last_seen, embedding FROM {table_name}"
            ).fetchall()
        }
        stale = set(existing) - set(desired)
        changed = {
            event_id
            for event_id, value in desired.items()
            if event_id in existing and existing[event_id] != value
        }
        for event_id in stale | changed:
            conn.execute(f"DELETE FROM {table_name} WHERE event_id = ?", (event_id,))
        for event_id in (set(desired) - set(existing)) | changed:
            last_seen, blob = desired[event_id]
            conn.execute(
                f"INSERT INTO {table_name} (event_id, last_seen, embedding) VALUES (?, ?, ?)",
                (event_id, last_seen, blob),
            )

    def search_event_vectors(
        self,
        model: str,
        vector: list[float],
        limit: int = 5,
        days: int = 14,
    ) -> list[tuple[str, float]] | None:
        """KNN over stored event vectors, or ``None`` when the index is unavailable.

        Returning ``None`` (rather than an empty list) lets callers distinguish
        "sqlite-vec is not usable here" from "no event is close enough" and fall
        back to the JSON cosine scan without hiding a real empty result.
        """
        results = self.search_event_vectors_many(model, {"": vector}, limit=limit, days=days)
        if results is None:
            return None
        return results.get("", [])

    def search_event_vectors_many(
        self,
        model: str,
        vectors: dict[str, list[float]],
        limit: int = 5,
        days: int = 14,
    ) -> dict[str, list[tuple[str, float]]] | None:
        """One-connection batch form of :meth:`search_event_vectors`."""
        if not model or not vectors or not self._vector_index_enabled():
            return None
        cutoff = (datetime.now(UTC) - timedelta(days=max(1, days))).isoformat()
        with self.connection() as conn:
            if not _ensure_sqlite_vec(conn):
                return None
            try:
                import sqlite_vec

                results: dict[str, list[tuple[str, float]]] = {}
                tables: dict[int, str] = {}
                for key, vector in vectors.items():
                    if not vector:
                        results[key] = []
                        continue
                    dimensions = len(vector)
                    table_name = tables.get(dimensions)
                    if table_name is None:
                        table_name = self._ensure_vector_table(conn, model, dimensions)
                        if table_name is None:
                            return None
                        self._backfill_vector_index(conn, model, dimensions, table_name)
                        tables[dimensions] = table_name
                    rows = conn.execute(
                        f"""SELECT event_id, distance FROM {table_name}
                            WHERE embedding MATCH ? AND k = ? AND last_seen >= ?""",
                        (
                            sqlite_vec.serialize_float32([float(value) for value in vector]),
                            max(1, int(limit)),
                            cutoff,
                        ),
                    ).fetchall()
                    results[key] = [
                        (
                            str(row["event_id"]),
                            max(-1.0, min(1.0, 1.0 - float(row["distance"]))),
                        )
                        for row in rows
                    ]
                return results
            except (TypeError, ValueError, sqlite3.Error):
                conn.rollback()
                return None

    def upsert_event_vectors(
        self,
        model: str,
        vectors: dict[str, list[float]],
        last_seen: dict[str, str] | None = None,
    ) -> None:
        """Store vectors in JSON (source of truth) and mirror them into sqlite-vec.

        ``last_seen`` is supplied by the caller because a new event is not in the
        ``events`` table until ``save_results`` runs; without it the index row would
        have no recency and the KNN query would ignore it.
        """
        if not model or not vectors:
            return
        now = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO event_vectors (event_id, model, vector, updated_at) VALUES (?, ?, ?, ?)",
                [(event_id, model, json.dumps(vector), now) for event_id, vector in vectors.items()],
            )
            if not self._vector_index_enabled() or not _ensure_sqlite_vec(conn):
                return
            try:
                import sqlite_vec

                for event_id, vector in vectors.items():
                    if not vector:
                        continue
                    try:
                        table_name = self._ensure_vector_table(conn, model, len(vector))
                        if table_name is None:
                            continue
                        seen = (last_seen or {}).get(event_id)
                        if seen is None:
                            row = conn.execute(
                                "SELECT last_seen FROM events WHERE id = ?", (event_id,)
                            ).fetchone()
                            seen = row["last_seen"] if row else ""
                        # vec0 does not implement UPSERT or INSERT OR REPLACE: the
                        # supported way to change a row is delete then insert.
                        conn.execute(f"DELETE FROM {table_name} WHERE event_id = ?", (event_id,))
                        conn.execute(
                            f"""INSERT INTO {table_name} (event_id, last_seen, embedding)
                                VALUES (?, ?, ?)""",
                            (
                                event_id,
                                seen or "",
                                sqlite_vec.serialize_float32([float(value) for value in vector]),
                            ),
                        )
                    except (TypeError, ValueError, sqlite3.Error):
                        # The JSON row above is authoritative; a broken index entry is
                        # repaired by the next backfill.
                        continue
            except (ImportError, sqlite3.Error):
                return

    def delete_events(self, ids: list[str]) -> None:
        if not ids:
            return
        with self.connection() as conn:
            conn.executemany("DELETE FROM events WHERE id = ?", [(event_id,) for event_id in ids])
            conn.executemany("DELETE FROM event_vectors WHERE event_id = ?", [(event_id,) for event_id in ids])
            tables = [
                str(row["table_name"])
                for row in conn.execute("SELECT table_name FROM event_vector_indexes").fetchall()
            ]
            if tables and self._vector_index_enabled() and _ensure_sqlite_vec(conn):
                for table_name in tables:
                    try:
                        conn.executemany(
                            f"DELETE FROM {table_name} WHERE event_id = ?",
                            [(event_id,) for event_id in ids],
                        )
                    except sqlite3.Error:
                        # A stale metadata row or an unloadable table must not block
                        # deletion of the event itself; backfill will reconcile it.
                        continue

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

    # --- learned feed redirects (self-healing) ---------------------------------

    def upsert_feed_override(self, source_id: str, configured_url: str, feed_url: str) -> None:
        """Remember that ``configured_url`` now redirects to ``feed_url``.

        The next collect passes try the learned address first, so a feed that
        moved is not fetched through its redirect chain on every single run.
        """
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO feed_overrides (source_id, configured_url, feed_url, observed_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                     configured_url = excluded.configured_url,
                     feed_url = excluded.feed_url,
                     observed_at = excluded.observed_at""",
                (source_id, configured_url, feed_url, datetime.now(UTC).isoformat()),
            )

    def get_feed_overrides_map(self) -> dict[str, dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT source_id, configured_url, feed_url, observed_at FROM feed_overrides"
            ).fetchall()
        return {str(row["source_id"]): dict(row) for row in rows}

    def clear_feed_overrides(self, source_id: str | None = None) -> int:
        """Forget learned redirects (all, or just one source). Returns rows removed."""
        with self.connection() as conn:
            if source_id:
                cursor = conn.execute("DELETE FROM feed_overrides WHERE source_id = ?", (source_id,))
            else:
                cursor = conn.execute("DELETE FROM feed_overrides")
            return cursor.rowcount

    def list_articles(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT payload FROM articles ORDER BY COALESCE(published_at, '') DESC, id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def count_articles(self) -> int:
        with self.connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]

    def articles_published_between(self, start: str, end: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT payload FROM articles
                   WHERE julianday(published_at) >= julianday(?)
                     AND julianday(published_at) < julianday(?)""",
                (start, end),
            )
            return [json.loads(row["payload"]) for row in rows]

    def list_custom_topics(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return [
                dict(row) for row in conn.execute("SELECT * FROM custom_topics ORDER BY rowid")
            ]

    def get_custom_topic(self, topic_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM custom_topics WHERE id = ?", (topic_id,)).fetchone()
            return dict(row) if row else None

    def save_custom_topic(
        self, topic_id: str, name: str, repo: str, keywords: list[str], revision: str,
        *, creating: bool,
    ) -> bool:
        values = (name, repo, json.dumps(keywords, ensure_ascii=False), revision, topic_id)
        with self.connection() as conn:
            if creating:
                conn.execute(
                    "INSERT INTO custom_topics (name, repo, keywords, revision, id) VALUES (?, ?, ?, ?, ?)",
                    values,
                )
                return True
            cursor = conn.execute(
                "UPDATE custom_topics SET name = ?, repo = ?, keywords = ?, revision = ? WHERE id = ?",
                values,
            )
            return bool(cursor.rowcount)

    def delete_custom_topic(self, topic_id: str) -> bool:
        with self.connection() as conn:
            return bool(conn.execute("DELETE FROM custom_topics WHERE id = ?", (topic_id,)).rowcount)

    def get_custom_topic_report(self, topic_id: str, revision: str) -> dict | None:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT r.payload FROM custom_topic_reports r
                   JOIN custom_topics t ON t.id = r.topic_id AND t.revision = r.revision
                   WHERE r.topic_id = ? AND r.revision = ?""",
                (topic_id, revision),
            ).fetchone()
            return json.loads(row["payload"]) if row else None

    def save_custom_topic_report(
        self, topic_id: str, revision: str, started_at: str, report: dict,
    ) -> dict | None:
        """Publish a result only for the current revision and latest-started attempt."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            topic = conn.execute("SELECT revision FROM custom_topics WHERE id = ?", (topic_id,)).fetchone()
            if topic is None or topic["revision"] != revision:
                return None
            previous = conn.execute(
                "SELECT started_at, payload FROM custom_topic_reports WHERE topic_id = ? AND revision = ?",
                (topic_id, revision),
            ).fetchone()
            if previous and previous["started_at"] > started_at:
                return json.loads(previous["payload"])
            if previous and not report["updated_at"]:
                stored = json.loads(previous["payload"])
                if stored["updated_at"]:
                    # Keep usable evidence and its original time through a full upstream outage.
                    report = {**stored, **{key: report[key] for key in ("coverage", "attempted_at", "trigger")}}
            payload = json.dumps(report, ensure_ascii=False, default=datetime.isoformat)
            conn.execute(
                """INSERT INTO custom_topic_reports (topic_id, revision, started_at, attempted_at, payload)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(topic_id) DO UPDATE SET revision = excluded.revision,
                      started_at = excluded.started_at, attempted_at = excluded.attempted_at, payload = excluded.payload""",
                (topic_id, revision, started_at, report["attempted_at"], payload),
            )
            return json.loads(payload)

    @staticmethod
    def _event_filters(
        q: str | None, category: str | None, tier: str | None = None, since: str | None = None,
    ) -> tuple[str, list[Any]]:
        """SQL WHERE clause for dashboard event search (payload JSON vs. free text).

        The dashboard used to filter only the loaded page, so a query silently
        missed events further down the table. Filtering here makes results
        complete and the reported totals honest. LIKE wildcards in user text are
        escaped: ``%`` typed into the search box must match a percent sign, not
        everything.

        ``tier`` accepts an exact tier or one of two aliases: ``trusted``
        (primary + authoritative) and ``unverified`` (everything else). Events
        stored before tiering existed have no field and are unverified, which is
        the conservative reading.
        """
        where: list[str] = []
        params: list[Any] = []
        if since:
            where.append(f"julianday({EVENT_RECENCY}) >= julianday(?)")
            params.append(since)
        if category:
            where.append("COALESCE(NULLIF(json_extract(payload, '$.category'), ''), '未分类') = ?")
            params.append(category)
        if tier:
            tier_expr = "json_extract(payload, '$.evidence_tier')"
            if tier == "trusted":
                where.append(f"{tier_expr} IN ('primary', 'authoritative')")
            elif tier == "unverified":
                where.append(f"COALESCE({tier_expr}, 'unknown') NOT IN ('primary', 'authoritative')")
            else:
                where.append(f"COALESCE({tier_expr}, 'unknown') = ?")
                params.append(tier)
        if q:
            escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_").lower()
            where.append(
                "(lower(json_extract(payload, '$.title')) LIKE ? ESCAPE '\\'"
                " OR lower(json_extract(payload, '$.summary')) LIKE ? ESCAPE '\\')"
            )
            params.extend([f"%{escaped}%", f"%{escaped}%"])
        return (" WHERE " + " AND ".join(where)) if where else "", params

    def list_events(
        self,
        limit: int = 50,
        sort: str = "importance",
        offset: int = 0,
        *,
        q: str | None = None,
        category: str | None = None,
        tier: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        # The trailing id tie-break is not decoration: LIMIT/OFFSET windows only
        # page correctly when the order is total, and ties on score/date are common.
        order = {
            "importance": f"importance_score DESC, julianday({EVENT_RECENCY}) DESC, id",
            "recent": f"julianday({EVENT_RECENCY}) DESC, importance_score DESC, id",
        }
        if sort not in order:
            raise ValueError(f"unknown event sort: {sort!r}")
        clause, params = self._event_filters(q, category, tier, since)
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT payload FROM events{clause} ORDER BY {order[sort]} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def event_category_counts(
        self, *, q: str | None = None, tier: str | None = None, since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Category facet for the dashboard chips: counts under the current
        search but ignoring the selected category, so the chip row keeps every
        category visible with honest whole-library counts (the client used to
        recount the loaded page, which collapsed the row once a filter ran).
        """
        clause, params = self._event_filters(q, None, tier, since)
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT json_extract(payload, '$.category') AS name, COUNT(*) AS count "
                f"FROM events{clause} GROUP BY name ORDER BY count DESC, name",
                params,
            ).fetchall()
        return [{"name": row["name"] or "未分类", "count": row["count"]} for row in rows]

    def event_tier_counts(
        self, *, q: str | None = None, category: str | None = None, since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Tier facet: counts under the current search/category, ignoring the tier filter.

        Pre-tiering payloads have no field; they are reported as ``unknown`` rather
        than disappearing, so the chip row always adds up to the library total.
        """
        clause, params = self._event_filters(q, category, None, since)
        with self.connection() as conn:
            rows = conn.execute(
                f"""SELECT CASE
                        WHEN json_extract(payload, '$.evidence_tier')
                             IN ('primary', 'authoritative', 'social', 'aggregator', 'unknown')
                        THEN json_extract(payload, '$.evidence_tier')
                        ELSE 'unknown'
                    END AS name, COUNT(*) AS count
                    FROM events{clause} GROUP BY name ORDER BY count DESC, name""",
                params,
            ).fetchall()
        return [{"name": row["name"], "count": row["count"]} for row in rows]

    def count_events(
        self, *, q: str | None = None, category: str | None = None, tier: str | None = None,
        since: str | None = None,
    ) -> int:
        clause, params = self._event_filters(q, category, tier, since)
        with self.connection() as conn:
            return conn.execute(f"SELECT COUNT(*) FROM events{clause}", params).fetchone()[0]

    def change_fingerprint(self) -> dict[str, Any]:
        """Cheap snapshot that moves whenever dashboard-visible data changes.

        The SSE endpoint polls this instead of receiving in-process notifications:
        runs also happen in *other* processes (`airadar run`, systemd timers), so
        the database, not memory, is the shared signal.
        """
        with self.connection() as conn:
            row = conn.execute(
                """SELECT
                       (SELECT COUNT(*) FROM events)                          AS events,
                       (SELECT MAX(COALESCE(last_seen, '')) FROM events)      AS last_event_seen,
                       (SELECT COUNT(*) FROM articles)                        AS articles,
                       (SELECT COUNT(*) FROM runs)                            AS runs,
                       (SELECT MAX(COALESCE(finished_at, started_at, '')) FROM runs) AS last_run_at,
                       (SELECT COUNT(*) FROM briefs)                          AS briefs,
                       (SELECT saved_at FROM aihot_snapshot WHERE id = 1)      AS aihot_saved_at,
                       (SELECT updated_at FROM breakout_snapshot WHERE id = 1) AS breakouts_updated_at,
                       (SELECT COUNT(*) FROM custom_topics)                   AS custom_topics,
                       (SELECT MAX(attempted_at) FROM custom_topic_reports)   AS last_topic_attempt_at
                   """
            ).fetchone()
        return dict(row)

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

    def get_events_in_window(self, hours: int, limit: int, *, tier: str | None = None) -> list[dict[str, Any]]:
        cutoff = (datetime.now(UTC) - timedelta(hours=max(1, hours))).isoformat()
        return self.list_events(limit, tier=tier, since=cutoff)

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
