"""sqlite-vec index tests: KNN search, recency, backfill and cleanup.

The JSON ``event_vectors`` table stays authoritative, so every test also checks
that the fallback path keeps working when the extension is disabled.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

from app.storage.database import Database, _ensure_sqlite_vec


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _old() -> str:
    return (datetime.now(UTC) - timedelta(days=60)).isoformat()


def _insert_event(db: Database, event_id: str, last_seen: str) -> None:
    payload = {"id": event_id, "last_seen": last_seen}
    with db.connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO events
               (id, source_count, importance_score, last_seen, payload)
               VALUES (?, 1, 0.5, ?, ?)""",
            (event_id, last_seen, json.dumps(payload)),
        )


def _insert_json_vector(db: Database, event_id: str, model: str, vector: list[float]) -> None:
    with db.connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO event_vectors (event_id, model, vector, updated_at)
               VALUES (?, ?, ?, ?)""",
            (event_id, model, json.dumps(vector), _now()),
        )


def _index_available(db: Database) -> bool:
    with db.connection() as conn:
        return _ensure_sqlite_vec(conn)


def _index_rows(db: Database, table_name: str) -> list[tuple[str, str]]:
    with db.connection() as conn:
        _ensure_sqlite_vec(conn)
        return [
            (str(row["event_id"]), str(row["last_seen"]))
            for row in conn.execute(f"SELECT event_id, last_seen FROM {table_name}")
        ]


def _index_table(db: Database, model: str, dimensions: int) -> str:
    with db.connection() as conn:
        row = conn.execute(
            "SELECT table_name FROM event_vector_indexes WHERE model = ? AND dimensions = ?",
            (model, dimensions),
        ).fetchone()
    assert row is not None
    return str(row["table_name"])


@pytest.fixture()
def database(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'radar.db'}", vector_index=True)
    db.initialize()
    if not _index_available(db):
        pytest.skip("sqlite-vec extension is not loadable on this platform")
    return db


def test_knn_search_returns_similarity_and_respects_recency(database):
    _insert_event(database, "new", _now())
    _insert_event(database, "old", _old())
    database.upsert_event_vectors(
        "fake-embed",
        {"new": [1.0, 0.0, 0.0], "old": [1.0, 0.0, 0.0]},
        {"new": _now(), "old": _old()},
    )

    hits = database.search_event_vectors("fake-embed", [1.0, 0.0, 0.0], limit=5, days=14)

    assert hits is not None
    assert [event_id for event_id, _ in hits] == ["new"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_search_returns_none_when_index_is_disabled(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'radar.db'}", vector_index=False)
    db.initialize()
    _insert_event(db, "event", _now())
    db.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]}, {"event": _now()})

    assert db.search_event_vectors("fake-embed", [1.0, 0.0]) is None
    # The JSON source of truth is still written and readable.
    assert db.get_event_vectors("fake-embed") == {"event": [1.0, 0.0]}


def test_search_backfills_an_index_from_existing_json_rows(database):
    """A database written before the index existed must work without a migration."""
    _insert_event(database, "event", _now())
    _insert_json_vector(database, "event", "fake-embed", [0.0, 1.0, 0.0])

    hits = database.search_event_vectors("fake-embed", [0.0, 1.0, 0.0])

    assert hits is not None
    assert hits[0][0] == "event"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert _index_table(database, "fake-embed", 3)


def test_upsert_updates_recency_and_backfill_removes_stale_rows(database):
    _insert_event(database, "event", _old())
    database.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]}, {"event": _old()})
    assert database.search_event_vectors("fake-embed", [1.0, 0.0], days=14) == []

    # The event is seen again: last_seen moves into the window and the index row follows.
    now = _now()
    _insert_event(database, "event", now)
    database.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]}, {"event": now})
    hits = database.search_event_vectors("fake-embed", [1.0, 0.0], days=14)
    assert hits is not None and hits[0][0] == "event"

    # Remove the JSON row but leave the event: the next search reconciles the index.
    with database.connection() as conn:
        conn.execute("DELETE FROM event_vectors WHERE event_id = 'event'")
    assert database.search_event_vectors("fake-embed", [1.0, 0.0], days=14) == []
    assert _index_rows(database, _index_table(database, "fake-embed", 2)) == []


def test_upsert_uses_event_last_seen_when_not_supplied(database):
    _insert_event(database, "event", _now())

    database.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]})

    hits = database.search_event_vectors("fake-embed", [1.0, 0.0], days=14)
    assert hits is not None and hits[0][0] == "event"


def test_backfill_updates_a_changed_centroid(database):
    _insert_event(database, "event", _now())
    database.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]}, {"event": _now()})

    with database.connection() as conn:
        conn.execute(
            "UPDATE event_vectors SET vector = ? WHERE event_id = 'event'",
            (json.dumps([0.0, 1.0]),),
        )

    hits = database.search_event_vectors("fake-embed", [0.0, 1.0])

    assert hits is not None
    assert hits[0][0] == "event"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_delete_events_removes_index_rows(database):
    _insert_event(database, "event", _now())
    database.upsert_event_vectors("fake-embed", {"event": [1.0, 0.0]}, {"event": _now()})
    table = _index_table(database, "fake-embed", 2)
    assert _index_rows(database, table)

    database.delete_events(["event"])

    assert database.search_event_vectors("fake-embed", [1.0, 0.0]) == []
    assert _index_rows(database, table) == []


def test_models_and_dimensions_get_separate_tables(database):
    _insert_event(database, "a", _now())
    _insert_event(database, "b", _now())
    database.upsert_event_vectors("model-a", {"a": [1.0, 0.0]}, {"a": _now()})
    database.upsert_event_vectors("model-b", {"b": [1.0, 0.0, 0.0]}, {"b": _now()})

    assert _index_table(database, "model-a", 2) != _index_table(database, "model-b", 3)
    assert database.search_event_vectors("model-a", [1.0, 0.0])[0][0] == "a"
    assert database.search_event_vectors("model-b", [1.0, 0.0, 0.0])[0][0] == "b"


def test_malformed_json_vector_is_ignored_by_backfill(database):
    _insert_event(database, "bad", _now())
    _insert_event(database, "good", _now())
    _insert_json_vector(database, "bad", "fake-embed", [1.0, "not-a-number"])
    _insert_json_vector(database, "good", "fake-embed", [1.0, 0.0])

    hits = database.search_event_vectors("fake-embed", [1.0, 0.0])

    assert hits is not None
    assert [event_id for event_id, _ in hits] == ["good"]
