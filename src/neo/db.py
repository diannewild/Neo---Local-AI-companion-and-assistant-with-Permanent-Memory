"""SQLite storage: connection setup, schema migrations and the vector backend.

Vectors are stored as float32 BLOBs in an ordinary table keyed by
(memory_id, embedding space).  When the sqlite-vec extension can be loaded we
use its ``vec_distance_cosine`` SQL function for (exact) nearest-neighbour
search; otherwise an exact cosine search runs in Python.  Keeping vectors in
an ordinary table means ``PRAGMA secure_delete`` zeroes them on forget.
"""

from __future__ import annotations

import math
import os
import sqlite3
import struct
import time
from pathlib import Path

SCHEMA_VERSION = 1

MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE sessions (
        id INTEGER PRIMARY KEY,
        started_at REAL NOT NULL,
        ended_at REAL
    );
    CREATE TABLE turns (
        id INTEGER PRIMARY KEY,
        session_id INTEGER NOT NULL REFERENCES sessions(id),
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at REAL NOT NULL,
        via_cloud INTEGER NOT NULL DEFAULT 0,
        derived_private INTEGER NOT NULL DEFAULT 0,
        consolidated INTEGER NOT NULL DEFAULT 0,
        run_id INTEGER
    );
    CREATE INDEX turns_session ON turns(session_id, id);
    CREATE INDEX turns_pending ON turns(consolidated, run_id);
    -- Which memories were in the local prompt that produced an assistant turn.
    CREATE TABLE turn_context (
        turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
        memory_id INTEGER NOT NULL,
        PRIMARY KEY (turn_id, memory_id)
    );
    CREATE INDEX turn_context_memory ON turn_context(memory_id);
    CREATE TABLE memories (
        id INTEGER PRIMARY KEY,
        tier TEXT NOT NULL CHECK (tier IN ('episodic', 'permanent')),
        status TEXT NOT NULL CHECK (status IN ('active', 'pending')),
        content TEXT NOT NULL,
        pinned INTEGER NOT NULL DEFAULT 0,
        private INTEGER NOT NULL DEFAULT 0,
        origin TEXT NOT NULL CHECK (origin IN ('consolidation', 'user')),
        session_id INTEGER,
        source_run_id INTEGER,
        source_ordinal INTEGER,
        source_turn_ids TEXT NOT NULL DEFAULT '[]',
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE (source_run_id, source_ordinal)
    );
    CREATE TABLE embedding_spaces (
        id INTEGER PRIMARY KEY,
        model TEXT NOT NULL,
        dim INTEGER NOT NULL,
        created_at REAL NOT NULL,
        UNIQUE (model, dim)
    );
    CREATE TABLE embeddings (
        memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
        space_id INTEGER NOT NULL REFERENCES embedding_spaces(id),
        content_hash TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (memory_id, space_id)
    );
    CREATE TABLE consolidation_runs (
        id INTEGER PRIMARY KEY,
        status TEXT NOT NULL CHECK (status IN ('claimed', 'completed', 'failed', 'aborted')),
        session_id INTEGER NOT NULL,
        turn_ids TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        finished_at REAL,
        error TEXT,
        episode_id INTEGER,
        candidates INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY,
        ts REAL NOT NULL,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        memory_id INTEGER,
        details TEXT NOT NULL DEFAULT '{}'
    );
    """,
}


class DatabaseError(Exception):
    pass


def pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - dot / (na * nb)


def _try_load_sqlite_vec(conn: sqlite3.Connection) -> str | None:
    """Return None on success, otherwise a human-readable reason."""
    if os.environ.get("NEO_VECTOR_BACKEND", "").lower() == "python":
        return "forced by NEO_VECTOR_BACKEND=python"
    if not hasattr(conn, "enable_load_extension"):
        return "this Python's sqlite3 module was built without extension loading"
    try:
        import sqlite_vec
    except ImportError:
        return "the sqlite-vec package is not installed"
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("SELECT vec_version()").fetchone()
    except Exception as exc:  # noqa: BLE001 - platform-specific failures
        return f"loading the extension failed ({exc.__class__.__name__}: {exc})"
    return None


class Database:
    """Owns one sqlite3 connection. Do not use it from two threads at the same
    time; background work (idle consolidation) opens its own Database."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30, isolation_level=None,
                                    check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.execute("PRAGMA busy_timeout = 30000")
        self.conn.execute("PRAGMA journal_mode = WAL")
        reason = _try_load_sqlite_vec(self.conn)
        self.vector_backend = "sqlite-vec" if reason is None else "python"
        self.vector_backend_note = (
            "sqlite-vec extension loaded (exact cosine search in SQL)"
            if reason is None
            else f"exact cosine search in Python; sqlite-vec unavailable: {reason}"
        )
        self.migrate()
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    # -- transactions ------------------------------------------------------
    def transaction(self) -> "_Tx":
        return _Tx(self.conn)

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def close(self) -> None:
        self.conn.close()

    # -- schema ------------------------------------------------------------
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def migrate(self) -> None:
        current = self.schema_version()
        if current > SCHEMA_VERSION:
            raise DatabaseError(
                f"Database schema version {current} is newer than this Neo "
                f"(supports {SCHEMA_VERSION}). Upgrade Neo; the database was not modified."
            )
        for version in range(current + 1, SCHEMA_VERSION + 1):
            with self.transaction():
                for stmt in _split_sql(MIGRATIONS[version]):
                    self.conn.execute(stmt)
                self.conn.execute(f"PRAGMA user_version = {version}")
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('migrated_at', ?)",
                    (str(time.time()),),
                )

    def checkpoint(self) -> None:
        """Flush the WAL into the main file and truncate it (used after forget)."""
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # -- embedding spaces & vectors ---------------------------------------
    def space_id(self, model: str, dim: int, create: bool = True) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM embedding_spaces WHERE model=? AND dim=?", (model, dim)
        ).fetchone()
        if row:
            return row[0]
        if not create:
            return None
        cur = self.conn.execute(
            "INSERT INTO embedding_spaces(model, dim, created_at) VALUES (?,?,?)",
            (model, dim, time.time()),
        )
        return cur.lastrowid

    def spaces_for_model(self, model: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM embedding_spaces WHERE model=? ORDER BY id DESC", (model,)
        ).fetchall()

    def nearest(self, space_id: int, query: list[float], candidate_sql: str,
                params: tuple, k: int) -> list[tuple[int, float]]:
        """Exact k-NN within one embedding space.

        ``candidate_sql`` is a WHERE fragment over table alias ``m`` (memories).
        """
        if k <= 0:
            return []
        base = (
            "FROM embeddings e JOIN memories m ON m.id = e.memory_id "
            f"WHERE e.space_id = ? AND ({candidate_sql})"
        )
        if self.vector_backend == "sqlite-vec":
            rows = self.conn.execute(
                f"SELECT e.memory_id, vec_distance_cosine(e.vector, ?) AS d {base} "
                "ORDER BY d ASC LIMIT ?",
                (pack_vector(query), space_id, *params, k),
            ).fetchall()
            return [(r[0], float(r[1])) for r in rows]
        rows = self.conn.execute(f"SELECT e.memory_id, e.vector {base}", (space_id, *params)).fetchall()
        scored = [(r[0], cosine_distance(query, unpack_vector(r[1]))) for r in rows]
        scored.sort(key=lambda t: (t[1], t[0]))
        return scored[:k]


def _split_sql(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip()]


class _Tx:
    """BEGIN IMMEDIATE ... COMMIT/ROLLBACK (takes the write lock up front)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.conn.execute("COMMIT")
        else:
            self.conn.execute("ROLLBACK")
