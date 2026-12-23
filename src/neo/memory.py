"""Memory store: turns (working tier log), episodic and permanent memories,
embeddings, review queue, forget, and the audit log.

Audit records contain ids and metadata only, never memory or message content.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field

from neo.db import Database, pack_vector
from neo.llm import Embedder, ModelError


class MemoryError_(Exception):
    """User-facing memory operation error."""


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .!")


@dataclass
class ForgetReport:
    memory_id: int
    deleted_memory_ids: list[int] = field(default_factory=list)
    deleted_turn_ids: list[int] = field(default_factory=list)
    related_kept_ids: list[int] = field(default_factory=list)

    def describe(self) -> str:
        others = [i for i in self.deleted_memory_ids if i != self.memory_id]
        lines = [f"Memory #{self.memory_id} and its vectors were deleted."]
        if others:
            lines.append("Also deleted (derived from the same conversation text): "
                         + ", ".join(f"#{i}" for i in others) + ".")
        if self.deleted_turn_ids:
            lines.append(f"Deleted {len(self.deleted_turn_ids)} stored conversation turn(s) it "
                         "came from or that were generated with it in context.")
        if self.related_kept_ids:
            lines.append("Approved permanent memories from the same conversation were kept: "
                         + ", ".join(f"#{i}" for i in self.related_kept_ids)
                         + ". Forget them separately if needed.")
        lines.append("Note: earlier exports, backups or copies outside this database are not affected.")
        return "\n".join(lines)


class MemoryStore:
    def __init__(self, db: Database, embedder: Embedder | None):
        self.db = db
        self.embedder = embedder

    # -- audit -------------------------------------------------------------
    def audit(self, actor: str, action: str, memory_id: int | None = None, **details) -> None:
        self.db.execute(
            "INSERT INTO audit_log(ts, actor, action, memory_id, details) VALUES (?,?,?,?,?)",
            (time.time(), actor, action, memory_id, json.dumps(details, sort_keys=True)),
        )

    def audit_entries(self, limit: int = 200) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) | {"details": json.loads(r["details"])} for r in rows]

    # -- sessions & turns --------------------------------------------------
    def new_session(self) -> int:
        return self.db.execute("INSERT INTO sessions(started_at) VALUES (?)", (time.time(),)).lastrowid

    def end_session(self, session_id: int) -> None:
        self.db.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))

    def add_turn(self, session_id: int, role: str, content: str, *, via_cloud: bool = False,
                 context_memory_ids: list[int] | tuple = (), derived_private: bool = False) -> int:
        with self.db.transaction() as c:
            tid = c.execute(
                "INSERT INTO turns(session_id, role, content, created_at, via_cloud, derived_private)"
                " VALUES (?,?,?,?,?,?)",
                (session_id, role, content, time.time(), int(via_cloud), int(derived_private)),
            ).lastrowid
            c.executemany(
                "INSERT OR IGNORE INTO turn_context(turn_id, memory_id) VALUES (?,?)",
                [(tid, mid) for mid in context_memory_ids],
            )
        return tid

    def session_turns(self, session_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM turns WHERE session_id=? ORDER BY id", (session_id,)
        ).fetchall()

    def private_tainted_turn_ids(self, turn_ids: list[int]) -> set[int]:
        """Turns flagged as derived from private content, or generated with a
        memory in context that is private now."""
        if not turn_ids:
            return set()
        q = ",".join("?" * len(turn_ids))
        rows = self.db.execute(
            f"SELECT id FROM turns WHERE id IN ({q}) AND derived_private=1 "
            f"UNION SELECT tc.turn_id FROM turn_context tc JOIN memories m ON m.id=tc.memory_id "
            f"WHERE tc.turn_id IN ({q}) AND m.private=1",
            (*turn_ids, *turn_ids),
        ).fetchall()
        return {r[0] for r in rows}

    def last_activity(self) -> float | None:
        return self.db.execute("SELECT MAX(created_at) FROM turns").fetchone()[0]

    def unconsolidated_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM turns WHERE consolidated=0").fetchone()[0]

    def purge_consolidated_turns(self, actor: str) -> int:
        with self.db.transaction() as c:
            n = c.execute("DELETE FROM turns WHERE consolidated=1").rowcount
            self.audit(actor, "purge_transcripts", deleted_turns=n)
        self.db.checkpoint()
        return n

    # -- memories ----------------------------------------------------------
    def get(self, memory_id: int) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            raise MemoryError_(f"No memory #{memory_id}.")
        return row

    def list(self, tier: str | None = None, status: str | None = None) -> list[sqlite3.Row]:
        sql, params = "SELECT * FROM memories WHERE 1=1", []
        if tier:
            sql += " AND tier=?"
            params.append(tier)
        if status:
            sql += " AND status=?"
            params.append(status)
        return self.db.execute(sql + " ORDER BY id", tuple(params)).fetchall()

    def counts(self) -> dict:
        r = self.db.execute(
            "SELECT "
            "(SELECT COUNT(*) FROM turns WHERE consolidated=0),"
            "(SELECT COUNT(*) FROM memories WHERE tier='episodic'),"
            "(SELECT COUNT(*) FROM memories WHERE tier='permanent' AND status='active'),"
            "(SELECT COUNT(*) FROM memories WHERE status='pending'),"
            "(SELECT COUNT(*) FROM memories WHERE private=1),"
            "(SELECT COUNT(*) FROM memories WHERE pinned=1)"
        ).fetchone()
        return dict(zip(("working_turns", "episodic", "permanent", "pending", "private", "pinned"), r))

    def provenance(self, row: sqlite3.Row) -> dict:
        return {
            "origin": row["origin"],
            "session_id": row["session_id"],
            "source_run_id": row["source_run_id"],
            "source_turn_ids": json.loads(row["source_turn_ids"]),
        }

    def add_user_memory(self, content: str, actor: str) -> tuple[int, bool]:
        content = content.strip()
        if not content:
            raise MemoryError_("Memory text is empty.")
        now = time.time()
        with self.db.transaction() as c:
            mid = c.execute(
                "INSERT INTO memories(tier, status, content, origin, created_at, updated_at)"
                " VALUES ('permanent','active',?,'user',?,?)",
                (content, now, now),
            ).lastrowid
            self.audit(actor, "remember", mid)
        return mid, self.embed_memory(mid)

    def edit(self, memory_id: int, content: str, actor: str) -> bool:
        content = content.strip()
        if not content:
            raise MemoryError_("Memory text is empty; use forget to delete a memory.")
        self.get(memory_id)
        with self.db.transaction() as c:
            c.execute("UPDATE memories SET content=?, updated_at=? WHERE id=?",
                      (content, time.time(), memory_id))
            # Old vectors describe the old text: remove them in the same transaction.
            c.execute("DELETE FROM embeddings WHERE memory_id=?", (memory_id,))
            self.audit(actor, "edit", memory_id)
        self.db.checkpoint()
        row = self.get(memory_id)
        return self.embed_memory(memory_id) if row["status"] == "active" else True

    def set_flag(self, memory_id: int, flag: str, value: bool, actor: str) -> None:
        if flag not in ("pinned", "private"):
            raise ValueError(flag)
        self.get(memory_id)
        with self.db.transaction() as c:
            c.execute(f"UPDATE memories SET {flag}=?, updated_at=? WHERE id=?",
                      (int(value), time.time(), memory_id))
            action = {("pinned", True): "pin", ("pinned", False): "unpin",
                      ("private", True): "mark_private", ("private", False): "mark_not_private"}
            self.audit(actor, action[(flag, value)], memory_id)

    def approve(self, memory_id: int, actor: str) -> bool:
        row = self.get(memory_id)
        if row["status"] != "pending":
            raise MemoryError_(f"Memory #{memory_id} is not pending review.")
        with self.db.transaction() as c:
            c.execute("UPDATE memories SET status='active', updated_at=? WHERE id=? AND status='pending'",
                      (time.time(), memory_id))
            self.audit(actor, "approve", memory_id, **self.provenance(row))
        return self.embed_memory(memory_id)

    def reject(self, memory_id: int, actor: str) -> None:
        row = self.get(memory_id)
        if row["status"] != "pending":
            raise MemoryError_(f"Memory #{memory_id} is not pending review.")
        with self.db.transaction() as c:
            c.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            c.execute("DELETE FROM turn_context WHERE memory_id=?", (memory_id,))
            self.audit(actor, "reject", memory_id, **self.provenance(row))
        self.db.checkpoint()

    def forget(self, memory_id: int, actor: str) -> ForgetReport:
        report = ForgetReport(memory_id)
        with self.db.transaction() as c:
            row = c.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
            if row is None:
                raise MemoryError_(f"No memory #{memory_id}.")
            sources = set(json.loads(row["source_turn_ids"]))
            delete_ids = {memory_id}
            if sources:
                for other in c.execute(
                    "SELECT id, tier, status, source_turn_ids FROM memories WHERE id != ?", (memory_id,)
                ).fetchall():
                    if sources & set(json.loads(other["source_turn_ids"])):
                        if other["tier"] == "permanent" and other["status"] == "active":
                            report.related_kept_ids.append(other["id"])
                        else:  # pending candidates and episode summaries are derived copies
                            delete_ids.add(other["id"])
            q = ",".join("?" * len(delete_ids))
            ctx_turns = {r[0] for r in c.execute(
                f"SELECT turn_id FROM turn_context WHERE memory_id IN ({q})", tuple(delete_ids))}
            turn_ids = sorted(sources | ctx_turns)
            if turn_ids:
                tq = ",".join("?" * len(turn_ids))
                existing = [r[0] for r in c.execute(f"SELECT id FROM turns WHERE id IN ({tq})", tuple(turn_ids))]
                c.execute(f"DELETE FROM turns WHERE id IN ({tq})", tuple(turn_ids))
                report.deleted_turn_ids = existing
            c.execute(f"DELETE FROM turn_context WHERE memory_id IN ({q})", tuple(delete_ids))
            c.execute(f"DELETE FROM embeddings WHERE memory_id IN ({q})", tuple(delete_ids))
            c.execute(f"DELETE FROM memories WHERE id IN ({q})", tuple(delete_ids))
            report.deleted_memory_ids = sorted(delete_ids)
            self.audit(actor, "forget", memory_id,
                       deleted_memory_ids=report.deleted_memory_ids,
                       deleted_turn_ids=report.deleted_turn_ids,
                       related_kept_ids=report.related_kept_ids)
        self.db.checkpoint()
        return report

    # -- embeddings --------------------------------------------------------
    def current_space(self) -> int | None:
        if self.embedder is None:
            return None
        spaces = self.db.spaces_for_model(self.embedder.model)
        return spaces[0]["id"] if spaces else None

    def embed_memory(self, memory_id: int) -> bool:
        """Embed one memory into the current space. Returns False if the
        embedding model is unavailable (the memory stays unindexed)."""
        if self.embedder is None:
            return False
        row = self.get(memory_id)
        try:
            vec = self.embedder.embed([row["content"]])[0]
        except ModelError:
            return False
        self.store_vector(memory_id, row["content"], vec)
        return True

    def store_vector(self, memory_id: int, content: str, vec: list[float], conn=None) -> None:
        c = conn or self.db.conn
        space = self.db.space_id(self.embedder.model, len(vec))
        c.execute(
            "INSERT OR REPLACE INTO embeddings(memory_id, space_id, content_hash, vector) VALUES (?,?,?,?)",
            (memory_id, space, content_hash(content), pack_vector(vec)),
        )

    def unindexed_ids(self) -> list[int]:
        space = self.current_space()
        rows = self.db.execute(
            "SELECT m.id, m.content, e.content_hash FROM memories m "
            "LEFT JOIN embeddings e ON e.memory_id=m.id AND e.space_id=? "
            "WHERE m.status='active'", (space if space is not None else -1,)
        ).fetchall()
        return [r[0] for r in rows if r[2] != content_hash(r[1])]

    def reindex(self, actor: str) -> dict:
        """Embed every active memory with the configured model and drop
        vectors that belong to other embedding models/dimensions."""
        if self.embedder is None:
            raise MemoryError_("No embedding model configured.")
        todo = self.unindexed_ids()
        done = 0
        for mid in todo:
            if not self.embed_memory(mid):
                raise MemoryError_(
                    f"Embedding model '{self.embedder.model}' is unavailable; "
                    f"reindexed {done} of {len(todo)} memories. Nothing was lost; rerun later."
                )
            done += 1
        space = self.current_space()
        removed = 0
        if space is not None:
            with self.db.transaction() as c:
                removed = c.execute("DELETE FROM embeddings WHERE space_id != ?", (space,)).rowcount
                self.audit(actor, "reindex", embedded=done, removed_old_vectors=removed,
                           model=self.embedder.model)
        return {"embedded": done, "removed_old_vectors": removed}

    def search(self, query_vec: list[float], tier: str, k: int, *, exclude_ids=(),
               include_private: bool = True) -> list[sqlite3.Row]:
        space = self.db.space_id(self.embedder.model, len(query_vec), create=False) if self.embedder else None
        if space is None or k <= 0:
            return []
        cond = "m.tier=? AND m.status='active' AND m.pinned=0"
        params: list = [tier]
        if not include_private:
            cond += " AND m.private=0"
        if exclude_ids:
            cond += f" AND m.id NOT IN ({','.join('?' * len(exclude_ids))})"
            params.extend(exclude_ids)
        hits = self.db.nearest(space, query_vec, cond, tuple(params), k)
        rows = []
        for mid, _dist in hits:
            r = self.db.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
            if r is not None:
                rows.append(r)
        return rows

    def pinned(self, include_private: bool = True) -> list[sqlite3.Row]:
        sql = "SELECT * FROM memories WHERE pinned=1 AND status='active'"
        if not include_private:
            sql += " AND private=0"
        return self.db.execute(sql + " ORDER BY updated_at DESC, id DESC").fetchall()

    # -- export ------------------------------------------------------------
    def export_data(self) -> dict:
        def rows(sql):
            return [dict(r) for r in self.db.execute(sql).fetchall()]

        memories = rows("SELECT * FROM memories ORDER BY id")
        for m in memories:
            m["source_turn_ids"] = json.loads(m["source_turn_ids"])
        return {
            "memories": memories,
            "turns": rows("SELECT id, session_id, role, content, created_at, via_cloud, "
                          "derived_private, consolidated FROM turns ORDER BY id"),
            "turn_context": rows("SELECT * FROM turn_context ORDER BY turn_id, memory_id"),
            "sessions": rows("SELECT * FROM sessions ORDER BY id"),
            "consolidation_runs": rows("SELECT id, status, session_id, turn_ids, attempts, created_at, "
                                       "finished_at, episode_id, candidates FROM consolidation_runs"),
            "embedding_spaces": rows("SELECT * FROM embedding_spaces ORDER BY id"),
            "audit_log": [dict(e) for e in reversed(self.audit_entries(limit=1_000_000))],
        }
