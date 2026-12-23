"""Consolidation: turn the working-tier log into an episode summary plus
candidate permanent memories that wait in a PENDING review queue.

Crash safety and idempotency:
1. claim   (one transaction): a run row records the exact turn ids it owns,
           and those turns are marked with the run id.
2. model   (no transaction): summarize/extract locally; output parsed defensively.
3. commit  (one transaction): insert episode + candidates (UNIQUE per run and
           ordinal), mark turns consolidated, mark run completed.

A crash between the steps leaves a 'claimed' run.  Runs are executed only
while holding the cross-process consolidation lock (an OS file lock released
automatically when a process dies), so any 'claimed' run found while holding
it belongs to a dead process and is resumed with the same turn ids.  Any
failure releases the turns again: nothing is lost.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from neo import tokens
from neo.db import Database
from neo.llm import ChatModel, ModelError
from neo.locking import FileLock, activity_lock_path, consolidation_lock_path
from neo.memory import MemoryStore, normalize

MAX_FACTS = 10
MAX_FACT_CHARS = 500
MAX_SUMMARY_CHARS = 2000

CONSOLIDATION_SYSTEM = (
    "You turn a conversation transcript into memory. Respond with ONLY a JSON object of the form "
    '{"summary": "...", "facts": ["...", "..."]}. '
    '"summary": 1-4 sentences describing what was discussed. '
    '"facts": durable facts or preferences the USER stated about themselves that are worth '
    "remembering long-term, each a short standalone sentence; use [] if there are none. "
    "Never invent anything that is not in the transcript."
)


class ConsolidationParseError(Exception):
    pass


class LockUnavailable(Exception):
    pass


@dataclass
class ConsolidationReport:
    runs_completed: int = 0
    runs_failed: int = 0
    runs_aborted: int = 0
    recovered_runs: int = 0
    episodes: list[int] = field(default_factory=list)
    candidates: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if not (self.runs_completed or self.runs_failed or self.runs_aborted):
            base = "Nothing to consolidate."
        else:
            base = (f"Consolidation: {len(self.episodes)} episode(s) saved, "
                    f"{len(self.candidates)} memory candidate(s) awaiting your review.")
        parts = [base]
        if self.recovered_runs:
            parts.append(f"Recovered {self.recovered_runs} interrupted run(s).")
        if self.runs_failed:
            parts.append(f"{self.runs_failed} run(s) failed; the conversation was kept and will be retried.")
        parts.extend(self.errors)
        parts.extend(self.notes)
        return " ".join(parts)


def parse_model_output(text: str) -> tuple[str, list[str]]:
    """Defensive parsing of the consolidation model's output."""
    if not isinstance(text, str) or not text.strip():
        raise ConsolidationParseError("empty model output")
    data = None
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except ValueError:
                data = None
    if not isinstance(data, dict):
        raise ConsolidationParseError("model output is not a JSON object")
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ConsolidationParseError("model output has no summary")
    summary = " ".join(summary.split())[:MAX_SUMMARY_CHARS]
    raw_facts = data.get("facts", [])
    if not isinstance(raw_facts, list):
        raw_facts = []
    facts, seen = [], set()
    for f in raw_facts:
        if isinstance(f, dict):
            f = f.get("text") or f.get("fact")
        if not isinstance(f, str):
            continue
        f = " ".join(f.split())
        if len(f) < 3 or len(f) > MAX_FACT_CHARS or normalize(f) in seen:
            continue
        seen.add(normalize(f))
        facts.append(f)
        if len(facts) >= MAX_FACTS:
            break
    return summary, facts


class Consolidator:
    def __init__(self, db: Database, store: MemoryStore, model: ChatModel, input_budget: int,
                 hooks: dict[str, Callable[[int], None]] | None = None):
        self.db = db
        self.store = store
        self.model = model
        self.input_budget = input_budget
        self.hooks = hooks or {}

    def _hook(self, name: str, run_id: int) -> None:
        if name in self.hooks:
            self.hooks[name](run_id)

    # -- entry point -------------------------------------------------------
    def run(self, trigger: str, activity_timeout: float = 0.0,
            max_runs: int = 50) -> ConsolidationReport:
        """Consolidate all unconsolidated turns now.

        Raises LockUnavailable if a chat turn is active (activity lock) or
        another consolidation is running, after waiting activity_timeout.
        """
        clock = FileLock(consolidation_lock_path(self.db.path))
        if not clock.acquire(timeout=0):
            raise LockUnavailable("Another consolidation is already running.")
        try:
            alock = FileLock(activity_lock_path(self.db.path))
            if not alock.acquire(timeout=activity_timeout):
                raise LockUnavailable("A chat turn is in progress; consolidation did not start.")
            try:
                return self._run_locked(trigger, max_runs)
            finally:
                alock.release()
        finally:
            clock.release()

    def _run_locked(self, trigger: str, max_runs: int) -> ConsolidationReport:
        report = ConsolidationReport()
        # Any 'claimed' run now belongs to a dead process: resume it.
        for row in self.db.execute(
            "SELECT id FROM consolidation_runs WHERE status='claimed' ORDER BY id"
        ).fetchall():
            report.recovered_runs += 1
            self.store.audit("system", "consolidation_recovered", run_id=row[0])
            self._process(row[0], report)
        for _ in range(max_runs):
            run_id = self._claim()
            if run_id is None:
                break
            self.store.audit("system", "consolidation_started", run_id=run_id, trigger=trigger)
            self._process(run_id, report)
            if report.runs_failed:
                break  # don't hammer a failing model; the rest stays queued
        return report

    # -- steps ---------------------------------------------------------------
    def _claim(self) -> int | None:
        with self.db.transaction() as c:
            first = c.execute(
                "SELECT session_id FROM turns WHERE consolidated=0 AND run_id IS NULL ORDER BY id LIMIT 1"
            ).fetchone()
            if first is None:
                return None
            rows = c.execute(
                "SELECT id, content FROM turns WHERE session_id=? AND consolidated=0 AND run_id IS NULL "
                "ORDER BY id", (first[0],)
            ).fetchall()
            ids, used = [], 0
            for r in rows:
                cost = tokens.estimate(r["content"]) + tokens.MESSAGE_OVERHEAD
                if ids and used + cost > self.input_budget:
                    break
                ids.append(r["id"])
                used += cost
            run_id = c.execute(
                "INSERT INTO consolidation_runs(status, session_id, turn_ids, created_at) "
                "VALUES ('claimed', ?, ?, ?)", (first[0], json.dumps(ids), time.time())
            ).lastrowid
            c.execute(
                f"UPDATE turns SET run_id=? WHERE id IN ({','.join('?' * len(ids))})", (run_id, *ids)
            )
        self._hook("after_claim", run_id)
        return run_id

    def _transcript(self, turns) -> tuple[str, bool]:
        lines, truncated = [], False
        per_turn_budget = self.input_budget
        for t in turns:
            text = t["content"]
            if tokens.estimate(text) > per_turn_budget:
                text = tokens.truncate(text, per_turn_budget)
                truncated = True
            lines.append(f"{'User' if t['role'] == 'user' else 'Assistant'}: {text}")
        return "\n".join(lines), truncated

    def _process(self, run_id: int, report: ConsolidationReport) -> None:
        run = self.db.execute("SELECT * FROM consolidation_runs WHERE id=?", (run_id,)).fetchone()
        turn_ids = json.loads(run["turn_ids"])
        self.db.execute("UPDATE consolidation_runs SET attempts=attempts+1 WHERE id=?", (run_id,))
        q = ",".join("?" * len(turn_ids))
        turns = self.db.execute(f"SELECT * FROM turns WHERE id IN ({q}) ORDER BY id", tuple(turn_ids)).fetchall()
        if len(turns) != len(turn_ids):
            self._abort(run_id, report, "some turns were forgotten before consolidation finished")
            return
        transcript, truncated = self._transcript(turns)
        if truncated:
            report.notes.append(f"Run #{run_id}: a very long turn was truncated in the consolidation input.")
        private = bool(self.store.private_tainted_turn_ids(turn_ids))
        try:
            output = self.model.chat(
                [{"role": "system", "content": CONSOLIDATION_SYSTEM},
                 {"role": "user", "content": "Transcript:\n" + transcript}],
                json_mode=True,
            )
            summary, facts = parse_model_output(output)
            vector = None
            if self.store.embedder is not None:
                try:
                    vector = self.store.embedder.embed([summary])[0]
                except ModelError:
                    report.notes.append("Episode saved without an embedding (embedding model unavailable); "
                                        "run `neo reindex` later.")
        except (ModelError, ConsolidationParseError) as exc:
            self._fail(run_id, report, exc)
            return
        self._hook("before_commit", run_id)
        self._commit(run_id, run["session_id"], turn_ids, summary, facts, vector, private, report)

    def _commit(self, run_id, session_id, turn_ids, summary, facts, vector, private, report) -> None:
        now = time.time()
        src = json.dumps(turn_ids)
        q = ",".join("?" * len(turn_ids))
        with self.db.transaction() as c:
            status = c.execute("SELECT status FROM consolidation_runs WHERE id=?", (run_id,)).fetchone()[0]
            if status != "claimed":
                return  # already applied by an earlier attempt; never apply twice
            present = c.execute(f"SELECT COUNT(*) FROM turns WHERE id IN ({q})", tuple(turn_ids)).fetchone()[0]
            if present != len(turn_ids):
                c.execute("UPDATE consolidation_runs SET status='aborted', finished_at=? WHERE id=?", (now, run_id))
                c.execute("UPDATE turns SET run_id=NULL WHERE run_id=? AND consolidated=0", (run_id,))
                report.runs_aborted += 1
                return
            cur = c.execute(
                "INSERT OR IGNORE INTO memories(tier, status, content, private, origin, session_id, "
                "source_run_id, source_ordinal, source_turn_ids, created_at, updated_at) "
                "VALUES ('episodic','active',?,?,'consolidation',?,?,0,?,?,?)",
                (summary, int(private), session_id, run_id, src, now, now),
            )
            episode_id = cur.lastrowid if cur.rowcount else c.execute(
                "SELECT id FROM memories WHERE source_run_id=? AND source_ordinal=0", (run_id,)).fetchone()[0]
            if vector is not None:
                self.store.store_vector(episode_id, summary, vector, conn=c)
            existing = {normalize(r[0]) for r in c.execute(
                "SELECT content FROM memories WHERE tier='permanent'").fetchall()}
            new_candidates = []
            for ordinal, fact in enumerate(facts, start=1):
                if normalize(fact) in existing:
                    continue
                existing.add(normalize(fact))
                cur = c.execute(
                    "INSERT OR IGNORE INTO memories(tier, status, content, private, origin, session_id, "
                    "source_run_id, source_ordinal, source_turn_ids, created_at, updated_at) "
                    "VALUES ('permanent','pending',?,?,'consolidation',?,?,?,?,?,?)",
                    (fact, int(private), session_id, run_id, ordinal, src, now, now),
                )
                if cur.rowcount:
                    new_candidates.append(cur.lastrowid)
            c.execute(f"UPDATE turns SET consolidated=1, run_id=? WHERE id IN ({q})", (run_id, *turn_ids))
            c.execute(
                "UPDATE consolidation_runs SET status='completed', finished_at=?, episode_id=?, candidates=?, "
                "error=NULL WHERE id=?", (now, episode_id, len(new_candidates), run_id))
            self.store.audit("system", "consolidation_completed", episode_id, run_id=run_id,
                             session_id=session_id, source_turn_ids=turn_ids,
                             pending_candidate_ids=new_candidates)
            self._hook("in_commit", run_id)
        report.runs_completed += 1
        report.episodes.append(episode_id)
        report.candidates.extend(new_candidates)

    def _fail(self, run_id: int, report: ConsolidationReport, exc: Exception) -> None:
        # Error text is generic (no model output / content is stored).
        kind = "model unavailable" if isinstance(exc, ModelError) else "unparseable model output"
        with self.db.transaction() as c:
            c.execute("UPDATE consolidation_runs SET status='failed', finished_at=?, error=? WHERE id=?",
                      (time.time(), kind, run_id))
            c.execute("UPDATE turns SET run_id=NULL WHERE run_id=? AND consolidated=0", (run_id,))
            self.store.audit("system", "consolidation_failed", run_id=run_id, reason=kind)
        report.runs_failed += 1
        report.errors.append(f"Run #{run_id} failed ({kind}).")

    def _abort(self, run_id: int, report: ConsolidationReport, why: str) -> None:
        with self.db.transaction() as c:
            c.execute("UPDATE consolidation_runs SET status='aborted', finished_at=?, error=? WHERE id=?",
                      (time.time(), why, run_id))
            c.execute("UPDATE turns SET run_id=NULL WHERE run_id=? AND consolidated=0", (run_id,))
        report.runs_aborted += 1


def last_failure_time(db: Database) -> float | None:
    return db.execute("SELECT MAX(finished_at) FROM consolidation_runs WHERE status='failed'").fetchone()[0]
