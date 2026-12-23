import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from neo.cli import chat
from neo.consolidation import ConsolidationParseError, LockUnavailable, parse_model_output
from neo.locking import FileLock, activity_lock_path, consolidation_lock_path

HERE = Path(__file__).parent


def _talk(svc, *lines):
    session = svc.store.new_session()
    for line in lines:
        svc.chat_turn(session, line)
    return session


def _counts(svc):
    return {
        "episodes": svc.db.execute("SELECT COUNT(*) FROM memories WHERE tier='episodic'").fetchone()[0],
        "pending": svc.db.execute("SELECT COUNT(*) FROM memories WHERE status='pending'").fetchone()[0],
        "unconsolidated": svc.db.execute("SELECT COUNT(*) FROM turns WHERE consolidated=0").fetchone()[0],
        "claimed": svc.db.execute("SELECT COUNT(*) FROM turns WHERE consolidated=0 AND run_id IS NOT NULL").fetchone()[0],
    }


# -- parsing ---------------------------------------------------------------------
@pytest.mark.parametrize("text", ["", "   ", "no json here", "[1,2]", '{"facts": ["x"]}', '{"summary": 5}',
                                  "{broken", None])
def test_parser_rejects_bad_output(text):
    with pytest.raises(ConsolidationParseError):
        parse_model_output(text)


def test_parser_is_defensive_about_facts():
    s, facts = parse_model_output('noise {"summary": "  a   b ", "facts": ["ok fact", 3, {"text": "dict fact"}, '
                                  '"ok fact", "", "' + "x" * 900 + '"]} trailing')
    assert s == "a b"
    assert facts == ["ok fact", "dict fact"]
    s, facts = parse_model_output('{"summary": "s", "facts": "not a list"}')
    assert facts == []


# -- normal path & idempotency -------------------------------------------------------
def test_sleep_consolidates_now_and_rerun_is_idempotent(svc):
    _talk(svc, "I like green tea.", "Also I like long walks.")
    report = svc.consolidate("manual")
    assert report.runs_completed == 1 and len(report.episodes) == 1
    assert sorted(svc.store.get(i)["content"] for i in report.candidates) == [
        "User likes green tea.", "User likes long walks."]
    assert _counts(svc) == {"episodes": 1, "pending": 2, "unconsolidated": 0, "claimed": 0}
    again = svc.consolidate("manual")
    assert again.runs_completed == 0 and "Nothing to consolidate" in again.describe()
    assert _counts(svc)["pending"] == 2
    # Same fact stated again later is not duplicated as a new candidate.
    _talk(svc, "I like green tea.")
    svc.consolidate("manual")
    assert _counts(svc) == {"episodes": 2, "pending": 2, "unconsolidated": 0, "claimed": 0}
    actions = [e["action"] for e in svc.store.audit_entries()]
    assert actions.count("consolidation_completed") == 2


def test_commit_never_applies_twice(svc):
    _talk(svc, "I like chess.")
    c = svc.consolidator()
    run_id = c._claim()
    from neo.consolidation import ConsolidationReport
    r = ConsolidationReport()
    c._process(run_id, r)
    c._commit(run_id, 1, json.loads(svc.db.execute("SELECT turn_ids FROM consolidation_runs WHERE id=?",
                                                     (run_id,)).fetchone()[0]),
              "dup", ["User likes chess."], None, False, r)
    assert _counts(svc)["episodes"] == 1 and _counts(svc)["pending"] == 1


@pytest.mark.parametrize("mode", ["fail", "garbage"])
def test_model_failure_loses_nothing_and_retries(svc, mode):
    _talk(svc, "I like sushi.")
    setattr(svc.chat_model, mode, True)
    report = svc.consolidate("manual")
    assert report.runs_failed == 1 and report.episodes == []
    assert _counts(svc) == {"episodes": 0, "pending": 0, "unconsolidated": 2, "claimed": 0}
    run = svc.db.execute("SELECT status, error FROM consolidation_runs").fetchone()
    assert run["status"] == "failed" and "sushi" not in (run["error"] or "")
    setattr(svc.chat_model, mode, False)
    assert svc.consolidate("manual").runs_completed == 1
    assert _counts(svc) == {"episodes": 1, "pending": 1, "unconsolidated": 0, "claimed": 0}


def test_long_conversations_are_split_by_input_budget(svc):
    svc.config.data["budgets"]["consolidation_input"] = 60
    _talk(svc, *[f"message number {i} " * 6 for i in range(6)])
    report = svc.consolidate("manual")
    assert report.runs_completed > 1
    assert _counts(svc)["unconsolidated"] == 0


def test_forget_during_consolidation_aborts_that_run(svc):
    _talk(svc, "I like secrets.", "I like puzzles.")
    first_turn = svc.db.execute("SELECT MIN(id) FROM turns").fetchone()[0]

    def forget_turn(run_id):
        # What `forget` does from another process while the model is running.
        from neo.db import Database
        other = Database(svc.db.path)
        other.execute("DELETE FROM turns WHERE id=?", (first_turn,))
        other.close()

    svc.consolidation_hooks["before_commit"] = forget_turn
    report = svc.consolidate("manual")
    svc.consolidation_hooks.clear()
    assert report.runs_aborted >= 1
    for m in svc.store.list():
        assert first_turn not in json.loads(m["source_turn_ids"])


def test_simulated_crash_in_process_is_resumed(svc):
    _talk(svc, "I like kayaking.")

    def crash(run_id):
        raise KeyboardInterrupt("simulated crash")

    svc.consolidation_hooks["before_commit"] = crash
    with pytest.raises(KeyboardInterrupt):
        svc.consolidate("manual")
    svc.consolidation_hooks.clear()
    assert _counts(svc)["claimed"] == 2
    report = svc.consolidate("manual")
    assert report.recovered_runs == 1 and report.runs_completed == 1
    assert _counts(svc) == {"episodes": 1, "pending": 1, "unconsolidated": 0, "claimed": 0}


# -- real killed process -------------------------------------------------------------------
@pytest.mark.parametrize("stage", ["after_claim", "in_commit"])
def test_killed_process_is_recovered_without_duplicates(svc, home, tmp_path, stage):
    _talk(svc, "I like mountain biking.", "And I like espresso.")
    ready = tmp_path / "ready"
    env = dict(os.environ, NEO_HOME=str(home))
    proc = subprocess.Popen([sys.executable, str(HERE / "crash_worker.py"), stage, str(ready)], env=env)
    try:
        deadline = time.time() + 30
        while not ready.exists():
            assert proc.poll() is None, "worker exited early"
            assert time.time() < deadline, "worker never reached the stage"
            time.sleep(0.05)
        # The worker holds the consolidation lock, so we cannot run concurrently.
        with pytest.raises(LockUnavailable):
            svc.consolidate("manual", activity_timeout=0)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == -signal.SIGKILL
    # Killed mid-way: nothing half-written (the in_commit transaction rolled back).
    assert _counts(svc) == {"episodes": 0, "pending": 0, "unconsolidated": 4, "claimed": 4}
    assert svc.db.execute("SELECT status FROM consolidation_runs").fetchone()[0] == "claimed"
    report = svc.consolidate("manual")  # the dead process's OS lock is gone
    assert report.recovered_runs == 1 and report.runs_completed == 1
    assert _counts(svc) == {"episodes": 1, "pending": 2, "unconsolidated": 0, "claimed": 0}
    assert svc.consolidate("manual").runs_completed == 0
    assert _counts(svc) == {"episodes": 1, "pending": 2, "unconsolidated": 0, "claimed": 0}
    assert any(e["action"] == "consolidation_recovered" for e in svc.store.audit_entries())


# -- locking: idle vs active turn -----------------------------------------------------------
def _make_idle(svc):
    svc.config.data["neo"]["idle_consolidation_minutes"] = 0.001
    svc.db.execute("UPDATE turns SET created_at = created_at - 3600")


def test_idle_consolidation_skips_while_a_turn_is_active_in_another_process(svc, tmp_path):
    _talk(svc, "I like cycling.")
    _make_idle(svc)
    ready = tmp_path / "held"
    code = ("import sys,time; sys.path.insert(0, %r); from neo.locking import FileLock; from pathlib import Path; "
            "l=FileLock(Path(%r), shared=True); assert l.acquire(timeout=5); Path(%r).write_text('1'); time.sleep(60)"
            % (str(Path(__file__).parents[1] / "src"), str(activity_lock_path(svc.db.path)), str(ready)))
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.time() + 20
        while not ready.exists():
            assert time.time() < deadline
            time.sleep(0.05)
        assert svc.idle_due()
        assert svc.try_idle_consolidation() is None  # other process is mid-turn
        assert _counts(svc)["unconsolidated"] == 2
        with pytest.raises(LockUnavailable):
            svc.consolidate("manual", activity_timeout=0.2)
    finally:
        proc.kill()
        proc.wait()
    report = svc.try_idle_consolidation()
    assert report is not None and report.runs_completed == 1


def test_idle_consolidation_skips_while_turn_active_in_this_process(svc):
    _talk(svc, "I like running.")
    _make_idle(svc)
    with svc.turn_guard():
        result = []
        t = threading.Thread(target=lambda: result.append(svc.try_idle_consolidation()))
        t.start()
        t.join(5)
        assert result == [None]
    assert svc.try_idle_consolidation().runs_completed == 1


def test_not_idle_yet_does_nothing(svc):
    _talk(svc, "I like tennis.")
    assert not svc.idle_due()
    assert svc.try_idle_consolidation() is None


def test_concurrent_manual_consolidation_is_refused(svc):
    _talk(svc, "I like golf.")
    lock = FileLock(consolidation_lock_path(svc.db.path))
    assert lock.acquire(timeout=0)
    try:
        with pytest.raises(LockUnavailable, match="already running"):
            svc.consolidate("manual")
    finally:
        lock.release()


def test_idle_consolidation_runs_while_repl_waits_for_input(svc):
    svc.config.data["neo"]["idle_consolidation_minutes"] = 0.01  # 0.6 s
    outputs = []
    answers = iter(["I like sailing."])

    def ask(prompt):
        try:
            return next(answers)
        except StopIteration:
            pass
        # Simulate a user who walked away: block "in input()" until the
        # background watcher has consolidated, then quit.
        deadline = time.time() + 15
        while time.time() < deadline:
            if any("(idle)" in o for o in outputs):
                return "/quit"
            time.sleep(0.05)
        return "/quit"

    assert chat(svc, ask=ask, out=outputs.append, check_models=False) == 0
    assert any("(idle) Consolidation: 1 episode(s) saved, 1 memory candidate(s)" in o for o in outputs), outputs
    assert [m["content"] for m in svc.store.list(status="pending")] == ["User likes sailing."]
