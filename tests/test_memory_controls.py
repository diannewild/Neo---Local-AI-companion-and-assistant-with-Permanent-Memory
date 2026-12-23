import json

import pytest

from neo.memory import MemoryError_

TOKEN = "ZEBRAQUASAR77"


def _db_bytes(svc) -> bytes:
    svc.db.checkpoint()
    data = svc.db.path.read_bytes()
    wal = svc.db.path.with_name(svc.db.path.name + "-wal")
    if wal.exists():
        data += wal.read_bytes()
    return data


def _all_text(svc) -> str:
    out = []
    for table in ("memories", "turns", "audit_log", "consolidation_runs"):
        out.extend(json.dumps(dict(r), default=str) for r in svc.db.execute(f"SELECT * FROM {table}"))
    return "\n".join(out)


def test_forget_really_deletes_content_vectors_and_derived_copies(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, f"I like {TOKEN} music.")
    report = svc.consolidate()
    cand = report.candidates[0]
    episode = report.episodes[0]
    assert TOKEN in svc.store.get(cand)["content"]
    svc.store.approve(cand, "test")
    svc.chat_turn(session, "what music do I like?")  # generated with the memory in context
    ctx_turn = svc.db.execute("SELECT turn_id FROM turn_context WHERE memory_id=?", (cand,)).fetchone()[0]
    assert TOKEN.encode() in _db_bytes(svc)

    fr = svc.store.forget(cand, "test")
    assert set(fr.deleted_memory_ids) == {cand, episode}
    assert ctx_turn in fr.deleted_turn_ids
    assert svc.db.execute("SELECT COUNT(*) FROM embeddings WHERE memory_id IN (?,?)", (cand, episode)).fetchone()[0] == 0
    assert TOKEN not in _all_text(svc)
    assert TOKEN.encode() not in _db_bytes(svc)  # secure_delete + WAL checkpoint
    audit = [e for e in svc.store.audit_entries() if e["action"] == "forget"][0]
    assert audit["memory_id"] == cand and TOKEN not in json.dumps(audit)
    assert "exports" in fr.describe()
    # It cannot come back: rerunning consolidation extracts nothing new.
    svc.consolidate()
    assert TOKEN not in _all_text(svc)


def test_forget_pending_candidate_prevents_re_extraction(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, f"I like {TOKEN}. I like tea.")
    svc.consolidate()
    pending = svc.store.list(status="pending")
    target = [p for p in pending if TOKEN in p["content"]][0]
    fr = svc.store.forget(target["id"], "test")
    # sibling pending candidate and episode share the source text: also deleted
    assert len(fr.deleted_memory_ids) == 3
    assert svc.store.list() == []
    svc.consolidate()
    assert TOKEN not in _all_text(svc)


def test_forget_keeps_approved_siblings_but_reports_them(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, "I like tea. I like coffee.")
    svc.consolidate()
    a, b = [p["id"] for p in svc.store.list(status="pending")]
    svc.store.approve(a, "test")
    svc.store.approve(b, "test")
    fr = svc.store.forget(a, "test")
    assert fr.related_kept_ids == [b]
    assert svc.store.get(b)["status"] == "active"
    assert f"#{b}" in fr.describe()


def test_review_actions_are_audited_with_provenance_and_no_content(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, "I like pottery. I like origami.")
    svc.consolidate()
    a, b = [p["id"] for p in svc.store.list(status="pending")]
    svc.store.edit(a, "User enjoys pottery classes.", "test")
    assert svc.store.get(a)["status"] == "pending"  # editing does not approve
    svc.store.approve(a, "test")
    svc.store.reject(b, "test")
    with pytest.raises(MemoryError_):
        svc.store.get(b)
    entries = {e["action"]: e for e in svc.store.audit_entries()}
    assert entries["approve"]["details"]["source_run_id"] is not None
    assert entries["approve"]["details"]["source_turn_ids"]
    assert entries["reject"]["memory_id"] == b
    blob = json.dumps(svc.store.audit_entries())
    assert "pottery" not in blob and "origami" not in blob


def test_edit_reembeds(svc):
    mid, _ = svc.store.add_user_memory("I live near the sea", "test")
    old = svc.db.execute("SELECT content_hash, vector FROM embeddings WHERE memory_id=?", (mid,)).fetchone()
    svc.store.edit(mid, "I live in the mountains", "test")
    new = svc.db.execute("SELECT content_hash, vector FROM embeddings WHERE memory_id=?", (mid,)).fetchall()
    assert len(new) == 1 and new[0]["content_hash"] != old["content_hash"] and new[0]["vector"] != old["vector"]
    q = svc.embedder.embed(["mountains"])[0]
    assert svc.store.search(q, "permanent", 1)[0]["id"] == mid


def test_private_memory_is_used_locally_and_taints_the_reply(svc):
    mid, _ = svc.store.add_user_memory("My diary password hint is the blue door", "test")
    svc.store.set_flag(mid, "private", True, "test")
    session = svc.store.new_session()
    svc.chat_model.reply = "The hint is the blue door."
    svc.chat_turn(session, "what is my diary password hint?")
    assert mid in svc.last_report.memory_ids()
    turns = svc.store.session_turns(session)
    assert turns[-1]["derived_private"] == 1 and turns[0]["derived_private"] == 0


def test_private_consolidation_inherits_private_flag(svc):
    mid, _ = svc.store.add_user_memory("I like secret gardens", "test")
    svc.store.set_flag(mid, "private", True, "test")
    session = svc.store.new_session()
    svc.chat_turn(session, "I like secret gardens a lot, right?")
    report = svc.consolidate()
    for i in report.episodes + report.candidates:
        assert svc.store.get(i)["private"] == 1


def test_export_has_data_but_no_credentials(svc, tmp_path):
    svc.update_cloud_settings(preset="custom", base_url="https://api.example.test/v1", model="m",
                              enabled=True, actor="test")
    svc.store_key("sk-SUPERSECRET-123", "test")
    svc.store.add_user_memory("I like kites", "test")
    path = svc.export(tmp_path / "out.json", "test")
    text = path.read_text()
    data = json.loads(text)
    assert data["format"] == "neo-export" and data["memories"][0]["content"] == "I like kites"
    assert "SUPERSECRET" not in text
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert b"SUPERSECRET" not in svc.db.path.read_bytes()
    assert "SUPERSECRET" not in svc.config.path.read_text()


def test_purge_transcripts(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, "hello")
    svc.consolidate()
    svc.chat_turn(session, "not yet consolidated")
    assert svc.store.purge_consolidated_turns("test") == 2
    assert [t["content"] for t in svc.store.session_turns(session)][0] == "not yet consolidated"
