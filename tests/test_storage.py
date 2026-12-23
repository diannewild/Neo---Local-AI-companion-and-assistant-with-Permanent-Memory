import sqlite3

import pytest
from fakes import FakeEmbedder

from neo.config import Config, ConfigError, load_config
from neo.db import SCHEMA_VERSION, Database, DatabaseError
from neo.memory import MemoryStore


def test_schema_version_and_secure_delete(tmp_path):
    db = Database(tmp_path / "a.db")
    assert db.schema_version() == SCHEMA_VERSION
    assert db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    db.close()
    Database(tmp_path / "a.db").close()  # re-open: migrations are idempotent


def test_newer_schema_is_refused_without_modification(tmp_path):
    p = tmp_path / "b.db"
    Database(p).close()
    c = sqlite3.connect(p)
    c.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
    c.commit()
    c.close()
    with pytest.raises(DatabaseError, match="newer"):
        Database(p)


def test_vector_backend_is_reported_and_python_fallback_matches(tmp_path, monkeypatch):
    emb = FakeEmbedder()
    texts = ["I like green tea", "the weather is rainy", "tea with milk please", "football results"]

    def ranking(db):
        store = MemoryStore(db, emb)
        for t in texts:
            store.add_user_memory(t, "test")
        q = emb.embed(["green tea"])[0]
        return [r["content"] for r in store.search(q, "permanent", 3)]

    db1 = Database(tmp_path / "v1.db")
    assert db1.vector_backend in ("sqlite-vec", "python")
    assert db1.vector_backend_note
    r1 = ranking(db1)
    monkeypatch.setenv("NEO_VECTOR_BACKEND", "python")
    db2 = Database(tmp_path / "v2.db")
    assert db2.vector_backend == "python" and "NEO_VECTOR_BACKEND" in db2.vector_backend_note
    assert ranking(db2) == r1
    assert r1[0] == "I like green tea"


def test_embedding_models_are_never_mixed_and_reindex(tmp_path):
    db = Database(tmp_path / "e.db")
    old = MemoryStore(db, FakeEmbedder("model-a", dim=64))
    mid, _ = old.add_user_memory("I like hiking in the mountains", "test")
    # Switch to a different embedding model with another dimension.
    new_emb = FakeEmbedder("model-b", dim=32)
    new = MemoryStore(db, new_emb)
    q = new_emb.embed(["hiking"])[0]
    assert new.search(q, "permanent", 5) == []  # old vectors are not used
    assert new.unindexed_ids() == [mid]
    res = new.reindex("test")
    assert res == {"embedded": 1, "removed_old_vectors": 1}
    assert [r["id"] for r in new.search(q, "permanent", 5)] == [mid]
    spaces = {r["model"]: r["dim"] for r in db.execute("SELECT * FROM embedding_spaces")}
    assert spaces == {"model-a": 64, "model-b": 32}
    assert db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 1


def test_reindex_when_embedder_offline_loses_nothing(tmp_path):
    db = Database(tmp_path / "f.db")
    emb = FakeEmbedder()
    store = MemoryStore(db, emb)
    emb.fail = True
    mid, indexed = store.add_user_memory("I like jazz", "test")
    assert not indexed and store.unindexed_ids() == [mid]
    with pytest.raises(Exception, match="unavailable"):
        store.reindex("test")
    assert store.get(mid)["content"] == "I like jazz"


def test_config_budgets_validated_and_secrets_ignored(home):
    home.mkdir(parents=True)
    (home / "config.toml").write_text('[cloud]\napi_key = "sk-should-not-be-here"\n[budgets]\nhistory = 100\n')
    cfg = load_config()
    assert cfg.budget("history") == 100
    assert any("secrets must not be stored" in w for w in cfg.warnings)
    assert "sk-should-not-be-here" not in str(cfg.data)
    cfg.data["budgets"]["history"] = 100000
    with pytest.raises(ConfigError, match="exceed"):
        cfg.validate()
    with pytest.raises(ConfigError):
        Config().set("cloud", "api_key", "x")
    cfg.data["budgets"]["history"] = 100
    cfg.save()
    assert "sk-" not in (home / "config.toml").read_text()
