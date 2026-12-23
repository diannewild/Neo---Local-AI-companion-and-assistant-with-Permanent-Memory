"""Core service layer shared by the CLI and the settings web page.

UIs call NeoService; NeoService owns the rules (budgets, privacy, consent,
audit).  Models, embeddings, cloud provider and key storage are injected
through small interfaces so they can be swapped (tests use fakes).
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from neo import __version__
from neo.cloud import CloudError, ConsentPayload, NullProvider, build_provider, validate_base_url, PRESETS
from neo.config import Config
from neo.consolidation import ConsolidationReport, Consolidator, LockUnavailable, last_failure_time
from neo.db import Database
from neo.keys import KeyStore, origin_of
from neo.llm import ChatModel, Embedder, ModelError, OllamaChat, OllamaClient, OllamaEmbedder
from neo.locking import FileLock, activity_lock_path
from neo.memory import MemoryStore
from neo.prompt import SYSTEM_PROMPT, PromptReport, build_prompt


@dataclass
class TurnResult:
    reply: str
    report: PromptReport
    warnings: list[str] = field(default_factory=list)


class NeoService:
    def __init__(self, config: Config, chat_model: ChatModel, embedder: Embedder,
                 keys: KeyStore | None = None, consolidation_hooks: dict | None = None):
        self.config = config
        self.chat_model = chat_model
        self.embedder = embedder
        self.keys = keys if keys is not None else KeyStore()
        self.consolidation_hooks = consolidation_hooks or {}
        self.db = Database(config.db_path)
        self.store = MemoryStore(self.db, embedder)
        self.turn_lock = threading.Lock()  # in-process: chat turn vs idle consolidation
        self.last_report: PromptReport | None = None

    def close(self) -> None:
        self.db.close()

    # -- construction helpers --------------------------------------------------
    @classmethod
    def with_ollama(cls, config: Config, **kw) -> "NeoService":
        client = OllamaClient(config.get("neo", "ollama_host"), config.get("neo", "request_timeout_seconds"))
        chat = OllamaChat(client, config.get("neo", "chat_model"), config.get("neo", "context_window"),
                          config.get("neo", "response_reserve"))
        emb = OllamaEmbedder(client, config.get("neo", "embedding_model"))
        return cls(config, chat, emb, **kw)

    def budgets(self) -> dict[str, int]:
        return {k: int(v) for k, v in self.config.data["budgets"].items()}

    # -- status ----------------------------------------------------------------
    def status(self) -> dict:
        cloud = self.config.data["cloud"]
        has_key = False
        try:
            has_key = self.keys.has_key(cloud["base_url"]) if cloud["base_url"] else False
        except Exception:  # noqa: BLE001
            has_key = False
        if not cloud["enabled"]:
            cloud_state = "disabled"
        elif not has_key:
            cloud_state = "enabled, but no API key stored for this host (unusable)"
        else:
            cloud_state = "enabled (used only on explicit /cloud with confirmation)"
        return {
            "version": __version__,
            "db_path": str(self.db.path),
            "schema_version": self.db.schema_version(),
            "chat_model": getattr(self.chat_model, "name", "?"),
            "embedding_model": getattr(self.embedder, "model", "?"),
            "vector_backend": self.db.vector_backend,
            "vector_backend_note": self.db.vector_backend_note,
            "unindexed_memories": len(self.store.unindexed_ids()),
            "counts": self.store.counts(),
            "cloud": cloud_state,
            "cloud_preset": PRESETS.get(cloud["preset"], PRESETS["custom"])["label"],
            "key_storage": self.keys.describe_backend(),
            "idle_minutes": self.config.get("neo", "idle_consolidation_minutes"),
        }

    # -- retrieval ---------------------------------------------------------------
    def _retrieve(self, text: str, include_private: bool):
        warnings = []
        pinned = self.store.pinned(include_private=include_private)
        pinned_ids = [r["id"] for r in pinned]
        permanent, episodic = [], []
        try:
            qvec = self.embedder.embed([text])[0]
            mem = self.config.data["memory"]
            permanent = self.store.search(qvec, "permanent", mem["permanent_top_k"],
                                          exclude_ids=pinned_ids, include_private=include_private)
            episodic = self.store.search(qvec, "episodic", mem["episodic_top_k"],
                                         exclude_ids=pinned_ids, include_private=include_private)
        except ModelError as exc:
            warnings.append(f"Memory search skipped: embedding model unavailable ({exc}).")
        unindexed = len(self.store.unindexed_ids())
        if unindexed:
            warnings.append(f"{unindexed} memory(ies) are not indexed for embedding model "
                            f"'{self.embedder.model}' and cannot be recalled; run `neo reindex`.")
        return pinned, permanent, episodic, warnings

    @staticmethod
    def _items(rows) -> list[tuple[int, str]]:
        return [(r["id"], r["content"]) for r in rows]

    # -- local chat --------------------------------------------------------------
    def chat_turn(self, session_id: int, text: str, on_token: Callable[[str], None] | None = None,
                  on_wait: Callable[[], None] | None = None) -> TurnResult:
        text = text.strip()
        with self.turn_guard(on_wait):
            history_rows = self.store.session_turns(session_id)
            pinned, permanent, episodic, warnings = self._retrieve(text, include_private=True)
            history = [(r["id"], r["role"], r["content"]) for r in history_rows]
            # Raises PromptTooLarge before anything is stored or sent.
            messages, report = build_prompt(
                budgets=self.budgets(), user_message=text, pinned=self._items(pinned),
                permanent=self._items(permanent), episodic=self._items(episodic), history=history)
            self.store.add_turn(session_id, "user", text)
            reply = self.chat_model.chat(messages, on_token=on_token)
            used_ids = report.memory_ids()
            private_used = any(
                r["private"] for r in (*pinned, *permanent, *episodic) if r["id"] in used_ids)
            tainted_history = self.store.private_tainted_turn_ids(report.history_turn_ids())
            self.store.add_turn(session_id, "assistant", reply, context_memory_ids=used_ids,
                                derived_private=private_used or bool(tainted_history))
            self.last_report = report
            return TurnResult(reply, report, warnings + report.warnings())

    @contextmanager
    def turn_guard(self, on_wait: Callable[[], None] | None = None):
        """Marks a chat turn as active for this process and for other Neo
        processes using the same database (shared activity lock)."""
        with self.turn_lock:
            alock = FileLock(activity_lock_path(self.db.path), shared=True)
            if not alock.acquire(timeout=0):
                if on_wait:
                    on_wait()
                alock.acquire()
            try:
                yield
            finally:
                alock.release()

    # -- cloud ---------------------------------------------------------------------
    def cloud_provider(self):
        return build_provider(self.config.data["cloud"], self.keys)

    def prepare_cloud(self, session_id: int, text: str) -> tuple[ConsentPayload, object]:
        provider = self.cloud_provider()
        if isinstance(provider, NullProvider):
            raise CloudError("Cloud is disabled (the default). Enable it explicitly in `neo settings`; "
                             "even then it is only used for /cloud messages you confirm.")
        if not provider.is_configured():
            raise CloudError(f"No API key stored for {provider.origin} (or no model set). "
                             "Configure it in `neo settings`.")
        text = text.strip()
        pinned, permanent, episodic, warnings = self._retrieve(text, include_private=False)
        excluded_private = self.db.execute(
            "SELECT COUNT(*) FROM memories WHERE private=1 AND status='active'").fetchone()[0]
        rows = self.store.session_turns(session_id)
        withheld = self.store.private_tainted_turn_ids([r["id"] for r in rows])
        history = [(r["id"], r["role"], r["content"]) for r in rows if r["id"] not in withheld]
        messages, report = build_prompt(
            budgets=self.budgets(), user_message=text, pinned=self._items(pinned),
            permanent=self._items(permanent), episodic=self._items(episodic), history=history)
        # Defense in depth: re-check that nothing private or pending slipped in.
        for mid in report.memory_ids():
            row = self.store.get(mid)
            if row["private"] or row["status"] != "active":
                raise CloudError("Internal safety check failed: refusing to send a private/pending memory.")
        payload = ConsentPayload(
            provider_label=provider.label, host=provider.host, model=provider.model, messages=messages,
            memory_ids=report.memory_ids(), history_turn_ids=report.history_turn_ids(),
            withheld_turn_ids=sorted(withheld), excluded_private_memories=excluded_private,
            warnings=warnings + report.warnings())
        return payload, provider

    def send_cloud(self, session_id: int, payload: ConsentPayload, provider, user_text: str) -> str:
        """Send exactly ``payload.messages`` (already shown and confirmed)."""
        meta = {"provider": payload.provider_label, "host": payload.host, "model": payload.model,
                "memory_ids": payload.memory_ids, "history_turn_ids": payload.history_turn_ids,
                "withheld_turn_ids": payload.withheld_turn_ids, "token_estimate": payload.token_estimate}
        with self.turn_guard():
            try:
                reply = provider.complete(payload.messages)
            except CloudError as exc:
                self.store.audit("cli", "cloud_call", status="error", error_kind=type(exc).__name__, **meta)
                raise
            self.store.audit("cli", "cloud_call", status="ok", **meta)
            self.store.add_turn(session_id, "user", user_text.strip(), via_cloud=True)
            self.store.add_turn(session_id, "assistant", reply, via_cloud=True,
                                context_memory_ids=payload.memory_ids)
            return reply

    def update_cloud_settings(self, *, preset: str, base_url: str, model: str, enabled: bool,
                              actor: str) -> None:
        if preset not in PRESETS:
            raise CloudError("Unknown preset.")
        base_url = validate_base_url(base_url) if base_url.strip() else ""
        if enabled and not (base_url and model.strip()):
            raise CloudError("Set a base URL and model before enabling cloud.")
        cloud = self.config.data["cloud"]
        changed_host = bool(cloud["base_url"] and base_url and
                            origin_of(cloud["base_url"]) != origin_of(base_url))
        cloud.update({"preset": preset, "base_url": base_url, "model": model.strip(), "enabled": bool(enabled)})
        self.config.save()
        self.store.audit(actor, "cloud_settings_changed", preset=preset,
                         host=origin_of(base_url) if base_url else "", model=model.strip(),
                         enabled=bool(enabled), host_changed=changed_host)

    def store_key(self, key: str, actor: str) -> str:
        base = self.config.get("cloud", "base_url")
        if not base:
            raise CloudError("Save a base URL first; the key is bound to that host.")
        origin = self.keys.store(base, key)
        self.store.audit(actor, "cloud_key_stored", host=origin, backend=self.keys.backend)
        return origin

    def remove_key(self, actor: str) -> bool:
        base = self.config.get("cloud", "base_url")
        if not base:
            return False
        ok = self.keys.delete(base)
        self.store.audit(actor, "cloud_key_removed", host=origin_of(base), removed=ok)
        return ok

    def test_cloud(self, actor: str) -> str:
        cloud = self.config.data["cloud"]
        if not cloud["base_url"] or not cloud["model"]:
            raise CloudError("Set a base URL and model first.")
        preset = PRESETS.get(cloud["preset"], PRESETS["custom"])
        from neo.cloud import OpenAICompatibleProvider
        provider = OpenAICompatibleProvider(preset["label"], cloud["base_url"], cloud["model"], self.keys,
                                            float(cloud["timeout_seconds"]))
        try:
            result = provider.test_connection()
        except CloudError:
            self.store.audit(actor, "cloud_test", host=provider.origin, status="error")
            raise
        self.store.audit(actor, "cloud_test", host=provider.origin, status="ok")
        return result

    # -- consolidation ---------------------------------------------------------------
    def consolidator(self, db: Database | None = None) -> Consolidator:
        db = db or self.db
        store = self.store if db is self.db else MemoryStore(db, self.embedder)
        return Consolidator(db, store, self.chat_model, self.config.budget("consolidation_input"),
                            hooks=self.consolidation_hooks)

    def consolidate(self, trigger: str = "manual", activity_timeout: float = 30.0) -> ConsolidationReport:
        with self.turn_lock:
            return self.consolidator().run(trigger, activity_timeout=activity_timeout)

    def idle_due(self, db: Database | None = None, now: float | None = None) -> bool:
        db = db or self.db
        store = MemoryStore(db, None)
        now = now or time.time()
        interval = float(self.config.get("neo", "idle_consolidation_minutes")) * 60
        last = store.last_activity()
        if last is None or store.unconsolidated_count() == 0:
            return False
        if now - last < interval:
            return False
        failed = last_failure_time(db)
        return failed is None or now - failed >= interval

    def try_idle_consolidation(self) -> ConsolidationReport | None:
        """Safe to call from a background thread (uses its own connection).
        Never waits: skips if a chat turn is active in this or another process."""
        if not self.turn_lock.acquire(blocking=False):
            return None
        db = Database(self.config.db_path)
        try:
            if not self.idle_due(db):
                return None
            return self.consolidator(db).run("idle", activity_timeout=0)
        except LockUnavailable:
            return None
        finally:
            db.close()
            self.turn_lock.release()

    # -- export ------------------------------------------------------------------------
    def export_json(self, actor: str) -> str:
        data = {
            "format": "neo-export",
            "neo_version": __version__,
            "schema_version": self.db.schema_version(),
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "note": "Contains your memories and conversation turns in plaintext. Contains no credentials. "
                    "Forgetting a memory later does not change this file.",
            "settings": self.config.data,
            **self.store.export_data(),
        }
        self.store.audit(actor, "export", memories=len(data["memories"]), turns=len(data["turns"]))
        return json.dumps(data, indent=2, ensure_ascii=False)

    def export(self, path: Path | None, actor: str) -> Path:
        if path is None:
            path = Path.home() / f"neo-export-{time.strftime('%Y-%m-%d-%H%M%S')}.json"
        path = Path(path).expanduser()
        text = self.export_json(actor)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path


__all__ = ["NeoService", "TurnResult", "SYSTEM_PROMPT"]
