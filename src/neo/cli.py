"""Command-line interface: `neo chat` REPL plus one-shot commands.

The same command handlers serve REPL slash commands (``/pin 3``) and shell
commands (``neo pin 3``).
"""

from __future__ import annotations

import argparse
import shlex
import sys
import threading
from dataclasses import dataclass, field
from typing import Callable

from neo import __version__
from neo.cloud import CloudError
from neo.config import ConfigError, load_config
from neo.consolidation import LockUnavailable
from neo.db import DatabaseError
from neo.keys import KeyStoreError
from neo.llm import ModelError, OllamaClient
from neo.memory import MemoryError_
from neo.prompt import PromptTooLarge
from neo.service import NeoService

USER_ERRORS = (CloudError, ConfigError, DatabaseError, KeyStoreError, ModelError, MemoryError_,
               PromptTooLarge, LockUnavailable)


@dataclass
class Ctx:
    svc: NeoService
    out: Callable[[str], None] = print
    ask: Callable[[str], str] = input
    session_id: int | None = None
    assume_yes: bool = False
    actor: str = "cli"
    stop: bool = False
    extra: dict = field(default_factory=dict)

    def confirm(self, question: str) -> bool:
        if self.assume_yes:
            return True
        try:
            return self.ask(f"{question} [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False


def _id(args: list[str]) -> int:
    if not args or not args[0].lstrip("#").isdigit():
        raise MemoryError_("Give a memory id, e.g. 12.")
    return int(args[0].lstrip("#"))


def _fmt(row) -> str:
    flags = []
    if row["status"] == "pending":
        flags.append("PENDING")
    if row["pinned"]:
        flags.append("pinned")
    if row["private"]:
        flags.append("private")
    text = row["content"].replace("\n", " ")
    if len(text) > 100:
        text = text[:97] + "..."
    return f"  #{row['id']:<4} {row['tier']:<9} {('[' + ', '.join(flags) + '] ') if flags else ''}{text}"


# -- handlers ----------------------------------------------------------------------
def cmd_help(ctx: Ctx, args):
    ctx.out(HELP)


def cmd_status(ctx: Ctx, args):
    s = ctx.svc.status()
    c = s["counts"]
    ctx.out(f"Neo {s['version']}  |  database: {s['db_path']} (schema v{s['schema_version']})")
    ctx.out(f"Models: chat {s['chat_model']}, embeddings {s['embedding_model']} (local, via Ollama)")
    ctx.out(f"Vector search: {s['vector_backend_note']}")
    ctx.out(f"Memory: {c['working_turns']} unconsolidated turns | {c['episodic']} episodic | "
            f"{c['permanent']} permanent ({c['pending']} awaiting review) | "
            f"{c['pinned']} pinned | {c['private']} private")
    if s["unindexed_memories"]:
        ctx.out(f"Unindexed: {s['unindexed_memories']} memory(ies) need `neo reindex`.")
    ctx.out(f"Idle consolidation after {s['idle_minutes']} min without a chat turn.")
    ctx.out(f"Cloud: {s['cloud']} (preset: {s['cloud_preset']}). Key storage: {s['key_storage']}")


def cmd_consolidate(ctx: Ctx, args):
    ctx.out("Consolidating now (locally)...")
    ctx.out(ctx.svc.consolidate("manual").describe())


def cmd_memories(ctx: Ctx, args):
    which = (args[0] if args else "all").lower()
    store = ctx.svc.store
    if which == "pending":
        rows = store.list(status="pending")
    elif which in ("permanent", "episodic"):
        rows = store.list(tier=which)
    elif which in ("pinned", "private"):
        rows = [r for r in store.list() if r[which]]
    elif which == "all":
        rows = store.list()
    else:
        raise MemoryError_("Use: memories [all|pending|permanent|episodic|pinned|private]")
    if not rows:
        ctx.out("No memories." if which != "pending" else "Nothing awaiting review.")
    for r in rows:
        ctx.out(_fmt(r))
    if which == "pending" and rows:
        ctx.out("Review with: approve <id> | reject <id> | edit <id> <text>  (pending memories are "
                "never used in prompts)")


def cmd_show(ctx: Ctx, args):
    r = ctx.svc.store.get(_id(args))
    prov = ctx.svc.store.provenance(r)
    ctx.out(f"#{r['id']}  tier={r['tier']}  status={r['status']}  pinned={bool(r['pinned'])}  "
            f"private={bool(r['private'])}")
    ctx.out(f"provenance: origin={prov['origin']} session={prov['session_id']} run={prov['source_run_id']} "
            f"turns={prov['source_turn_ids']}")
    ctx.out(r["content"])


def cmd_edit(ctx: Ctx, args):
    mid = _id(args)
    text = " ".join(args[1:])
    if not text:
        raise MemoryError_("Use: edit <id> <new text>")
    indexed = ctx.svc.store.edit(mid, text, ctx.actor)
    ctx.out(f"Memory #{mid} updated" + ("" if indexed else " (not re-embedded: embedding model unavailable; "
                                         "run `neo reindex` later)") + ".")


def cmd_remember(ctx: Ctx, args):
    mid, indexed = ctx.svc.store.add_user_memory(" ".join(args), ctx.actor)
    ctx.out(f"Saved permanent memory #{mid}" + ("" if indexed else " (not yet indexed; run `neo reindex`)") + ".")


def _flag(flag: str, value: bool, label: str):
    def handler(ctx: Ctx, args):
        mid = _id(args)
        ctx.svc.store.set_flag(mid, flag, value, ctx.actor)
        ctx.out(f"Memory #{mid} {label}.")
    return handler


def cmd_forget(ctx: Ctx, args):
    mid = _id(args)
    row = ctx.svc.store.get(mid)
    ctx.out(_fmt(row))
    if not ctx.confirm(f"Permanently forget memory #{mid} (and copies derived from the same conversation)?"):
        ctx.out("Nothing was deleted.")
        return
    ctx.out(ctx.svc.store.forget(mid, ctx.actor).describe())


def cmd_approve(ctx: Ctx, args):
    mid = _id(args)
    indexed = ctx.svc.store.approve(mid, ctx.actor)
    ctx.out(f"Memory #{mid} approved as permanent" + ("." if indexed else
            " (not yet indexed: embedding model unavailable; run `neo reindex`)."))


def cmd_reject(ctx: Ctx, args):
    mid = _id(args)
    ctx.svc.store.reject(mid, ctx.actor)
    ctx.out(f"Candidate #{mid} rejected and deleted.")


def cmd_export(ctx: Ctx, args):
    from pathlib import Path
    path = ctx.svc.export(Path(args[0]) if args else None, ctx.actor)
    ctx.out(f"Exported to {path} (plaintext, no credentials). Later forgets do not change this file.")


def cmd_audit(ctx: Ctx, args):
    n = int(args[0]) if args and args[0].isdigit() else 30
    import time as _t
    for e in reversed(ctx.svc.store.audit_entries(n)):
        when = _t.strftime("%Y-%m-%d %H:%M:%S", _t.localtime(e["ts"]))
        mid = f" #{e['memory_id']}" if e["memory_id"] else ""
        ctx.out(f"  {when} {e['actor']:<6} {e['action']}{mid} {e['details'] or ''}")


def cmd_reindex(ctx: Ctx, args):
    r = ctx.svc.store.reindex(ctx.actor)
    ctx.out(f"Reindexed {r['embedded']} memory(ies); removed {r['removed_old_vectors']} vector(s) "
            "from other embedding models.")


def cmd_purge(ctx: Ctx, args):
    if ctx.confirm("Delete all stored conversation turns that were already consolidated?"):
        ctx.out(f"Deleted {ctx.svc.store.purge_consolidated_turns(ctx.actor)} turn(s).")
    else:
        ctx.out("Nothing was deleted.")


def cmd_context(ctx: Ctx, args):
    r = ctx.svc.last_report
    ctx.out("No local prompt built yet in this session." if r is None else
            "Last local prompt (estimated tokens used / budget):\n" + r.describe())


def cmd_cloud(ctx: Ctx, args):
    if ctx.session_id is None:
        raise CloudError("Use /cloud inside `neo chat`.")
    text = " ".join(args)
    if not text:
        raise CloudError("Use: /cloud <message>")
    payload, provider = ctx.svc.prepare_cloud(ctx.session_id, text)
    ctx.out(payload.render())
    if not ctx.confirm(f"Send exactly this to {payload.host}?"):
        ctx.out("Not sent. Nothing left this machine.")
        return
    try:
        reply = ctx.svc.send_cloud(ctx.session_id, payload, provider, text)
    except CloudError as exc:
        raise CloudError(f"Cloud request failed: {exc} (No automatic fallback; send it without /cloud "
                         "to ask the local model.)") from None
    ctx.out(f"[Neo via {payload.provider_label}] {reply}")


def cmd_quit(ctx: Ctx, args):
    ctx.stop = True


COMMANDS: dict[str, Callable] = {
    "help": cmd_help, "status": cmd_status, "sleep": cmd_consolidate, "consolidate": cmd_consolidate,
    "memories": cmd_memories, "show": cmd_show, "edit": cmd_edit, "remember": cmd_remember,
    "pin": _flag("pinned", True, "pinned (always included in local prompts)"),
    "unpin": _flag("pinned", False, "unpinned"),
    "private": _flag("private", True, "marked private (never sent to cloud)"),
    "public": _flag("private", False, "no longer private"),
    "forget": cmd_forget, "approve": cmd_approve, "reject": cmd_reject, "export": cmd_export,
    "audit": cmd_audit, "reindex": cmd_reindex, "purge-transcripts": cmd_purge,
}
REPL_ONLY = {"context": cmd_context, "cloud": cmd_cloud, "quit": cmd_quit, "exit": cmd_quit}

HELP = """Commands (in chat prefix with '/', in the shell use `neo <command>`):
  status                    memory counts, models, vector backend, cloud state
  sleep | consolidate       consolidate the conversation into memory NOW (local)
  memories [filter]         all | pending | permanent | episodic | pinned | private
  show <id>                 full text and provenance
  edit <id> <text>          change a memory (re-embedded locally)
  remember <text>           add a permanent memory yourself
  pin|unpin <id>            always include in local prompts
  private|public <id>       private memories are never sent to cloud
  approve|reject <id>       review a pending memory candidate
  forget <id>               permanently delete a memory and derived copies
  export [path]             write a JSON export (no credentials)
  audit [n]                 recent audit records (ids/metadata only)
  reindex                   re-embed memories after changing the embedding model
  purge-transcripts         delete stored turns that were already consolidated
Chat only:
  /context                  token budget report of the last local prompt
  /cloud <message>          ask the configured cloud provider (preview + y/N first)
  /quit                     leave"""


def parse_line(line: str) -> tuple[str, list[str]]:
    """Split a REPL line; free-text commands keep their text verbatim."""
    parts = line.strip().split(None, 1)
    if not parts:
        return "", []
    name, rest = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
    if name == "edit":
        return name, rest.split(None, 1)
    if name in ("remember", "cloud"):
        return name, [rest] if rest else []
    try:
        return name, shlex.split(rest)
    except ValueError:
        return name, rest.split()


def dispatch(ctx: Ctx, name: str, args: list[str], repl: bool) -> None:
    if not name:
        return
    handler = COMMANDS.get(name) or (REPL_ONLY.get(name) if repl else None)
    if handler is None:
        ctx.out(f"Unknown command '{name}'. Try {'/help' if repl else 'neo help'}.")
        return
    try:
        handler(ctx, args)
    except USER_ERRORS as exc:
        ctx.out(f"Error: {exc}")


def run_command(ctx: Ctx, line: str, repl: bool = True) -> None:
    dispatch(ctx, *parse_line(line), repl=repl)


# -- chat REPL -------------------------------------------------------------------------
def preflight(svc: NeoService, out=print) -> bool:
    cfg = svc.config
    client = OllamaClient(cfg.get("neo", "ollama_host"))
    try:
        available = client.list_models()
    except ModelError:
        out(f"Ollama is not reachable at {client.host}.\n"
            "Neo needs a local Ollama server. Install it from https://ollama.com, start it "
            "(`ollama serve`), then pull the models once:\n"
            f"  ollama pull {cfg.get('neo', 'chat_model')}\n"
            f"  ollama pull {cfg.get('neo', 'embedding_model')}\n"
            "Neo never downloads models by itself.")
        return False
    missing = [m for m in (cfg.get("neo", "chat_model"), cfg.get("neo", "embedding_model"))
               if not client.has_model(m, available)]
    if missing:
        out("Required local model(s) are missing. Neo does not download models automatically; run:\n"
            + "\n".join(f"  ollama pull {m}" for m in missing)
            + "\n(Or choose other installed models in config.toml: [neo] chat_model / embedding_model.)")
        return False
    if not client.is_local:
        out(f"Warning: Ollama host {client.host} is not on this machine; your conversation is sent there.")
    return True


class IdleWatcher(threading.Thread):
    """Runs idle consolidation while the REPL is blocked waiting for input."""

    def __init__(self, svc: NeoService, notify: Callable[[str], None]):
        super().__init__(daemon=True, name="neo-idle-consolidation")
        self.svc = svc
        self.notify = notify
        self.stop_event = threading.Event()
        interval = float(svc.config.get("neo", "idle_consolidation_minutes")) * 60
        self.poll = max(0.2, min(30.0, interval / 4))

    def run(self) -> None:
        while not self.stop_event.wait(self.poll):
            try:
                report = self.svc.try_idle_consolidation()
            except Exception as exc:  # noqa: BLE001 - never crash the REPL from here
                self.notify(f"Idle consolidation error: {exc.__class__.__name__}")
                continue
            if report and (report.runs_completed or report.runs_failed or report.recovered_runs):
                self.notify("(idle) " + report.describe())


def chat(svc: NeoService, ask=input, out=print, check_models: bool = True) -> int:
    for w in svc.config.warnings:
        out(f"Config warning: {w}")
    if check_models and not preflight(svc, out):
        return 2
    status = svc.status()
    out(f"Neo {__version__}. Type /help for commands, /quit to leave.")
    if status["cloud"] == "disabled":
        out("Cloud escalation: DISABLED. All processing is local.")
    else:
        out(f"Cloud: {status['cloud']}. Normal messages always stay local.")
    out(f"Vector search: {status['vector_backend_note']}")
    try:
        rec = svc.consolidator().run("startup-recovery", activity_timeout=0, max_runs=0)
        if rec.recovered_runs:
            out("Recovered interrupted consolidation: " + rec.describe())
    except LockUnavailable:
        pass  # another live Neo process is consolidating or chatting
    session = svc.store.new_session()
    ctx = Ctx(svc=svc, out=out, ask=ask, session_id=session)
    watcher = IdleWatcher(svc, lambda msg: out(f"\n[Neo] {msg}"))
    watcher.start()
    try:
        while not ctx.stop:
            try:
                line = ask("> ")
            except EOFError:
                break
            except KeyboardInterrupt:
                out("")
                break
            if not line.strip():
                continue
            if line.startswith("/"):
                run_command(ctx, line[1:], repl=True)
                continue
            try:
                out_stream = sys.stdout
                out_stream.write("[Neo] ")
                out_stream.flush()
                result = svc.chat_turn(
                    session, line,
                    on_token=lambda t: (out_stream.write(t), out_stream.flush()),
                    on_wait=lambda: out("(waiting for memory consolidation to finish...)"))
                out_stream.write("\n")
                for w in result.warnings:
                    out(f"  note: {w}")
            except KeyboardInterrupt:
                out("\n(interrupted; the reply was not saved)")
            except USER_ERRORS as exc:
                out(f"\nError: {exc}")
    finally:
        watcher.stop_event.set()
        svc.store.end_session(session)
    out("Bye. Memories stay on this machine.")
    return 0


# -- entry point -------------------------------------------------------------------------
def doctor(svc: NeoService, out=print) -> int:
    s = svc.status()
    out(f"Config file : {svc.config.path} ({'exists' if svc.config.path and svc.config.path.exists() else 'defaults'})")
    out(f"Database    : {s['db_path']} (schema v{s['schema_version']}, not encrypted)")
    out(f"Vectors     : {s['vector_backend_note']}")
    out(f"Key storage : {s['key_storage']}")
    out(f"Cloud       : {s['cloud']}")
    ok = preflight(svc, out)
    if ok:
        out("Ollama      : reachable; required models present.")
    return 0 if ok else 2


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="neo", description="Neo: a local-first companion.",
                                     epilog="Other commands: " + ", ".join(COMMANDS) + " (see `neo help`).")
    parser.add_argument("--version", action="version", version=f"neo {__version__}")
    parser.add_argument("--yes", action="store_true", help="answer yes to confirmations (forget, purge)")
    parser.add_argument("command", nargs="?", default="help")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)
    if "--yes" in ns.args:
        ns.args = [a for a in ns.args if a != "--yes"]
        ns.yes = True
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    cmd = ns.command.lower()
    if cmd == "settings":
        sp = argparse.ArgumentParser(prog="neo settings")
        sp.add_argument("--port", type=int, default=None)
        sp.add_argument("--no-browser", action="store_true")
        sargs = sp.parse_args(ns.args)
    try:
        svc = NeoService.with_ollama(cfg)
    except DatabaseError as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        return 2
    try:
        if cmd == "chat":
            return chat(svc)
        if cmd == "doctor":
            return doctor(svc)
        if cmd == "settings":
            from neo.web import serve
            return serve(svc, port=sargs.port, open_browser=not sargs.no_browser)
        if cmd in COMMANDS:
            dispatch(Ctx(svc=svc, assume_yes=ns.yes), cmd, ns.args, repl=False)
            return 0
        print(f"Unknown command '{cmd}'.\n\nneo chat | neo settings | neo doctor\n{HELP}")
        return 2
    finally:
        svc.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
