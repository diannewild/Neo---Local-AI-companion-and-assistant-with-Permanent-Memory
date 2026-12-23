import subprocess
import sys

from neo.cli import Ctx, chat, main, preflight, run_command


def test_first_run_without_ollama_prints_instructions_and_never_pulls(svc, capsys):
    svc.config.data["neo"]["ollama_host"] = "http://127.0.0.1:9"  # nothing listens here
    out = []
    assert chat(svc, ask=lambda p: "/quit", out=out.append) == 2
    text = "\n".join(out)
    assert "ollama pull mistral:7b" in text and "ollama pull nomic-embed-text" in text
    assert "never downloads models" in text


def test_repl_commands(svc):
    answers = iter(["/remember I like hot chocolate", "/memories", "I like snow.", "/sleep",
                    "/memories pending", "/context", "/status", "/pin 1", "/forget 1", "y",
                    "/nonsense", "/quit"])
    out = []
    assert chat(svc, ask=lambda p: next(answers), out=out.append, check_models=False) == 0
    text = "\n".join(out)
    assert "Cloud escalation: DISABLED. All processing is local." in text
    assert "Saved permanent memory #1" in text
    assert "Consolidation: 1 episode(s) saved, 1 memory candidate(s) awaiting your review." in text
    assert "User likes snow." in text and "PENDING" in text
    assert "total" in text  # /context budget report
    assert "Memory #1 pinned" in text
    assert "Memory #1 and its vectors were deleted." in text
    assert "Unknown command" in text


def test_forget_requires_confirmation(svc):
    mid, _ = svc.store.add_user_memory("keep me", "test")
    out = []
    run_command(Ctx(svc=svc, out=out.append, ask=lambda p: ""), f"forget {mid}")
    assert "Nothing was deleted" in "\n".join(out)
    assert svc.store.get(mid)


def test_shell_commands_via_main(home, capsys):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text('[neo]\nollama_host = "http://127.0.0.1:9"\n')
    assert main(["remember", "I", "like", "maps"]) == 0
    assert main(["memories"]) == 0
    assert "I like maps" in capsys.readouterr().out
    assert main(["forget", "1", "--yes"]) == 0
    assert "deleted" in capsys.readouterr().out
    assert main(["status"]) == 0
    assert "Cloud: disabled" in capsys.readouterr().out


def test_entry_point_runs_as_module(home):
    r = subprocess.run([sys.executable, "-m", "neo", "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "neo 0.1.0"


def test_preflight_reports_missing_models(svc, monkeypatch):
    from neo import cli
    monkeypatch.setattr(cli.OllamaClient, "list_models", lambda self: ["mistral:7b"])
    out = []
    assert not preflight(svc, out.append)
    assert "ollama pull nomic-embed-text" in out[0] and "mistral" not in out[0].split("run:")[1]
    monkeypatch.setattr(cli.OllamaClient, "list_models", lambda self: ["mistral:7b", "nomic-embed-text:latest"])
    assert preflight(svc, out.append)
