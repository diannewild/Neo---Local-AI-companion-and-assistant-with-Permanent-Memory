"""Configuration: a small TOML file with no secrets in it, ever."""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib


class ConfigError(Exception):
    pass


DEFAULTS: dict[str, dict[str, Any]] = {
    "neo": {
        "chat_model": "mistral:7b",
        "embedding_model": "nomic-embed-text",
        "ollama_host": "http://127.0.0.1:11434",
        "db_path": "",  # empty = <neo home>/neo.db
        "idle_consolidation_minutes": 10.0,
        "context_window": 8192,
        "response_reserve": 1024,
        "request_timeout_seconds": 300,
    },
    # Estimated-token budgets for every prompt section.
    "budgets": {
        "system": 400,
        "pinned": 400,
        "permanent": 600,
        "episodic": 600,
        "history": 2000,
        "user_message": 1500,
        "consolidation_input": 3000,
    },
    "memory": {
        "permanent_top_k": 5,
        "episodic_top_k": 3,
    },
    "cloud": {
        "enabled": False,
        "preset": "abacus_routellm",
        "base_url": "https://routellm.abacus.ai/v1",
        "model": "route-llm",
        "timeout_seconds": 60,
    },
    "settings_ui": {
        "port": 11436,
    },
}

PROMPT_SECTIONS = ("system", "pinned", "permanent", "episodic", "history", "user_message")
SECRET_LIKE_KEYS = ("api_key", "apikey", "token", "secret", "password")


def neo_home() -> Path:
    env = os.environ.get("NEO_HOME")
    if env:
        return Path(env).expanduser()
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "neo"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "neo"


@dataclass
class Config:
    data: dict[str, dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def get(self, section: str, key: str) -> Any:
        return self.data[section][key]

    def set(self, section: str, key: str, value: Any) -> None:
        if section not in DEFAULTS or key not in DEFAULTS[section]:
            raise ConfigError(f"Unknown setting [{section}] {key}")
        if any(s in key.lower() for s in SECRET_LIKE_KEYS):
            raise ConfigError("Secrets are never stored in the config file.")
        self.data[section][key] = _coerce(DEFAULTS[section][key], value, f"[{section}] {key}")

    @property
    def home(self) -> Path:
        return self.path.parent if self.path else neo_home()

    @property
    def db_path(self) -> Path:
        p = self.data["neo"]["db_path"]
        return Path(p).expanduser() if p else self.home / "neo.db"

    def budget(self, section: str) -> int:
        return int(self.data["budgets"][section])

    def validate(self) -> None:
        for name, value in self.data["budgets"].items():
            if int(value) <= 0:
                raise ConfigError(f"Budget [budgets] {name} must be positive.")
        total = sum(self.budget(s) for s in PROMPT_SECTIONS) + int(self.get("neo", "response_reserve"))
        window = int(self.get("neo", "context_window"))
        if total > window:
            raise ConfigError(
                f"Prompt budgets ({total} tokens incl. response reserve) exceed "
                f"context_window ({window}). Lower [budgets] or raise [neo] context_window."
            )
        if float(self.get("neo", "idle_consolidation_minutes")) <= 0:
            raise ConfigError("[neo] idle_consolidation_minutes must be > 0.")

    def save(self) -> None:
        path = self.path or (neo_home() / "config.toml")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(dump_toml(self.data), encoding="utf-8")
        os.replace(tmp, path)
        self.path = path


def _coerce(default: Any, value: Any, label: str) -> Any:
    try:
        if isinstance(default, bool):
            if isinstance(value, str):
                if value.lower() in ("true", "1", "yes", "on"):
                    return True
                if value.lower() in ("false", "0", "no", "off", ""):
                    return False
                raise ValueError(value)
            return bool(value)
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ConfigError(f"Invalid value for {label}: {value!r}") from None


def load_config(path: Path | None = None) -> Config:
    path = path or (neo_home() / "config.toml")
    cfg = Config(path=path)
    if path.exists():
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Cannot parse {path}: {exc}") from None
        for section, values in raw.items():
            if section not in DEFAULTS or not isinstance(values, dict):
                cfg.warnings.append(f"Ignoring unknown config section [{section}]")
                continue
            for key, value in values.items():
                if any(s in key.lower() for s in SECRET_LIKE_KEYS):
                    cfg.warnings.append(
                        f"Ignoring [{section}] {key}: secrets must not be stored in config files."
                    )
                    continue
                if key not in DEFAULTS[section]:
                    cfg.warnings.append(f"Ignoring unknown setting [{section}] {key}")
                    continue
                cfg.data[section][key] = _coerce(DEFAULTS[section][key], value, f"[{section}] {key}")
    cfg.validate()
    return cfg


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{s}"'


def dump_toml(data: dict[str, dict[str, Any]]) -> str:
    out = ["# Neo configuration. Secrets (API keys) are NEVER stored here.", ""]
    for section, values in data.items():
        out.append(f"[{section}]")
        out.extend(f"{k} = {_toml_value(v)}" for k, v in values.items())
        out.append("")
    return "\n".join(out)
