"""Local model seams: ChatModel and Embedder interfaces plus the Ollama adapter.

Anything that satisfies these two small protocols can replace Ollama (tests
use in-process fakes).  Neo never pulls models automatically.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Protocol
from urllib.parse import urlparse


class ModelError(Exception):
    pass


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], on_token: Callable[[str], None] | None = None,
             json_mode: bool = False) -> str: ...


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def is_loopback_host(host: str | None) -> bool:
    return (host or "").lower() in ("127.0.0.1", "localhost", "::1", "[::1]")


def normalize_model_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaClient:
    def __init__(self, host: str, timeout: float = 300):
        self.host = host.rstrip("/")
        self.timeout = timeout

    @property
    def is_local(self) -> bool:
        return is_loopback_host(urlparse(self.host).hostname)

    def _post(self, path: str, payload: dict, stream: bool = False):
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read(500).decode("utf-8", "replace")
            raise ModelError(f"Ollama returned HTTP {exc.code} for {path}: {body}") from None
        except (urllib.error.URLError, OSError) as exc:
            raise ModelError(f"Cannot reach Ollama at {self.host}: {exc}") from None

    def list_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ModelError(f"Cannot reach Ollama at {self.host}: {exc}") from None
        return [m.get("name", "") for m in data.get("models", [])]

    def has_model(self, name: str, available: list[str]) -> bool:
        return normalize_model_name(name) in {normalize_model_name(m) for m in available}


class OllamaChat:
    def __init__(self, client: OllamaClient, model: str, num_ctx: int, num_predict: int):
        self.client = client
        self.name = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def chat(self, messages, on_token=None, json_mode=False) -> str:
        payload = {
            "model": self.name,
            "messages": messages,
            "stream": on_token is not None,
            "options": {"num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        if json_mode:
            payload["format"] = "json"
        resp = self.client._post("/api/chat", payload)
        with resp:
            if on_token is None:
                try:
                    data = json.loads(resp.read().decode("utf-8"))
                except ValueError as exc:
                    raise ModelError(f"Malformed response from Ollama: {exc}") from None
                if "error" in data:
                    raise ModelError(f"Ollama error: {data['error']}")
                return (data.get("message") or {}).get("content", "")
            parts: list[str] = []
            for raw in resp:
                line = raw.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                if "error" in chunk:
                    raise ModelError(f"Ollama error: {chunk['error']}")
                piece = (chunk.get("message") or {}).get("content", "")
                if piece:
                    parts.append(piece)
                    on_token(piece)
                if chunk.get("done"):
                    break
            return "".join(parts)


class OllamaEmbedder:
    def __init__(self, client: OllamaClient, model: str):
        self.client = client
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client._post("/api/embed", {"model": self.model, "input": texts})
        with resp:
            try:
                data = json.loads(resp.read().decode("utf-8"))
            except ValueError as exc:
                raise ModelError(f"Malformed embedding response: {exc}") from None
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelError("Ollama returned an unexpected embedding payload.")
        return [[float(x) for x in v] for v in vectors]
