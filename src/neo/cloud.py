"""Optional cloud providers. Disabled by default and inert.

Cloud is only used on an explicit user action (``/cloud <message>``) after the
user has seen the exact payload and confirmed it.  There is never a silent
fallback in either direction.  Consolidation and embeddings are always local.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlparse

from neo import tokens
from neo.keys import KeyStore, KeyStoreError, origin_of
from neo.llm import is_loopback_host

PRESETS: dict[str, dict[str, str]] = {
    "abacus_routellm": {
        "label": "Abacus.AI RouteLLM",
        "base_url": "https://routellm.abacus.ai/v1",
        "model": "route-llm",
        "help": (
            "OpenAI-compatible model router from Abacus.AI (documented at "
            "https://abacus.ai/help/developer-platform/route-llm/chat-completions/). "
            "Enterprise workspaces use https://<workspace>.abacus.ai/v1. Use your own RouteLLM API key. "
            "This is a model router, not an agent: it has no memory of any assistant and only sees "
            "what Neo shows you before sending. This preset has not been live-tested by the Neo project."
        ),
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "help": "OpenAI's API. Use your own API key; OpenAI's terms and retention policies apply.",
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "base_url": "",
        "model": "",
        "help": "Any endpoint implementing POST <base URL>/chat/completions. HTTPS is required "
                "(plain http only for 127.0.0.1/localhost).",
    },
}


class CloudError(Exception):
    pass


def validate_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise CloudError("Base URL must look like https://host/v1.")
    if p.username or p.password:
        raise CloudError("Base URL must not contain credentials.")
    if p.query or p.fragment:
        raise CloudError("Base URL must not contain a query string or fragment.")
    if p.scheme == "http" and not is_loopback_host(p.hostname):
        raise CloudError("HTTPS is required for cloud providers (plain http only for 127.0.0.1/localhost).")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CloudError(f"The provider answered with a redirect (HTTP {code}); Neo does not follow "
                         "redirects for authenticated requests. Check the base URL.")


_OPENER = urllib.request.build_opener(_NoRedirect)


class CloudProvider(Protocol):
    id: str
    label: str
    host: str
    model: str

    def is_configured(self) -> bool: ...
    def complete(self, messages: list[dict]) -> str: ...
    def test_connection(self) -> str: ...


class NullProvider:
    id = "null"
    label = "Local only (cloud disabled)"
    host = ""
    model = ""

    def is_configured(self) -> bool:
        return False

    def complete(self, messages):
        raise CloudError("Cloud is disabled. Enable it explicitly in `neo settings`.")

    def test_connection(self):
        raise CloudError("Cloud is disabled.")


class OpenAICompatibleProvider:
    id = "openai_compat"

    def __init__(self, label: str, base_url: str, model: str, keys: KeyStore, timeout: float = 60):
        self.label = label
        self.base_url = validate_base_url(base_url)
        self.model = model.strip()
        self.keys = keys
        self.timeout = timeout
        self.host = urlparse(self.base_url).netloc
        self.origin = origin_of(self.base_url)

    def is_configured(self) -> bool:
        return bool(self.model) and self.keys.has_key(self.base_url)

    def _key(self) -> str:
        key = self.keys.get(self.base_url)
        if not key:
            raise CloudError(f"No API key is stored for {self.origin}. Keys are bound to the host they "
                             "were entered for; add one in `neo settings`.")
        return key

    def _post(self, body: dict) -> dict:
        key = self._key()
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with _OPENER.open(req, timeout=self.timeout) as resp:
                raw = resp.read(4_000_000)
        except CloudError:
            raise
        except urllib.error.HTTPError as exc:
            detail = exc.read(300).decode("utf-8", "replace").replace(key, "***")
            raise CloudError(f"Provider returned HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as exc:
            raise CloudError(f"Could not reach {self.host}: {str(exc).replace(key, '***')}") from None
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            raise CloudError("Provider returned a response that is not JSON.") from None

    @staticmethod
    def _content(data: dict) -> str:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise CloudError("Provider response did not contain a chat completion.") from None
        if not isinstance(content, str):
            raise CloudError("Provider response content is not text.")
        return content

    def complete(self, messages: list[dict]) -> str:
        return self._content(self._post({"model": self.model, "messages": messages, "stream": False}))

    def test_connection(self) -> str:
        """Sends one fixed request with no memory or conversation content."""
        content = self._content(self._post({
            "model": self.model, "stream": False, "max_tokens": 5,
            "messages": [{"role": "user", "content": "Reply with the word OK."}],
        }))
        return f"Connected to {self.host}; model '{self.model}' answered ({len(content)} characters)."


def build_provider(cloud_cfg: dict, keys: KeyStore) -> CloudProvider:
    if not cloud_cfg.get("enabled"):
        return NullProvider()
    preset = PRESETS.get(cloud_cfg.get("preset", ""), PRESETS["custom"])
    return OpenAICompatibleProvider(preset["label"], cloud_cfg["base_url"], cloud_cfg["model"], keys,
                                    float(cloud_cfg.get("timeout_seconds", 60)))


@dataclass
class ConsentPayload:
    """Exactly what will be sent; ``messages`` is the request body content."""
    provider_label: str
    host: str
    model: str
    messages: list[dict]
    memory_ids: list[int] = field(default_factory=list)
    history_turn_ids: list[int] = field(default_factory=list)
    withheld_turn_ids: list[int] = field(default_factory=list)
    excluded_private_memories: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def token_estimate(self) -> int:
        return tokens.estimate_messages(self.messages)

    def render(self) -> str:
        bar = "=" * 72
        out = [bar, "CLOUD REQUEST PREVIEW: nothing has been sent yet.", bar,
               f"Provider : {self.provider_label}",
               f"Host     : {self.host}",
               f"Model    : {self.model}",
               f"Memories : {', '.join(f'#{i}' for i in self.memory_ids) or 'none'}",
               f"History  : {len(self.history_turn_ids)} earlier turn(s) of this session",
               f"Tokens   : ~{self.token_estimate} (estimated)"]
        if self.withheld_turn_ids:
            out.append(f"Withheld : {len(self.withheld_turn_ids)} history turn(s) generated with private "
                       "memories in context (not sent)")
        if self.excluded_private_memories:
            out.append(f"Excluded : {self.excluded_private_memories} private memory(ies) (never sent)")
        out.extend(f"Note     : {w}" for w in self.warnings)
        out.append("Pending (unreviewed) memories are never sent.")
        for i, m in enumerate(self.messages, 1):
            out.append(f"--- message {i}/{len(self.messages)} [{m['role']}] ---")
            out.append(m["content"])
        out.append(bar)
        return "\n".join(out)


__all__ = ["PRESETS", "CloudError", "KeyStoreError", "ConsentPayload", "build_provider",
           "validate_base_url", "NullProvider", "OpenAICompatibleProvider"]
