"""API key storage, bound to the host (origin) the key was entered for.

* Preferred: the OS keyring (macOS Keychain, Windows Credential Manager,
  Linux Secret Service).  Neo refuses keyring backends that store secrets in
  plaintext files (for example ``keyrings.alt``).
* Fallback, only when no usable keyring exists: the environment variables
  ``NEO_CLOUD_API_KEY`` and ``NEO_CLOUD_API_ORIGIN``; the key is used only if
  NEO_CLOUD_API_ORIGIN matches the configured base URL's origin exactly.
* Neo never writes a secrets file and never puts keys in config, database,
  logs, exports or error messages.

Binding: the keyring entry name and its stored value both contain the
origin (scheme://host:port).  Changing the base URL to another host means no
key is found, so a key can never be sent to a host it was not entered for.
"""

from __future__ import annotations

import json
import os
from urllib.parse import urlparse

SERVICE = "neo-local-companion"
ENV_KEY = "NEO_CLOUD_API_KEY"
ENV_ORIGIN = "NEO_CLOUD_API_ORIGIN"


class KeyStoreError(Exception):
    pass


def origin_of(url: str) -> str:
    p = urlparse(url.strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise KeyStoreError("Base URL must be an http(s) URL with a host name.")
    port = p.port or (443 if p.scheme == "https" else 80)
    host = p.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    return f"{p.scheme}://{host}:{port}"


def _usable_keyring():
    """Return (keyring_module, None) or (None, reason)."""
    try:
        import keyring
        from keyring.backends import fail
    except Exception as exc:  # noqa: BLE001
        return None, f"the keyring package cannot be imported ({exc.__class__.__name__})"
    try:
        kr = keyring.get_keyring()
    except Exception as exc:  # noqa: BLE001
        return None, f"no keyring backend ({exc.__class__.__name__})"
    backends = getattr(kr, "backends", None)
    candidates = backends if backends is not None else [kr]
    usable = [
        b for b in candidates
        if not isinstance(b, fail.Keyring)
        and not type(b).__module__.startswith(("keyrings.alt", "keyring.backends.null"))
    ]
    if not usable:
        return None, ("no secure OS keyring is available (common on headless Linux, SSH sessions "
                      "and containers)")
    return keyring, None


class KeyStore:
    def __init__(self, keyring_module=None, env: dict | None = None, disable_keyring: bool = False):
        self._env = os.environ if env is None else env
        if disable_keyring:
            self._kr, self.unavailable_reason = None, "disabled"
        elif keyring_module is not None:
            self._kr, self.unavailable_reason = keyring_module, None
        else:
            self._kr, self.unavailable_reason = _usable_keyring()

    @property
    def backend(self) -> str:
        return "os-keyring" if self._kr is not None else "environment"

    def describe_backend(self) -> str:
        if self._kr is not None:
            return "OS keyring"
        return (f"OS keyring unavailable: {self.unavailable_reason}. Neo will not write a plaintext "
                f"secrets file; set {ENV_KEY} and {ENV_ORIGIN} (e.g. {ENV_ORIGIN}="
                "https://routellm.abacus.ai:443) in the environment that runs Neo instead.")

    @staticmethod
    def _account(origin: str) -> str:
        return f"cloud-api-key:{origin}"

    def store(self, base_url: str, key: str) -> str:
        origin = origin_of(base_url)
        key = key.strip()
        if not key:
            raise KeyStoreError("The API key is empty.")
        if any(ch in key for ch in "\r\n"):
            raise KeyStoreError("The API key contains line breaks.")
        if self._kr is None:
            raise KeyStoreError(self.describe_backend())
        try:
            self._kr.set_password(SERVICE, self._account(origin), json.dumps({"origin": origin, "key": key}))
        except Exception as exc:  # noqa: BLE001 - never echo the key
            raise KeyStoreError(f"Could not store the key in the OS keyring ({exc.__class__.__name__}).") from None
        return origin

    def get(self, base_url: str) -> str | None:
        origin = origin_of(base_url)
        if self._kr is not None:
            try:
                raw = self._kr.get_password(SERVICE, self._account(origin))
            except Exception:  # noqa: BLE001
                return None
            if not raw:
                return None
            try:
                data = json.loads(raw)
            except ValueError:
                return None
            if data.get("origin") != origin:
                return None
            return data.get("key") or None
        env_key, env_origin = self._env.get(ENV_KEY), self._env.get(ENV_ORIGIN)
        if env_key and env_origin:
            try:
                if origin_of(env_origin) == origin:
                    return env_key.strip()
            except KeyStoreError:
                return None
        return None

    def has_key(self, base_url: str) -> bool:
        try:
            return self.get(base_url) is not None
        except KeyStoreError:
            return False

    def delete(self, base_url: str) -> bool:
        origin = origin_of(base_url)
        if self._kr is None:
            return False
        try:
            self._kr.delete_password(SERVICE, self._account(origin))
            return True
        except Exception:  # noqa: BLE001 - not found or backend error
            return False
