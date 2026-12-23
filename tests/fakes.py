"""Test doubles: fake chat model, fake embedder, fake keyring, fake
OpenAI-compatible server (127.0.0.1 only).  No real provider is ever called."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from neo.llm import ModelError


class FakeEmbedder:
    def __init__(self, model: str = "fake-embed", dim: int = 64):
        self.model = model
        self.dim = dim
        self.fail = False
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise ModelError("fake embedder offline")
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeChat:
    """Chat replies echo the request; consolidation (json_mode) extracts
    'I like X' / 'my name is X' statements as facts."""

    name = "fake-chat"

    def __init__(self):
        self.calls: list[dict] = []
        self.fail = False
        self.garbage = False
        self.delay = 0.0
        self.reply = None

    def chat(self, messages, on_token=None, json_mode=False):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise ModelError("fake model offline")
        if json_mode:
            if self.garbage:
                return "Sure! Here is a summary: they talked. {not json"
            transcript = messages[-1]["content"]
            facts = [f"User likes {m.strip(' .!')}." for m in re.findall(r"I like ([^.\n]+)", transcript)]
            topic = transcript.splitlines()[1][:60] if len(transcript.splitlines()) > 1 else "chat"
            return "```json\n" + json.dumps({"summary": f"Talked about: {topic}", "facts": facts}) + "\n```"
        reply = self.reply or f"(fake reply to: {messages[-1]['content'][:40]})"
        if on_token:
            for piece in reply.split(" "):
                on_token(piece + " ")
        return reply


class FakeKeyring:
    def __init__(self):
        self.data: dict[tuple[str, str], str] = {}

    def set_password(self, service, user, value):
        self.data[(service, user)] = value

    def get_password(self, service, user):
        return self.data.get((service, user))

    def delete_password(self, service, user):
        if (service, user) not in self.data:
            raise KeyError(user)
        del self.data[(service, user)]


class FakeOpenAIServer:
    """Records every request. mode: 'ok' | 'redirect' | 'error'."""

    def __init__(self, mode: str = "ok", redirect_to: str = ""):
        self.requests: list[dict] = []
        self.mode = mode
        self.redirect_to = redirect_to
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.requests.append({"path": self.path, "method": self.command,
                                       "headers": dict(self.headers), "body": body})
                if outer.mode == "redirect":
                    self.send_response(307)
                    self.send_header("Location", outer.redirect_to + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.mode == "error":
                    # Misbehaving provider that echoes the credential back.
                    msg = json.dumps({"error": "bad request from " + str(self.headers.get("Authorization"))}).encode()
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "cloud says hi"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _any
            do_GET = _any

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
