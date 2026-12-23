"""`neo settings`: an on-demand local web page (stdlib only).

Security model:
* binds to 127.0.0.1 only (no LAN option in V1);
* a random per-launch token is required (given once in the printed URL, then
  kept in a SameSite=Strict, HttpOnly cookie);
* the Host header must be 127.0.0.1:<port> or localhost:<port> (blocks DNS
  rebinding); state changes are POST-only and require a matching Origin (or
  Referer) header plus the token as a form field (blocks CSRF);
* every dynamic value is HTML-escaped; strict CSP; no external assets;
* the API key is accepted in a password field, never displayed, logged or
  written anywhere except the OS keyring.
"""

from __future__ import annotations

import hmac
import html
import secrets
import time
import webbrowser
from http import cookies
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

from neo.cloud import PRESETS, CloudError
from neo.keys import KeyStoreError, origin_of
from neo.memory import MemoryError_
from neo.service import NeoService

MAX_BODY = 1_000_000


def e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _css() -> bytes:
    try:
        return resources.files("neo").joinpath("static/style.css").read_bytes()
    except (FileNotFoundError, OSError):
        return b""


class SettingsServer(HTTPServer):
    allow_reuse_address = False

    def __init__(self, svc: NeoService, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.svc = svc
        self.token = secrets.token_urlsafe(32)
        self.port = self.server_address[1]
        self.flash: str | None = None
        self.stopping = False

    @property
    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    @property
    def allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self.allowed_hosts}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    @property
    def cookie_name(self) -> str:
        return f"neo_settings_{self.port}"


class Handler(BaseHTTPRequestHandler):
    server: SettingsServer
    server_version = "neo-settings"
    sys_version = ""

    def log_message(self, fmt, *args):  # no request logging (paths may carry the token)
        pass

    # -- plumbing ----------------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str = "text/html; charset=utf-8",
              extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'self'; img-src 'self'; form-action 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _deny(self, status: int, message: str) -> None:
        self._send(status, f"<!doctype html><html lang='en'><title>Neo settings</title>"
                           f"<p>{e(message)}</p></html>".encode())

    def _redirect(self, location: str, extra: dict | None = None) -> None:
        self._send(303, b"", extra={"Location": location, **(extra or {})})

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "").lower() in self.server.allowed_hosts

    def _token_ok(self, query: dict) -> bool:
        tok = self.server.token
        jar = cookies.SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie") or "")
        except cookies.CookieError:
            pass
        morsel = jar.get(self.server.cookie_name)
        if morsel and hmac.compare_digest(morsel.value, tok):
            return True
        return hmac.compare_digest((query.get("token") or [""])[0], tok)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None:
            return origin in self.server.allowed_origins
        referer = self.headers.get("Referer")
        if referer:
            p = urlparse(referer)
            return f"{p.scheme}://{p.netloc}" in self.server.allowed_origins
        return False

    def _guard(self) -> dict | None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if not self._host_ok():
            self._deny(403, "Host not allowed. Open the URL printed by `neo settings`.")
            return None
        if not self._token_ok(query):
            self._deny(403, "Missing or invalid access token. Open the URL printed by `neo settings`.")
            return None
        return query

    # -- GET -----------------------------------------------------------------------------
    def do_GET(self):
        query = self._guard()
        if query is None:
            return
        path = urlparse(self.path).path
        if "token" in query:  # move token from URL into a strict cookie
            ck = (f"{self.server.cookie_name}={self.server.token}; HttpOnly; SameSite=Strict; Path=/")
            # A 200 page plus a same-origin refresh (not a 303): when the link is
            # opened from another site/app, browsers withhold Strict cookies on a
            # cross-site redirect chain, but send them on this same-site follow-up.
            dest = html.escape("/" + (path or "/").lstrip("/"), quote=True)
            body = (f"<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='0;url={dest}'>"
                    f"<title>Neo settings</title><p><a href='{dest}'>Continue to Neo settings</a></p>")
            self._send(200, body.encode("utf-8"), extra={"Set-Cookie": ck})
            return
        if path == "/static/style.css":
            self._send(200, _css(), "text/css; charset=utf-8")
            return
        pages = {"/": self.page_overview, "/cloud": self.page_cloud, "/memories": self.page_memories,
                 "/memory": self.page_memory, "/audit": self.page_audit, "/export": self.page_export}
        page = pages.get(path)
        if page is None:
            self._deny(404, "Not found.")
            return
        try:
            title, body = page(query)
        except MemoryError_ as exc:
            title, body = "Error", f"<p role='alert'>{e(exc)}</p>"
        self._send(200, self.layout(title, body).encode("utf-8"))

    # -- POST ----------------------------------------------------------------------------
    def do_POST(self):
        if self._guard() is None:
            return
        if not self._origin_ok():
            self._deny(403, "Cross-origin request refused.")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self._deny(413, "Request too large.")
            return
        form = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode("utf-8", "replace"),
                                              keep_blank_values=True).items()}
        if not hmac.compare_digest(form.get("csrf", ""), self.server.token):
            self._deny(403, "Missing or invalid form token.")
            return
        path = urlparse(self.path).path
        svc = self.server.svc
        back = form.get("back") if form.get("back", "").startswith("/") else "/"
        try:
            if path == "/export":
                body = svc.export_json("web").encode("utf-8")
                name = f"neo-export-{time.strftime('%Y-%m-%d-%H%M%S')}.json"
                self._send(200, body, "application/json; charset=utf-8",
                           {"Content-Disposition": f'attachment; filename="{name}"'})
                return
            if path == "/shutdown":
                self.server.stopping = True
                self._send(200, self.layout("Stopped", "<p>Neo settings server stopped. You can close "
                                            "this tab.</p>", nav=False).encode())
                return
            msg = self.handle_action(path, form, svc)
        except (CloudError, KeyStoreError, MemoryError_, ValueError) as exc:
            msg = f"Error: {exc}"
        self.server.flash = msg
        self._redirect(back)

    def handle_action(self, path: str, form: dict, svc: NeoService) -> str:
        store = svc.store
        if path == "/cloud/save":
            svc.update_cloud_settings(preset=form.get("preset", ""), base_url=form.get("base_url", ""),
                                      model=form.get("model", ""), enabled=form.get("enabled") == "on",
                                      actor="web")
            return "Cloud settings saved."
        if path == "/cloud/preset":
            preset = form.get("preset", "")
            if preset not in PRESETS:
                raise CloudError("Unknown preset.")
            p = PRESETS[preset]
            svc.update_cloud_settings(preset=preset, base_url=p["base_url"], model=p["model"],
                                      enabled=False, actor="web")
            return (f"Preset '{p['label']}' applied. Cloud stays DISABLED until you tick 'Enable cloud' "
                    "and save.")
        if path == "/cloud/key":
            origin = svc.store_key(form.get("api_key", ""), "web")
            return f"API key saved in the OS keyring, bound to {origin}."
        if path == "/cloud/key/remove":
            return "API key removed." if svc.remove_key("web") else "No stored key found for this host."
        if path == "/cloud/test":
            return svc.test_cloud("web")
        mid = int(form.get("id", "0") or 0)
        if path == "/memory/edit":
            ok = store.edit(mid, form.get("content", ""), "web")
            return f"Memory #{mid} updated." + ("" if ok else " Not re-embedded (embedding model unavailable).")
        if path == "/memory/flag":
            flag = form.get("flag")
            if flag not in ("pinned", "private"):
                raise ValueError("unknown flag")
            store.set_flag(mid, flag, form.get("value") == "1", "web")
            return f"Memory #{mid} updated."
        if path == "/memory/approve":
            ok = store.approve(mid, "web")
            return f"Memory #{mid} approved." + ("" if ok else " Not indexed yet (run `neo reindex`).")
        if path == "/memory/reject":
            store.reject(mid, "web")
            return f"Candidate #{mid} rejected and deleted."
        if path == "/memory/forget":
            if form.get("confirm") != "yes":
                return "Not deleted: tick the confirmation box to forget a memory."
            return store.forget(mid, "web").describe()
        raise ValueError("Unknown action.")

    # -- rendering -------------------------------------------------------------------------
    def form(self, action: str, inner: str, back: str, label: str, cls: str = "") -> str:
        return (f"<form method='post' action='{e(action)}' class='inline {cls}'>"
                f"<input type='hidden' name='csrf' value='{e(self.server.token)}'>"
                f"<input type='hidden' name='back' value='{e(back)}'>{inner}"
                f"<button type='submit'>{e(label)}</button></form>")

    def layout(self, title: str, body: str, nav: bool = True) -> str:
        flash = ""
        if self.server.flash:
            flash = f"<p class='flash' role='status'>{e(self.server.flash)}</p>"
            self.server.flash = None
        links = [("/", "Overview"), ("/cloud", "Cloud provider"), ("/memories", "Memories"),
                 ("/audit", "Audit log"), ("/export", "Export")]
        nav_html = ""
        if nav:
            nav_html = ("<nav aria-label='Main'><ul>" + "".join(
                f"<li><a href='{h}'>{e(t)}</a></li>" for h, t in links) + "</ul>"
                + self.form("/shutdown", "", "/", "Stop settings server", "stop") + "</nav>")
        return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
                f"<title>{e(title)} - Neo settings</title><link rel='stylesheet' href='/static/style.css'>"
                f"</head><body><a class='skip' href='#main'>Skip to content</a>"
                f"<header><p class='brand'>Neo settings <span>local only - 127.0.0.1</span></p>{nav_html}</header>"
                f"<main id='main'><h1>{e(title)}</h1>{flash}{body}</main></body></html>")

    def page_overview(self, q):
        s = self.server.svc.status()
        c = s["counts"]
        rows = [("Version", s["version"]), ("Database", f"{s['db_path']} (schema v{s['schema_version']}, unencrypted)"),
                ("Chat model", s["chat_model"]), ("Embedding model", s["embedding_model"]),
                ("Vector search", s["vector_backend_note"]),
                ("Memories", f"{c['episodic']} episodic, {c['permanent']} permanent, {c['pending']} awaiting review, "
                             f"{c['pinned']} pinned, {c['private']} private"),
                ("Unconsolidated turns", c["working_turns"]), ("Unindexed memories", s["unindexed_memories"]),
                ("Idle consolidation", f"after {s['idle_minutes']} minutes without a chat turn"),
                ("Cloud", s["cloud"]), ("Cloud preset", s["cloud_preset"]), ("Key storage", s["key_storage"])]
        table = "<table><tbody>" + "".join(
            f"<tr><th scope='row'>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in rows) + "</tbody></table>"
        pending = (f"<p><a href='/memories?filter=pending'>Review {c['pending']} pending memory candidate(s)</a></p>"
                   if c["pending"] else "")
        return "Overview", table + pending

    def page_cloud(self, q):
        svc = self.server.svc
        cloud = svc.config.data["cloud"]
        token_back = "/cloud"
        options = "".join(
            f"<option value='{e(k)}'{' selected' if k == cloud['preset'] else ''}>{e(p['label'])}</option>"
            for k, p in PRESETS.items())
        helps = "".join(f"<dt>{e(p['label'])}</dt><dd>{e(p['help'])}<br>Default base URL: "
                        f"<code>{e(p['base_url'] or '(none)')}</code>, model: <code>{e(p['model'] or '(none)')}</code></dd>"
                        for p in PRESETS.values())
        disclosure = (
            "<section class='disclosure' aria-labelledby='disc'><h2 id='disc'>What gets sent when you use cloud</h2>"
            "<p>Cloud is <strong>off by default</strong>. Even when enabled it is used <strong>only</strong> when you "
            "type <code>/cloud &lt;message&gt;</code> in <code>neo chat</code>. Neo then shows you the exact request "
            "(provider, host, model, every text section, memory ids, estimated tokens) and sends it only if you "
            "answer <kbd>y</kbd>. It asks every time.</p>"
            "<p>A request contains: Neo's system prompt; your pinned and relevant <em>approved, non-private</em> "
            "memories; earlier turns of the current chat session (turns generated with private memories in context "
            "are withheld); and your message. <strong>Private and pending memories are never sent.</strong> "
            "Consolidation and embeddings always run locally. The provider's own terms and data retention apply; "
            "Neo cannot control what the provider does with what you send.</p></section>")
        status = svc.status()["cloud"]
        settings_form = (
            f"<form method='post' action='/cloud/save' class='stack'>"
            f"<input type='hidden' name='csrf' value='{e(self.server.token)}'><input type='hidden' name='back' value='/cloud'>"
            f"<label for='preset'>Provider preset</label><select id='preset' name='preset'>{options}</select>"
            f"<label for='base_url'>Base URL</label><input id='base_url' name='base_url' type='url' "
            f"value='{e(cloud['base_url'])}' aria-describedby='base_help' autocomplete='off'>"
            f"<p id='base_help' class='hint'>HTTPS required (http only for 127.0.0.1/localhost). Abacus.AI "
            f"enterprise workspaces use https://&lt;workspace&gt;.abacus.ai/v1.</p>"
            f"<label for='model'>Model</label><input id='model' name='model' value='{e(cloud['model'])}' autocomplete='off'>"
            f"<div class='check'><input id='enabled' name='enabled' type='checkbox'{' checked' if cloud['enabled'] else ''}>"
            f"<label for='enabled'>Enable cloud (still used only for <code>/cloud</code> messages you confirm)</label></div>"
            f"<button type='submit'>Save cloud settings</button></form>"
            + self.form("/cloud/preset", f"<label for='preset2'>Or reset fields to a preset's defaults</label>"
                        f"<select id='preset2' name='preset'>{options}</select>", token_back,
                        "Apply preset defaults (keeps cloud disabled)"))
        try:
            origin = origin_of(cloud["base_url"]) if cloud["base_url"] else None
        except KeyStoreError:
            origin = None
        keys = svc.keys
        if origin is None:
            key_html = "<p>Save a base URL first. A key is bound to the host it is entered for.</p>"
        else:
            has = keys.has_key(cloud["base_url"])
            key_html = (f"<p>Key for <code>{e(origin)}</code>: <strong>{'stored' if has else 'not stored'}</strong>. "
                        f"Storage: {e(keys.describe_backend())}</p>")
            if keys.backend == "os-keyring":
                key_html += self.form("/cloud/key", "<label for='api_key'>API key (never shown again)</label>"
                                      "<input id='api_key' name='api_key' type='password' autocomplete='off' required>",
                                      token_back, "Save key to OS keyring")
                if has:
                    key_html += self.form("/cloud/key/remove", "", token_back, "Remove stored key")
            key_html += (f"<p class='hint'>Test connection contacts <code>{e(urlparse(cloud['base_url']).netloc)}</code> "
                         "using your key and sends one fixed message (\"Reply with the word OK.\"). It sends no memory "
                         "or conversation content. Providers may bill a few tokens.</p>"
                         + self.form("/cloud/test", "", token_back, "Test connection"))
        body = (f"<p>Current state: <strong>{e(status)}</strong></p>{disclosure}"
                f"<h2>Provider</h2>{settings_form}<h2>API key</h2>{key_html}"
                f"<h2>About the presets</h2><dl>{helps}</dl>")
        return "Cloud provider", body

    def page_memories(self, q):
        store = self.server.svc.store
        flt = (q.get("filter") or ["all"])[0]
        if flt == "pending":
            rows = store.list(status="pending")
        elif flt in ("permanent", "episodic"):
            rows = store.list(tier=flt)
        elif flt in ("pinned", "private"):
            rows = [r for r in store.list() if r[flt]]
        else:
            flt, rows = "all", store.list()
        filters = " | ".join(
            (f"<strong aria-current='page'>{f}</strong>" if f == flt else f"<a href='/memories?filter={f}'>{f}</a>")
            for f in ("all", "pending", "permanent", "episodic", "pinned", "private"))
        trs = []
        for r in rows:
            flags = [x for x, on in (("PENDING", r["status"] == "pending"), ("pinned", r["pinned"]),
                                     ("private", r["private"])) if on]
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created_at"]))
            text = r["content"] if len(r["content"]) <= 140 else r["content"][:137] + "..."
            actions = f"<a href='/memory?id={r['id']}'>View / edit</a>"
            back = f"/memories?filter={flt}"
            if r["status"] == "pending":
                actions += self.form("/memory/approve", f"<input type='hidden' name='id' value='{r['id']}'>", back,
                                     "Approve") + self.form(
                    "/memory/reject", f"<input type='hidden' name='id' value='{r['id']}'>", back, "Reject")
            trs.append(f"<tr><td>#{r['id']}</td><td>{e(r['tier'])}</td><td>{e(', '.join(flags))}</td>"
                       f"<td>{e(when)}</td><td>{e(text)}</td><td>{actions}</td></tr>")
        table = ("<table><thead><tr><th scope='col'>ID</th><th scope='col'>Tier</th><th scope='col'>Flags</th>"
                 "<th scope='col'>Created</th><th scope='col'>Text</th><th scope='col'>Actions</th></tr></thead>"
                 "<tbody>" + "".join(trs) + "</tbody></table>") if trs else "<p>No memories here.</p>"
        note = ("<p class='hint'>Pending candidates were extracted by local consolidation. They are never used in "
                "prompts until you approve them.</p>")
        return "Memories", f"<p>Filter: {filters}</p>{note}{table}"

    def page_memory(self, q):
        store = self.server.svc.store
        raw = (q.get("id") or ["0"])[0]
        if not raw.isdigit():
            raise MemoryError_("Invalid memory id.")
        r = store.get(int(raw))
        prov = store.provenance(r)
        mid = r["id"]
        back = f"/memory?id={mid}"
        hid = f"<input type='hidden' name='id' value='{mid}'>"
        info = (f"<table><tbody><tr><th scope='row'>Tier</th><td>{e(r['tier'])}</td></tr>"
                f"<tr><th scope='row'>Status</th><td>{e(r['status'])}</td></tr>"
                f"<tr><th scope='row'>Pinned</th><td>{'yes' if r['pinned'] else 'no'}</td></tr>"
                f"<tr><th scope='row'>Private</th><td>{'yes (never sent to cloud)' if r['private'] else 'no'}</td></tr>"
                f"<tr><th scope='row'>Provenance</th><td>origin {e(prov['origin'])}, session {e(prov['session_id'])}, "
                f"consolidation run {e(prov['source_run_id'])}, source turns {e(prov['source_turn_ids'])}</td></tr>"
                f"</tbody></table>")
        edit = (f"<form method='post' action='/memory/edit' class='stack'>"
                f"<input type='hidden' name='csrf' value='{e(self.server.token)}'><input type='hidden' name='back' value='{back}'>{hid}"
                f"<label for='content'>Text</label><textarea id='content' name='content' rows='5'>{e(r['content'])}</textarea>"
                f"<button type='submit'>Save changes (re-embedded locally)</button></form>")
        acts = [
            self.form("/memory/flag", hid + f"<input type='hidden' name='flag' value='pinned'>"
                      f"<input type='hidden' name='value' value='{0 if r['pinned'] else 1}'>", back,
                      "Unpin" if r["pinned"] else "Pin"),
            self.form("/memory/flag", hid + f"<input type='hidden' name='flag' value='private'>"
                      f"<input type='hidden' name='value' value='{0 if r['private'] else 1}'>", back,
                      "Mark not private" if r["private"] else "Mark private"),
        ]
        if r["status"] == "pending":
            acts += [self.form("/memory/approve", hid, back, "Approve"),
                     self.form("/memory/reject", hid, "/memories?filter=pending", "Reject")]
        forget = self.form(
            "/memory/forget", hid + "<div class='check'><input type='checkbox' id='confirm' name='confirm' value='yes'>"
            "<label for='confirm'>I understand this permanently deletes this memory, its vectors, the stored "
            "conversation turns it came from and unreviewed copies derived from them. Earlier exports and backups "
            "are not affected.</label></div>", "/memories", "Forget permanently", "danger")
        return f"Memory #{mid}", info + edit + "<h2>Actions</h2><div class='actions'>" + "".join(acts) + \
            "</div><h2>Forget</h2>" + forget

    def page_audit(self, q):
        entries = self.server.svc.store.audit_entries(300)
        trs = "".join(
            f"<tr><td>{e(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(x['ts'])))}</td><td>{e(x['actor'])}</td>"
            f"<td>{e(x['action'])}</td><td>{e('#' + str(x['memory_id']) if x['memory_id'] else '')}</td>"
            f"<td><code>{e(x['details'])}</code></td></tr>" for x in entries)
        return "Audit log", ("<p class='hint'>Ids and metadata only; audit records never contain memory or message "
                             "content.</p><table><thead><tr><th scope='col'>Time</th><th scope='col'>Actor</th>"
                             "<th scope='col'>Action</th><th scope='col'>Memory</th><th scope='col'>Details</th>"
                             f"</tr></thead><tbody>{trs}</tbody></table>")

    def page_export(self, q):
        return "Export", ("<p>Download all memories, stored conversation turns, review state and the audit log as "
                          "JSON. The file is plaintext and contains <strong>no credentials</strong>. Forgetting a "
                          "memory later does not change files you already exported.</p>"
                          + self.form("/export", "", "/export", "Download JSON export"))


def make_server(svc: NeoService, port: int | None = None) -> SettingsServer:
    want = port if port is not None else int(svc.config.get("settings_ui", "port"))
    try:
        return SettingsServer(svc, want)
    except OSError:
        if port is not None:
            raise
        return SettingsServer(svc, 0)  # configured port busy: let the OS pick a free one


def serve(svc: NeoService, port: int | None = None, open_browser: bool = True) -> int:
    server = make_server(svc, port)
    print("Neo settings is running on this machine only (127.0.0.1).")
    print(f"Open: {server.url}")
    print("The link contains a one-time access token for this launch. Press Ctrl+C to stop.",
          flush=True)
    if open_browser:
        try:
            if not webbrowser.open(server.url):
                print("(No browser opened automatically; copy the link above.)")
        except webbrowser.Error:
            print("(No browser opened automatically; copy the link above.)")
    try:
        while not server.stopping:
            server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print("Neo settings stopped.")
    return 0
