import http.client
import re
import threading
from urllib.parse import urlencode

import pytest
from fakes import FakeOpenAIServer

from neo.web import make_server


@pytest.fixture
def web(svc):
    server = make_server(svc, port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield server
    server.shutdown()
    server.server_close()


def req(server, method, path, headers=None, body=None, host=None, cookie=True):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    h = {"Host": host if host is not None else f"127.0.0.1:{server.port}"}
    if cookie:
        h["Cookie"] = f"{server.cookie_name}={server.token}"
    h.update(headers or {})
    data = None
    if body is not None:
        data = urlencode(body)
        h["Content-Type"] = "application/x-www-form-urlencoded"
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    out = (r.status, dict(r.getheaders()), r.read().decode("utf-8", "replace"))
    conn.close()
    return out


def post(server, path, form, origin="default", **kw):
    headers = {}
    if origin == "default":
        headers["Origin"] = f"http://127.0.0.1:{server.port}"
    elif origin:
        headers["Origin"] = origin
    return req(server, "POST", path, headers=headers, body={"csrf": server.token, **form}, **kw)


def test_binds_loopback_only(web):
    assert web.server_address[0] == "127.0.0.1"


def test_token_required_and_moved_into_strict_cookie(web):
    status, _, body = req(web, "GET", "/", cookie=False)
    assert status == 403 and "token" in body
    status, _, _ = req(web, "GET", "/?token=wrong", cookie=False)
    assert status == 403
    status, headers, body = req(web, "GET", f"/?token={web.token}", cookie=False)
    assert status == 200 and "url=/'" in body and web.token not in body
    status, _, body = req(web, "GET", f"//evil.example/x?token={web.token}", cookie=False)
    assert status == 200 and "url=/" in body and "url=//" not in body  # never an off-site destination
    assert "SameSite=Strict" in headers["Set-Cookie"] and "HttpOnly" in headers["Set-Cookie"]
    status, headers, body = req(web, "GET", "/")
    assert status == 200 and "Overview" in body
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert headers["Cache-Control"] == "no-store"


def test_host_header_is_validated(web):
    for host in ("evil.example", f"evil.example:{web.port}", f"127.0.0.1:{web.port + 1}", ""):
        status, _, _ = req(web, "GET", "/", host=host)
        assert status == 403, host
    assert req(web, "GET", "/", host=f"localhost:{web.port}")[0] == 200


def test_post_requires_same_origin_and_form_token(web, svc):
    mid, _ = svc.store.add_user_memory("pin me", "test")
    assert post(web, "/memory/flag", {"id": mid, "flag": "pinned", "value": "1"}, origin=None)[0] == 403
    assert post(web, "/memory/flag", {"id": mid, "flag": "pinned", "value": "1"},
                origin="http://evil.example")[0] == 403
    assert post(web, "/memory/flag", {"id": mid, "flag": "pinned", "value": "1"}, origin="null")[0] == 403
    status, _, _ = req(web, "POST", "/memory/flag", headers={"Origin": f"http://127.0.0.1:{web.port}"},
                       body={"id": mid, "flag": "pinned", "value": "1", "csrf": "nope"})
    assert status == 403
    assert svc.store.get(mid)["pinned"] == 0
    # Referer fallback when no Origin header
    status, _, _ = req(web, "POST", "/memory/flag", headers={"Referer": f"http://127.0.0.1:{web.port}/memory"},
                       body={"id": mid, "flag": "pinned", "value": "1", "csrf": web.token})
    assert status == 303 and svc.store.get(mid)["pinned"] == 1
    # GET cannot change state
    assert req(web, "GET", f"/memory/flag?id={mid}&flag=pinned&value=0")[0] == 404
    assert svc.store.get(mid)["pinned"] == 1


def test_output_is_html_escaped(web, svc):
    mid, _ = svc.store.add_user_memory('<script>alert("x")</script><img src=x onerror=1>', "test")
    for path in ("/memories", f"/memory?id={mid}"):
        status, _, body = req(web, "GET", path)
        assert status == 200
        assert "<script>alert" not in body and "<img src=x" not in body
        assert "&lt;script&gt;" in body


def test_memory_browser_actions(web, svc):
    session = svc.store.new_session()
    svc.chat_turn(session, "I like birds. I like trees.")
    svc.consolidate()
    a, b = [p["id"] for p in svc.store.list(status="pending")]
    status, _, body = req(web, "GET", "/memories?filter=pending")
    assert "User likes birds" in body and "Approve" in body
    assert post(web, "/memory/approve", {"id": a})[0] == 303
    assert post(web, "/memory/reject", {"id": b})[0] == 303
    assert svc.store.get(a)["status"] == "active"
    post(web, "/memory/edit", {"id": a, "content": "User loves birds."})
    assert svc.store.get(a)["content"] == "User loves birds."
    post(web, "/memory/flag", {"id": a, "flag": "private", "value": "1"})
    assert svc.store.get(a)["private"] == 1
    post(web, "/memory/forget", {"id": a})  # no confirmation box: nothing happens
    assert svc.store.get(a)
    post(web, "/memory/forget", {"id": a, "confirm": "yes"})
    assert all(m["id"] != a for m in svc.store.list())
    _, _, audit = req(web, "GET", "/audit")
    assert "forget" in audit and "approve" in audit and "birds" not in audit


def test_cloud_page_flow_never_reveals_key(web, svc):
    fake = FakeOpenAIServer()
    try:
        status, _, body = req(web, "GET", "/cloud")
        assert status == 200
        assert re.search(r"<option value='abacus_routellm' selected>Abacus.AI RouteLLM</option>", body)
        assert "What gets sent when you use cloud" in body and "never sent" in body
        assert post(web, "/cloud/preset", {"preset": "openai"})[0] == 303
        assert svc.config.get("cloud", "enabled") is False
        assert svc.config.get("cloud", "base_url") == "https://api.openai.com/v1"
        r = post(web, "/cloud/save", {"preset": "custom", "base_url": "http://evil.example/v1", "model": "m",
                                      "enabled": "on"})
        assert r[0] == 303 and svc.config.get("cloud", "enabled") is False
        _, _, body = req(web, "GET", "/cloud")
        assert "HTTPS is required" in body
        post(web, "/cloud/save", {"preset": "custom", "base_url": fake.base_url, "model": "m", "enabled": "on"})
        assert svc.config.get("cloud", "enabled") is True
        post(web, "/cloud/key", {"api_key": "sk-WEBSECRET-999"})
        assert svc.keys.get(fake.base_url) == "sk-WEBSECRET-999"
        _, _, body = req(web, "GET", "/cloud")
        assert "WEBSECRET" not in body and "stored" in body and "sends no memory" in body
        post(web, "/cloud/test", {})
        _, _, body = req(web, "GET", "/cloud")
        assert "Connected to" in body
        assert len(fake.requests) == 1
        status, headers, body = post(web, "/export", {})
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        assert "WEBSECRET" not in body and '"format": "neo-export"' in body
        post(web, "/cloud/key/remove", {})
        assert svc.keys.get(fake.base_url) is None
    finally:
        fake.close()


def test_static_css_and_pages_have_labels(web):
    status, headers, css = req(web, "GET", "/static/style.css")
    assert status == 200 and headers["Content-Type"].startswith("text/css") and "body" in css
    _, _, body = req(web, "GET", "/cloud")
    for field in ("preset", "base_url", "model", "enabled"):
        assert f"<label for='{field}'" in body
