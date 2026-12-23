import json

import pytest
from fakes import FakeKeyring, FakeOpenAIServer

from neo.cli import Ctx, run_command
from neo.cloud import PRESETS, CloudError, NullProvider, validate_base_url
from neo.config import DEFAULTS
from neo.keys import SERVICE, KeyStore, KeyStoreError, origin_of

KEY = "sk-test-KEY-0123456789"


@pytest.fixture
def server():
    s = FakeOpenAIServer()
    yield s
    s.close()


def _enable(svc, base_url):
    svc.update_cloud_settings(preset="custom", base_url=base_url, model="test-model", enabled=True, actor="test")
    svc.store_key(KEY, "test")


def test_cloud_is_disabled_by_default_and_inert(svc):
    assert DEFAULTS["cloud"]["enabled"] is False
    assert svc.status()["cloud"] == "disabled"
    assert isinstance(svc.cloud_provider(), NullProvider)
    session = svc.store.new_session()
    with pytest.raises(CloudError, match="disabled"):
        svc.prepare_cloud(session, "hello")
    out = []
    run_command(Ctx(svc=svc, out=out.append, ask=lambda p: "y", session_id=session), "cloud hello")
    assert any("disabled" in o for o in out)


def test_abacus_preset_is_default_and_selecting_presets_never_enables(svc):
    assert svc.config.get("cloud", "preset") == "abacus_routellm"
    assert PRESETS["abacus_routellm"]["base_url"] == "https://routellm.abacus.ai/v1"
    assert PRESETS["abacus_routellm"]["model"] == "route-llm"
    assert "not been live-tested" in PRESETS["abacus_routellm"]["help"]
    for preset, p in PRESETS.items():
        if p["base_url"]:
            svc.update_cloud_settings(preset=preset, base_url=p["base_url"], model=p["model"], enabled=False,
                                      actor="test")
            assert svc.status()["cloud"] == "disabled"


def test_consent_no_sends_nothing(svc, server):
    _enable(svc, server.base_url)
    session = svc.store.new_session()
    out = []
    run_command(Ctx(svc=svc, out=out.append, ask=lambda p: "n", session_id=session), "cloud what is 2+2?")
    assert server.requests == []
    assert any("CLOUD REQUEST PREVIEW" in o for o in out)
    assert any("Not sent" in o for o in out)
    assert not [e for e in svc.store.audit_entries() if e["action"] == "cloud_call"]
    # empty answer / EOF also means no
    def eof(prompt):
        raise EOFError
    run_command(Ctx(svc=svc, out=out.append, ask=eof, session_id=session), "cloud hi")
    assert server.requests == []


def test_consent_yes_sends_exactly_what_was_shown(svc, server):
    _enable(svc, server.base_url)
    mid, _ = svc.store.add_user_memory("I like astronomy", "test")
    session = svc.store.new_session()
    svc.chat_turn(session, "hello local model")
    payload, provider = svc.prepare_cloud(session, "tell me about astronomy")
    shown = payload.render()
    assert f"#{mid}" in shown and "127.0.0.1" in shown and "test-model" in shown
    assert "hello local model" in shown  # history is visible in the preview
    reply = svc.send_cloud(session, payload, provider, "tell me about astronomy")
    assert reply == "cloud says hi"
    assert len(server.requests) == 1
    req = server.requests[0]
    body = json.loads(req["body"])
    assert body["messages"] == payload.messages and body["model"] == "test-model"
    for m in body["messages"]:
        assert m["content"] in shown
    assert req["headers"]["Authorization"] == f"Bearer {KEY}"
    assert req["path"] == "/v1/chat/completions"
    audit = [e for e in svc.store.audit_entries() if e["action"] == "cloud_call"][0]
    assert audit["details"]["memory_ids"] == [mid] and audit["details"]["status"] == "ok"
    assert "astronomy" not in json.dumps(audit) and KEY not in json.dumps(audit)


def test_private_and_pending_memories_and_tainted_history_never_sent(svc, server):
    _enable(svc, server.base_url)
    public, _ = svc.store.add_user_memory("I like secret cats", "test")
    private, _ = svc.store.add_user_memory("My secret cats are named Alpha", "test")
    svc.store.set_flag(private, "private", True, "test")
    pinned_private, _ = svc.store.add_user_memory("PINNEDPRIVATE fact", "test")
    svc.store.set_flag(pinned_private, "pinned", True, "test")
    svc.store.set_flag(pinned_private, "private", True, "test")
    session = svc.store.new_session()
    svc.chat_turn(session, "I like secret cats too.")
    svc.consolidate()
    pending = svc.store.list(status="pending")
    assert pending
    # local reply generated with the private memory in context echoes it
    svc.chat_model.reply = "Your secret cats are named Alpha."
    svc.chat_turn(session, "what are my secret cats named?")
    tainted = svc.store.session_turns(session)[-1]["id"]
    payload, provider = svc.prepare_cloud(session, "secret cats names?")
    assert private not in payload.memory_ids and pinned_private not in payload.memory_ids
    assert public in payload.memory_ids
    assert all(p["id"] not in payload.memory_ids for p in pending)
    assert tainted in payload.withheld_turn_ids
    text = json.dumps(payload.messages)
    assert "Alpha" not in text and "PINNEDPRIVATE" not in text
    assert "Withheld" in payload.render()
    svc.send_cloud(session, payload, provider, "secret cats names?")
    assert b"Alpha" not in server.requests[0]["body"]


def test_marking_private_later_withholds_earlier_history(svc, server):
    _enable(svc, server.base_url)
    mid, _ = svc.store.add_user_memory("I like hidden lakes", "test")
    session = svc.store.new_session()
    svc.chat_model.reply = "You like hidden lakes."
    svc.chat_turn(session, "what lakes do I like?")
    svc.store.set_flag(mid, "private", True, "test")
    payload, _ = svc.prepare_cloud(session, "and rivers?")
    assert "You like hidden lakes" not in json.dumps(payload.messages)


def test_https_required_except_loopback():
    with pytest.raises(CloudError, match="HTTPS"):
        validate_base_url("http://example.com/v1")
    with pytest.raises(CloudError):
        validate_base_url("https://user:pw@example.com/v1")
    assert validate_base_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    assert validate_base_url("http://localhost:9/v1")
    assert validate_base_url("https://routellm.abacus.ai/v1")


def test_redirects_are_not_followed(svc):
    target = FakeOpenAIServer()
    redirector = FakeOpenAIServer(mode="redirect", redirect_to=f"http://127.0.0.1:{target.port}")
    try:
        _enable(svc, redirector.base_url)
        session = svc.store.new_session()
        payload, provider = svc.prepare_cloud(session, "hi")
        with pytest.raises(CloudError, match="redirect"):
            svc.send_cloud(session, payload, provider, "hi")
        assert len(redirector.requests) == 1
        assert target.requests == []  # the Authorization header never went anywhere else
    finally:
        target.close()
        redirector.close()


def test_key_is_bound_to_its_host(svc, server):
    _enable(svc, server.base_url)
    session = svc.store.new_session()
    # Same machine, different host name/port: the key must not follow.
    svc.update_cloud_settings(preset="custom", base_url=f"http://localhost:{server.port}/v1", model="test-model",
                              enabled=True, actor="test")
    assert not svc.cloud_provider().is_configured()
    with pytest.raises(CloudError, match="No API key"):
        svc.prepare_cloud(session, "hi")
    assert server.requests == []
    assert any(e["action"] == "cloud_settings_changed" and e["details"]["host_changed"]
               for e in svc.store.audit_entries())
    # Back to the original host: the key works again.
    svc.update_cloud_settings(preset="custom", base_url=server.base_url, model="test-model", enabled=True, actor="test")
    assert svc.cloud_provider().is_configured()


def test_tampered_keyring_entry_for_another_origin_is_ignored():
    kr = FakeKeyring()
    ks = KeyStore(keyring_module=kr)
    ks.store("https://a.example/v1", "k1")
    acct = "cloud-api-key:" + origin_of("https://b.example/v1")
    kr.set_password(SERVICE, acct, json.dumps({"origin": origin_of("https://a.example/v1"), "key": "k1"}))
    assert ks.get("https://b.example/v1") is None
    assert ks.get("https://a.example:443/v1") == "k1"
    assert ks.get("https://a.example:8443/v1") is None


def test_env_fallback_only_when_keyring_unavailable_and_origin_matches(home):
    env = {"NEO_CLOUD_API_KEY": "envkey", "NEO_CLOUD_API_ORIGIN": "https://routellm.abacus.ai"}
    ks = KeyStore(env=env, disable_keyring=True)
    assert ks.backend == "environment"
    assert ks.get("https://routellm.abacus.ai/v1") == "envkey"
    assert ks.get("https://evil.example/v1") is None
    with pytest.raises(KeyStoreError, match="plaintext"):
        ks.store("https://routellm.abacus.ai/v1", "x")
    assert not home.exists() or not any(p.name.startswith("secret") for p in home.iterdir())


def test_provider_error_is_surfaced_without_fallback_and_key_redacted(svc):
    bad = FakeOpenAIServer(mode="error")
    try:
        _enable(svc, bad.base_url)
        session = svc.store.new_session()
        calls_before = len(svc.chat_model.calls)
        out = []
        run_command(Ctx(svc=svc, out=out.append, ask=lambda p: "y", session_id=session), "cloud hi")
        assert any("Cloud request failed" in o and "No automatic fallback" in o for o in out)
        assert len(svc.chat_model.calls) == calls_before  # no silent local fallback
        assert all(KEY not in o for o in out)
        assert [e["details"]["status"] for e in svc.store.audit_entries() if e["action"] == "cloud_call"] == ["error"]
    finally:
        bad.close()


def test_test_connection_sends_no_memory_content(svc, server):
    _enable(svc, server.base_url)
    svc.store.add_user_memory("I like UNIQUEMEMORYTEXT", "test")
    result = svc.test_cloud("test")
    assert "Connected" in result
    assert b"UNIQUEMEMORYTEXT" not in server.requests[0]["body"]
    assert json.loads(server.requests[0]["body"])["messages"] == [
        {"role": "user", "content": "Reply with the word OK."}]
