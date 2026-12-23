import pytest

from neo import tokens
from neo.prompt import PromptTooLarge, build_prompt

BUDGETS = {"system": 400, "pinned": 60, "permanent": 80, "episodic": 60, "history": 120, "user_message": 50}


def test_every_section_respects_its_budget():
    long = "word " * 200
    messages, report = build_prompt(
        budgets=BUDGETS, user_message="hello",
        pinned=[(1, "short pin"), (2, long), (3, "another")],
        permanent=[(i, f"fact number {i} " * 5) for i in range(10, 20)],
        episodic=[(30, long)],
        history=[(i, "user" if i % 2 else "assistant", f"turn {i} " * 10) for i in range(1, 30)])
    for name, sec in report.sections.items():
        assert sec.used <= sec.budget, name
    assert report.sections["pinned"].truncated == [2]
    assert report.sections["pinned"].dropped == [3]
    assert report.sections["permanent"].dropped  # some facts omitted, and reported
    assert report.sections["history"].dropped
    assert report.warnings()
    assert messages[-1] == {"role": "user", "content": "hello"}
    # most recent history is kept, in chronological order
    assert report.sections["history"].included[-1] == 29
    assert report.sections["history"].included == sorted(report.sections["history"].included)


def test_oversized_user_message_is_rejected_explicitly():
    with pytest.raises(PromptTooLarge, match="Nothing was sent"):
        build_prompt(budgets=BUDGETS, user_message="x" * 1000)


def test_oversized_system_prompt_is_rejected():
    with pytest.raises(PromptTooLarge):
        build_prompt(budgets=BUDGETS, user_message="hi", system="s" * 5000)


def test_single_huge_history_turn_is_truncated_with_marker():
    messages, report = build_prompt(budgets=BUDGETS, user_message="hi", history=[(7, "user", "y" * 5000)])
    assert report.sections["history"].truncated == [7]
    assert messages[1]["content"].endswith(tokens.TRUNCATION_MARKER)


def test_chat_turn_stores_turns_and_rejects_oversize_without_storing(svc):
    session = svc.store.new_session()
    got = []
    res = svc.chat_turn(session, "Hello there", on_token=got.append)
    assert res.reply.startswith("(fake reply")
    assert "".join(got).strip() == res.reply
    assert [t["role"] for t in svc.store.session_turns(session)] == ["user", "assistant"]
    with pytest.raises(PromptTooLarge):
        svc.chat_turn(session, "z" * 20000)
    assert len(svc.store.session_turns(session)) == 2  # nothing stored, nothing sent
    assert len(svc.chat_model.calls) == 1


def test_pending_memories_never_reach_prompts_until_approved(svc):
    session = svc.store.new_session()
    svc.chat_turn(session, "I like rock climbing.")
    svc.consolidate()
    pending = svc.store.list(status="pending")
    assert [p["content"] for p in pending] == ["User likes rock climbing."]
    pid = pending[0]["id"]
    svc.chat_turn(session, "what do I like? climbing?")
    system = svc.chat_model.calls[-1]["messages"][0]["content"]
    assert "User likes rock climbing" not in system
    assert pid not in svc.last_report.memory_ids()
    svc.store.approve(pid, "test")
    svc.chat_turn(session, "what do I like? climbing?")
    assert pid in svc.last_report.memory_ids()
    assert "User likes rock climbing" in svc.chat_model.calls[-1]["messages"][0]["content"]


def test_pinned_memory_is_always_included(svc):
    mid, _ = svc.store.add_user_memory("My dog is called Pixel", "test")
    svc.store.set_flag(mid, "pinned", True, "test")
    session = svc.store.new_session()
    svc.chat_turn(session, "unrelated question about astronomy")
    assert svc.last_report.sections["pinned"].included == [mid]


def test_embedding_failure_degrades_with_warning(svc):
    svc.embedder.fail = True
    session = svc.store.new_session()
    res = svc.chat_turn(session, "hi")
    assert any("embedding model unavailable" in w for w in res.warnings)
