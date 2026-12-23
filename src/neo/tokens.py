"""Token estimation.

Neo does not ship a tokenizer.  It uses a deliberately conservative estimate
(one token per 3 UTF-8 bytes, plus per-message overhead) so that budgets err
on the side of sending less, never more.
"""

from __future__ import annotations

TRUNCATION_MARKER = " [...truncated]"
MESSAGE_OVERHEAD = 4


def estimate(text: str) -> int:
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 2) // 3


def estimate_messages(messages: list[dict]) -> int:
    return sum(estimate(m.get("content", "")) + MESSAGE_OVERHEAD for m in messages)


def truncate(text: str, budget: int) -> str:
    """Cut ``text`` so that estimate(result) <= budget, marking the cut."""
    if estimate(text) <= budget:
        return text
    room = budget - estimate(TRUNCATION_MARKER)
    if room <= 0:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate(text[:mid]) <= room:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + TRUNCATION_MARKER
