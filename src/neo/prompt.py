"""Prompt assembly with an enforced token budget for every section.

Sections: system, pinned, permanent, episodic, history, user_message.
Nothing is dropped silently: every omitted or truncated item is recorded in
the PromptReport, and an oversized user message is rejected with an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from neo import tokens

SYSTEM_PROMPT = (
    "You are Neo, a helpful, honest, local-first companion. Be concise and kind. "
    "You may be given memories from earlier conversations, marked with ids like [#12]. "
    "Use them only when relevant and never invent memories you were not given."
)

MIN_TRUNCATED_TOKENS = 24


class PromptTooLarge(Exception):
    pass


@dataclass
class SectionReport:
    budget: int
    used: int = 0
    included: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    truncated: list = field(default_factory=list)


@dataclass
class PromptReport:
    sections: dict[str, SectionReport] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return sum(s.used for s in self.sections.values())

    def memory_ids(self) -> list[int]:
        ids: list[int] = []
        for name in ("pinned", "permanent", "episodic"):
            if name in self.sections:
                ids.extend(self.sections[name].included)
        return ids

    def history_turn_ids(self) -> list[int]:
        return list(self.sections["history"].included) if "history" in self.sections else []

    def warnings(self) -> list[str]:
        out = []
        for name, s in self.sections.items():
            label = "history turn" if name == "history" else f"{name} item"
            if s.dropped:
                out.append(f"{len(s.dropped)} {label}(s) omitted to fit the {name} budget ({s.budget} tokens).")
            if s.truncated:
                out.append(f"{len(s.truncated)} {label}(s) truncated to fit the {name} budget.")
        return out

    def describe(self) -> str:
        lines = []
        for name, s in self.sections.items():
            extra = []
            if s.included and name != "system" and name != "user_message":
                extra.append("ids " + ", ".join(f"#{i}" for i in s.included))
            if s.dropped:
                extra.append(f"omitted {len(s.dropped)}")
            if s.truncated:
                extra.append(f"truncated {len(s.truncated)}")
            lines.append(f"  {name:<12} {s.used:>5}/{s.budget:<5} tokens  {'; '.join(extra)}")
        lines.append(f"  {'total':<12} {self.total_tokens:>5} tokens (estimated)")
        return "\n".join(lines)


def _fit_items(items: list[tuple[int, str]], budget: int, report: SectionReport) -> list[tuple[int, str]]:
    """Greedy in rank order; an item that does not fit is truncated when
    enough room is left, otherwise omitted."""
    kept = []
    for item_id, text in items:
        line = f"- [#{item_id}] {text}"
        cost = tokens.estimate(line) + 1
        remaining = budget - report.used
        if cost <= remaining:
            kept.append((item_id, line))
            report.used += cost
            report.included.append(item_id)
        elif remaining >= MIN_TRUNCATED_TOKENS:
            cut = tokens.truncate(line, remaining - 1)
            kept.append((item_id, cut))
            report.used += tokens.estimate(cut) + 1
            report.included.append(item_id)
            report.truncated.append(item_id)
        else:
            report.dropped.append(item_id)
    return kept


def build_prompt(*, budgets: dict[str, int], user_message: str,
                 system: str = SYSTEM_PROMPT,
                 pinned: list[tuple[int, str]] = (),
                 permanent: list[tuple[int, str]] = (),
                 episodic: list[tuple[int, str]] = (),
                 history: list[tuple[int, str, str]] = ()) -> tuple[list[dict], PromptReport]:
    """history items are (turn_id, role, content), oldest first."""
    report = PromptReport()

    sys_tokens = tokens.estimate(system)
    if sys_tokens > budgets["system"]:
        raise PromptTooLarge(
            f"System prompt is ~{sys_tokens} tokens but [budgets] system is {budgets['system']}."
        )
    report.sections["system"] = SectionReport(budgets["system"], used=sys_tokens)

    msg_tokens = tokens.estimate(user_message)
    if msg_tokens > budgets["user_message"]:
        raise PromptTooLarge(
            f"Your message is ~{msg_tokens} tokens; the limit is {budgets['user_message']} "
            "([budgets] user_message). Nothing was sent. Shorten it, split it, or raise the budget."
        )

    blocks = [system]
    headings = {
        "pinned": "Pinned memories (always included):",
        "permanent": "Relevant long-term memories:",
        "episodic": "Relevant earlier conversations:",
    }
    for name, items in (("pinned", pinned), ("permanent", permanent), ("episodic", episodic)):
        sec = SectionReport(budgets[name])
        sec.used = tokens.estimate(headings[name]) + 1 if items else 0
        kept = _fit_items(list(items), budgets[name], sec)
        if not kept:
            sec.used = 0
        else:
            blocks.append(headings[name] + "\n" + "\n".join(line for _, line in kept))
        report.sections[name] = sec

    hist = SectionReport(budgets["history"])
    chosen: list[dict] = []
    for turn_id, role, content in reversed(list(history)):
        cost = tokens.estimate(content) + tokens.MESSAGE_OVERHEAD
        remaining = hist.budget - hist.used
        if cost <= remaining:
            chosen.append({"role": role, "content": content, "_id": turn_id})
            hist.used += cost
            hist.included.append(turn_id)
        elif not chosen and remaining - tokens.MESSAGE_OVERHEAD >= MIN_TRUNCATED_TOKENS:
            cut = tokens.truncate(content, remaining - tokens.MESSAGE_OVERHEAD)
            chosen.append({"role": role, "content": cut, "_id": turn_id})
            hist.used += tokens.estimate(cut) + tokens.MESSAGE_OVERHEAD
            hist.included.append(turn_id)
            hist.truncated.append(turn_id)
        else:
            # Older turns are omitted as a block once one does not fit.
            idx = [t[0] for t in history].index(turn_id)
            hist.dropped.extend(t[0] for t in list(history)[: idx + 1])
            break
    chosen.reverse()
    hist.included.reverse()
    report.sections["history"] = hist
    report.sections["user_message"] = SectionReport(budgets["user_message"], used=msg_tokens,
                                                    included=["current"])

    messages = [{"role": "system", "content": "\n\n".join(blocks)}]
    messages += [{"role": m["role"], "content": m["content"]} for m in chosen]
    messages.append({"role": "user", "content": user_message})
    return messages, report
