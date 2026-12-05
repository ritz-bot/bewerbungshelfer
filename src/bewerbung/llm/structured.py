"""Stateful `<plan>...</plan><letter>...</letter>` stream parser and tag extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from bewerbung.llm.client import strip_thinking_tags

StreamChannel = Literal["plan", "letter"]

_PLAN_RE = re.compile(r"<plan>(.*?)</plan>", flags=re.DOTALL | re.IGNORECASE)
_LETTER_RE = re.compile(r"<letter>(.*?)</letter>", flags=re.DOTALL | re.IGNORECASE)
_OPEN_LETTER_RE = re.compile(r"<letter>(.*)$", flags=re.DOTALL | re.IGNORECASE)

_TAGS = ("<plan>", "</plan>", "<letter>", "</letter>")
_MAX_TAG_LEN = max(len(t) for t in _TAGS)


@dataclass(slots=True)
class PlanLetterResult:
    plan_text: str
    letter_body: str
    raw_text: str
    had_valid_tags: bool


class StatefulPlanLetterParser:
    """Routes streaming LLM chunks cleanly into ('plan', ...) and ('letter', ...) events.

    Safely buffers partial tag prefixes (e.g. '<le' + 'tter>') across chunk boundaries so raw
    XML tags never leak into the UI stream.
    """

    def __init__(self) -> None:
        self._state: Literal["outside", "plan", "letter"] = "outside"
        self._buf: str = ""

    def feed(self, chunk: str) -> list[tuple[StreamChannel, str]]:
        events: list[tuple[StreamChannel, str]] = []
        self._buf += chunk

        while self._buf:
            lower = self._buf.lower()
            if self._state == "outside":
                idx_plan = lower.find("<plan>")
                idx_letter = lower.find("<letter>")
                candidates = [
                    (idx, tag)
                    for idx, tag in ((idx_plan, "plan"), (idx_letter, "letter"))
                    if idx != -1
                ]
                if candidates:
                    pos, target = min(candidates, key=lambda x: x[0])
                    tag_len = len(f"<{target}>")
                    self._buf = self._buf[pos + tag_len :]
                    self._state = target  # type: ignore[assignment]
                    continue
                # Keep only a small tail in case a tag is split across chunks.
                if len(self._buf) > _MAX_TAG_LEN:
                    self._buf = self._buf[-_MAX_TAG_LEN:]
                break

            close_tag = f"</{self._state}>"
            close_idx = lower.find(close_tag)
            if close_idx != -1:
                piece = self._buf[:close_idx]
                if piece:
                    events.append((self._state, piece))
                self._buf = self._buf[close_idx + len(close_tag) :]
                self._state = "outside"
                continue

            # Emit everything except a possible partial closing tag at the end.
            safe_len = len(self._buf) - len(close_tag)
            if safe_len > 0:
                events.append((self._state, self._buf[:safe_len]))
                self._buf = self._buf[safe_len:]
            break

        return events

    def flush(self) -> list[tuple[StreamChannel, str]]:
        events: list[tuple[StreamChannel, str]] = []
        if self._state in {"plan", "letter"} and self._buf:
            events.append((self._state, self._buf))
        self._buf = ""
        self._state = "outside"
        return events


def parse_plan_and_letter(raw_text: str) -> PlanLetterResult:
    """Parse Call-2 / Call-3 output into clean (plan_text, letter_body) without XML leakage."""
    cleaned, _ = strip_thinking_tags(raw_text)
    plan_match = _PLAN_RE.search(cleaned)
    letter_match = _LETTER_RE.search(cleaned)

    if letter_match:
        plan_text = plan_match.group(1).strip() if plan_match else ""
        letter_body = letter_match.group(1).strip()
        return PlanLetterResult(
            plan_text=plan_text,
            letter_body=letter_body,
            raw_text=raw_text,
            had_valid_tags=True,
        )

    # Graceful fallback if model forgot </letter> closing tag
    open_match = _OPEN_LETTER_RE.search(cleaned)
    if open_match:
        plan_text = plan_match.group(1).strip() if plan_match else ""
        letter_body = open_match.group(1).strip()
        return PlanLetterResult(
            plan_text=plan_text,
            letter_body=letter_body,
            raw_text=raw_text,
            had_valid_tags=False,
        )

    # Last-resort fallback: strip any stray plan block and return remaining prose
    stripped = _PLAN_RE.sub("", cleaned).strip()
    return PlanLetterResult(
        plan_text=plan_match.group(1).strip() if plan_match else "",
        letter_body=stripped,
        raw_text=raw_text,
        had_valid_tags=False,
    )
