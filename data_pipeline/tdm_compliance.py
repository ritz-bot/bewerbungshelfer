"""§44b UrhG TDM opt-out checks, HTML cleanup, and JSONL helpers for data collectors."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

DEFAULT_USER_AGENT = "BewerbungshelferResearchBot/0.1 (+https://github.com/bewerbungshelfer)"


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"p", "br", "li", "div", "h1", "h2", "h3", "h4", "tr"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def strip_html(text: str) -> str:
    """Convert HTML job descriptions to clean readable plain text."""
    if not text:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(text)
    parser.close()
    return parser.get_text()


@dataclass(slots=True)
class TDMCheckResult:
    target_url: str
    allowed: bool
    robots_allowed: bool
    tdm_reservation_header: str | None
    notes: str


def check_tdm_optout(
    target_url: str,
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    client: httpx.Client | None = None,
    response_headers: httpx.Headers | dict[str, str] | None = None,
) -> TDMCheckResult:
    """Check robots.txt and W3C TDM-Reservation header per §44b Abs. 3 UrhG."""
    parsed = urlparse(target_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    robots_url = urljoin(origin, "/robots.txt")

    robots_allowed = True
    notes: list[str] = []
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0, follow_redirects=True)

    try:
        try:
            resp = http.get(robots_url, headers={"User-Agent": user_agent})
            if resp.status_code == 200:
                rp = RobotFileParser()
                rp.parse(resp.text.splitlines())
                robots_allowed = rp.can_fetch(user_agent, target_url) and rp.can_fetch(
                    "*", target_url
                )
                if not robots_allowed:
                    notes.append(f"Disallowed by {robots_url}")
            else:
                notes.append(f"robots.txt status={resp.status_code} (no opt-out declared)")
        except httpx.HTTPError as exc:
            notes.append(f"robots.txt fetch error: {exc}")
    finally:
        if owns_client:
            http.close()

    tdm_header: str | None = None
    if response_headers:
        for key, value in response_headers.items():
            if key.lower() == "tdm-reservation":
                tdm_header = str(value).strip()
                break

    tdm_opted_out = tdm_header == "1"
    if tdm_opted_out:
        notes.append("Blocked by HTTP header TDM-Reservation: 1")

    allowed = robots_allowed and not tdm_opted_out
    return TDMCheckResult(
        target_url=target_url,
        allowed=allowed,
        robots_allowed=robots_allowed,
        tdm_reservation_header=tdm_header,
        notes="; ".join(notes) if notes else "No machine-readable opt-out found",
    )


def save_jsonl(records: list[dict[str, Any]], out_path: Path) -> Path:
    """Write records to a UTF-8 JSONL file, creating parent directories if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path
