"""Arbeitnow public Job Board API collector (Germany/DACH tech postings).

API endpoint: https://www.arbeitnow.com/api/job-board-api (free, no API key required).
Terms requirement: maintain an attribution linkback to https://www.arbeitnow.com/ in README
and DATA_CARD.md.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from data_pipeline.tdm_compliance import (
    DEFAULT_USER_AGENT,
    check_tdm_optout,
    save_jsonl,
    strip_html,
)

ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
_TECH_TITLE_TAG_RE = re.compile(
    r"\b("
    r"software|developer|entwickler\w*|informatik\w*|data\s+(?:scien\w*|engineer\w*|analy\w*)|"
    r"machine\s+learning|deep\s+learning|ai\s+engineer|ml\s+engineer|mlops|devops|cloud\s+engineer|"
    r"backend|frontend|full[\s-]?stack|python|java|typescript|golang|rust|kubernetes|"
    r"nlp|computer\s+vision|llm|werkstudent\w*|working\s+student"
    r")\b",
    flags=re.IGNORECASE,
)


def is_relevant_tech_posting(title: str, tags: list[str], description: str) -> bool:
    """Match tech/CS/ML/data postings strictly on title + tags using word boundaries."""
    del description  # Avoid false positives like "paid" matching "ai" in finance job bodies.
    haystack = " ".join([title, *tags])
    return bool(_TECH_TITLE_TAG_RE.search(haystack))


def collect_arbeitnow_jobs(
    *,
    limit: int = 25,
    max_pages: int = 5,
    min_chars: int = 500,
    delay_s: float = 0.4,
    client: httpx.Client | None = None,
    enforce_tdm_check: bool = True,
) -> list[dict[str, Any]]:
    """Collect deduplicated tech postings from Arbeitnow's public JSON API."""
    owns_client = client is None
    http = client or httpx.Client(timeout=20.0, follow_redirects=True)
    results: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    seen_hashes: set[str] = set()

    try:
        if enforce_tdm_check:
            tdm = check_tdm_optout(ARBEITNOW_API_URL, client=http)
            if not tdm.allowed:
                raise PermissionError(f"Arbeitnow API blocked by §44b opt-out check: {tdm.notes}")

        for page in range(1, max_pages + 1):
            if len(results) >= limit:
                break
            resp = http.get(
                ARBEITNOW_API_URL,
                params={"page": page},
                headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
            )
            resp.raise_for_status()
            if enforce_tdm_check:
                hdr_check = check_tdm_optout(
                    ARBEITNOW_API_URL, client=http, response_headers=resp.headers
                )
                if not hdr_check.allowed:
                    raise PermissionError(f"Arbeitnow TDM header opt-out: {hdr_check.notes}")

            payload = resp.json()
            items = payload.get("data") or []
            if not items:
                break

            for item in items:
                if len(results) >= limit:
                    break
                slug = str(item.get("slug") or "")
                if not slug or slug in seen_slugs:
                    continue
                seen_slugs.add(slug)

                description = strip_html(str(item.get("description") or ""))
                if len(description) < min_chars:
                    continue

                title = str(item.get("title") or "")
                tags = [str(t) for t in (item.get("tags") or [])]
                if not is_relevant_tech_posting(title, tags, description):
                    continue

                dedup_hash = hashlib.sha256(description.lower().encode("utf-8")).hexdigest()[:16]
                if dedup_hash in seen_hashes:
                    continue
                seen_hashes.add(dedup_hash)

                results.append(
                    {
                        "source": "arbeitnow",
                        "external_id": slug,
                        "url": str(item.get("url") or ""),
                        "title": title,
                        "company": str(item.get("company_name") or ""),
                        "location": str(item.get("location") or ""),
                        "remote": bool(item.get("remote", False)),
                        "tags": tags,
                        "job_types": [str(jt) for jt in (item.get("job_types") or [])],
                        "description": description,
                        "collected_at": datetime.now(UTC).isoformat(),
                    }
                )

            if delay_s > 0 and page < max_pages and len(results) < limit:
                time.sleep(delay_s)
    finally:
        if owns_client:
            http.close()

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect tech JDs from Arbeitnow public API")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("data/raw/week0_sample/arbeitnow.jsonl"))
    args = parser.parse_args(argv)

    jobs = collect_arbeitnow_jobs(
        limit=args.limit, max_pages=args.max_pages, min_chars=args.min_chars
    )
    save_jsonl(jobs, args.out)
    print(f"Saved {len(jobs)} Arbeitnow postings to {args.out} (attribution: Arbeitnow.com)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
