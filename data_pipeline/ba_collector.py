"""Two-step Bundesagentur für Arbeit (BA) Jobsuche API collector.

Step 1: GET /pc/v6/jobs (metadata + referenznummer)
Step 2: Base64(referenznummer) -> GET /pc/v4/jobdetails/{b64} (full description)

Raw postings are written only to gitignored `data/raw/` and purged after derived extraction
per §44b Abs. 2 S. 2 UrhG.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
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

BA_BASE_URL = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
BA_SEARCH_ENDPOINT = f"{BA_BASE_URL}/pc/v6/jobs"
BA_DETAILS_V4 = f"{BA_BASE_URL}/pc/v4/jobdetails"
BA_DETAILS_V3 = f"{BA_BASE_URL}/pc/v3/jobdetails"
BA_HEADERS = {
    "X-API-Key": "jobboerse-jobsuche",
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept": "application/json",
}

DEFAULT_QUERIES = [
    "Werkstudent Informatik",
    "Werkstudent Data Science",
    "Werkstudent Machine Learning",
    "Praktikum Softwareentwicklung",
    "Junior Software Engineer",
]


def encode_refnr(refnr: str) -> str:
    """Base64-encode a BA reference number for the jobdetails endpoint."""
    return base64.b64encode(refnr.encode("utf-8")).decode("ascii")


def extract_description(details_payload: dict[str, Any]) -> str:
    """Read full description across v3/v4 field naming variants."""
    raw = (
        details_payload.get("stellenbeschreibung")
        or details_payload.get("stellenangebotsBeschreibung")
        or ""
    )
    return strip_html(str(raw))


def fetch_ba_job_details(client: httpx.Client, refnr: str) -> dict[str, Any] | None:
    """Fetch full job details using Base64-encoded refnr (v4 with v3 fallback)."""
    b64 = encode_refnr(refnr)
    for base in (BA_DETAILS_V4, BA_DETAILS_V3):
        resp = client.get(f"{base}/{b64}", headers=BA_HEADERS)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code not in {404, 400}:
            resp.raise_for_status()
    return None


def collect_ba_jobs(
    *,
    queries: list[str] | None = None,
    limit: int = 25,
    min_chars: int = 500,
    delay_s: float = 0.25,
    client: httpx.Client | None = None,
    enforce_tdm_check: bool = True,
) -> list[dict[str, Any]]:
    """Collect deduplicated German tech job postings with full descriptions >= min_chars."""
    search_queries = queries or DEFAULT_QUERIES
    owns_client = client is None
    http = client or httpx.Client(timeout=20.0, follow_redirects=True)
    results: list[dict[str, Any]] = []
    seen_refnrs: set[str] = set()
    seen_hashes: set[str] = set()

    try:
        if enforce_tdm_check:
            tdm = check_tdm_optout(BA_SEARCH_ENDPOINT, client=http)
            if not tdm.allowed:
                raise PermissionError(f"BA API blocked by §44b opt-out check: {tdm.notes}")

        for query in search_queries:
            if len(results) >= limit:
                break
            resp = http.get(
                BA_SEARCH_ENDPOINT,
                params={"was": query, "size": min(50, limit * 2), "page": 1},
                headers=BA_HEADERS,
            )
            resp.raise_for_status()
            if enforce_tdm_check:
                hdr_check = check_tdm_optout(
                    BA_SEARCH_ENDPOINT, client=http, response_headers=resp.headers
                )
                if not hdr_check.allowed:
                    raise PermissionError(f"BA API TDM header opt-out: {hdr_check.notes}")

            payload = resp.json()
            listings = payload.get("stellenangebote") or payload.get("ergebnisliste") or []
            for item in listings:
                if len(results) >= limit:
                    break
                refnr = item.get("refnr") or item.get("referenznummer")
                if not refnr or refnr in seen_refnrs:
                    continue
                seen_refnrs.add(refnr)

                if delay_s > 0:
                    time.sleep(delay_s)

                details = fetch_ba_job_details(http, refnr)
                if not details:
                    continue
                description = extract_description(details)
                if len(description) < min_chars:
                    continue

                dedup_hash = hashlib.sha256(description.lower().encode("utf-8")).hexdigest()[:16]
                if dedup_hash in seen_hashes:
                    continue
                seen_hashes.add(dedup_hash)

                city = ""
                lokationen = item.get("stellenlokationen")
                if isinstance(lokationen, list) and lokationen:
                    adresse = lokationen[0].get("adresse") or {}
                    city = str(adresse.get("ort") or "")
                if not city:
                    arbeitsort = item.get("arbeitsort") or {}
                    if isinstance(arbeitsort, dict):
                        city = str(arbeitsort.get("ort") or "")

                title = (
                    item.get("stellenangebotsTitel")
                    or item.get("titel")
                    or details.get("stellenangebotsTitel")
                    or details.get("titel")
                    or ""
                )
                company = (
                    item.get("firma")
                    or item.get("arbeitgeber")
                    or details.get("firma")
                    or details.get("arbeitgeber")
                    or ""
                )
                results.append(
                    {
                        "source": "bundesagentur",
                        "external_id": refnr,
                        "url": details.get("externeUrl")
                        or f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{refnr}",
                        "title": str(title),
                        "company": str(company),
                        "location": city,
                        "role_query": query,
                        "description": description,
                        "collected_at": datetime.now(UTC).isoformat(),
                    }
                )
    finally:
        if owns_client:
            http.close()

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect tech JDs from Bundesagentur für Arbeit")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("data/raw/week0_sample/ba.jsonl"))
    parser.add_argument("--queries", nargs="*", default=None)
    args = parser.parse_args(argv)

    jobs = collect_ba_jobs(queries=args.queries, limit=args.limit, min_chars=args.min_chars)
    save_jsonl(jobs, args.out)
    print(f"Saved {len(jobs)} Bundesagentur postings to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
