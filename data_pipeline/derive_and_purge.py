"""Pull live German tech JDs, extract derived metadata, and immediately purge raw text.

Legal compliance (§ 44b UrhG — German Text & Data Mining exception):
1. Respects `robots.txt` and `TDM-Reservation: 1` headers via `tdm_compliance.check_tdm_optout`.
2. Saves temporary raw JSONL strictly inside gitignored `data/raw/<run_name>/`.
3. Deduplicates postings by normalized `(title, company)` and 3-gram Jaccard similarity (>= 0.75).
4. Extracts ONLY non-copyrightable factual metadata into `data/derived/train_jd_fields.jsonl`
   (zero raw text snippets, zero sentences, zero personal contact details).
5. Unconditionally purges `data/raw/<run_name>/` inside a `finally:` block per § 44b Abs. 2 UrhG,
   even if extraction fails partway through.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
)
from bewerbung.checks.entity_grounding import TECH_TAXONOMY
from bewerbung.parsing.schemas import CEFRLevel, RoleType, WorkMode
from data_pipeline.arbeitnow_collector import collect_arbeitnow_jobs
from data_pipeline.ba_collector import collect_ba_jobs
from data_pipeline.purge_raw_jds import purge_raw_directory
from data_pipeline.tdm_compliance import save_jsonl

EXPANDED_BA_QUERIES: list[str] = [
    "Werkstudent Informatik",
    "Werkstudent Softwareentwicklung",
    "Werkstudent Data Science",
    "Werkstudent Machine Learning",
    "Werkstudent Künstliche Intelligenz",
    "Werkstudent Python",
    "Werkstudent Backend",
    "Werkstudent Frontend",
    "Werkstudent DevOps Cloud",
    "Praktikum Softwareentwicklung",
    "Praktikum Data Science",
    "Praktikum Informatik",
    "Abschlussarbeit Informatik",
    "Masterarbeit Machine Learning",
    "Wissenschaftliche Hilfskraft Informatik",
    "Junior Software Engineer",
    "Junior Data Scientist",
    "Junior Machine Learning Engineer",
    "Junior Backend Developer",
    "Junior Cloud DevOps Engineer",
]

_TECH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (term, re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags=re.I))
    for term in TECH_TAXONOMY
]

_WORD_TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+")

_CITY_ALIASES: dict[str, str] = {
    "münchen": "Munich",
    "muenchen": "Munich",
    "munich": "Munich",
    "köln": "Cologne",
    "koeln": "Cologne",
    "cologne": "Cologne",
    "nürnberg": "Nuremberg",
    "nuernberg": "Nuremberg",
    "nuremberg": "Nuremberg",
    "frankfurt am main": "Frankfurt",
    "frankfurt": "Frankfurt",
    "berlin": "Berlin",
    "hamburg": "Hamburg",
    "stuttgart": "Stuttgart",
    "düsseldorf": "Düsseldorf",
    "duesseldorf": "Düsseldorf",
    "karlsruhe": "Karlsruhe",
    "mannheim": "Mannheim",
    "kaiserslautern": "Kaiserslautern",
    "dresden": "Dresden",
    "leipzig": "Leipzig",
    "aachen": "Aachen",
    "bonn": "Bonn",
    "hannover": "Hannover",
    "erlangen": "Erlangen",
    "darmstadt": "Darmstadt",
    "heidelberg": "Heidelberg",
    "freiburg": "Freiburg",
    "bremen": "Bremen",
    "passau": "Passau",
    "saarbrücken": "Saarbrücken",
    "saarbruecken": "Saarbrücken",
    "augsburg": "Augsburg",
    "regensburg": "Regensburg",
    "dortmund": "Dortmund",
    "essen": "Essen",
    "bochum": "Bochum",
    "münster": "Münster",
    "muenster": "Münster",
    "ulm": "Ulm",
    "paderborn": "Paderborn",
    "braunschweig": "Braunschweig",
}

_GERMAN_LEVEL_PATTERNS: tuple[tuple[CEFRLevel, re.Pattern[str]], ...] = (
    (
        "C1",
        re.compile(
            r"(?:(?:verhandlungssichere[ns]?|muttersprachliche[ns]?|sehr\s+gute|fließende|"
            r"fliessende|fluent|business[- ]fluent)\s+(?:deutschkenntnisse|deutsch|german)|"
            r"(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\b"
            r"(?:c1|c2|verhandlungssicher|muttersprachlich|fließend|fluent)\b)",
            flags=re.I,
        ),
    ),
    (
        "B2",
        re.compile(
            r"(?:gute\s+deutschkenntnisse|"
            r"(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\bb2\b)",
            flags=re.I,
        ),
    ),
    (
        "B1",
        re.compile(
            r"(?:(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\bb1\b|"
            r"solide\s+deutschkenntnisse)",
            flags=re.I,
        ),
    ),
    (
        "A2",
        re.compile(
            r"(?:(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\ba2\b|"
            r"grundkenntnisse\s+in\s+deutsch|basic\s+german)",
            flags=re.I,
        ),
    ),
    (
        "A1",
        re.compile(
            r"(?:(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\ba1\b|"
            r"no\s+german\s+required|deutschkenntnisse\s+(?:sind\s+)?kein\s+muss)",
            flags=re.I,
        ),
    ),
)

_RESEARCH_ORG_RE = re.compile(
    r"\b(?:universität|university|hochschule|fraunhofer|max[- ]planck|helmholtz|leibniz|"
    r"dfki|lehrstuhl|institut\s+für|research\s+institute|forschungszentrum|dlr)\b",
    flags=re.I,
)
_KONZERN_ORG_RE = re.compile(
    r"\b(?:ag|se|kgaa|holding|group|konzern|bank|automotive|siemens|bosch|bmw|mercedes|"
    r"allianz|telekom|sap|infineon|continental|zf)\b",
    flags=re.I,
)


def _word_trigrams(text: str) -> set[tuple[str, str, str]]:
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    if len(tokens) < 3:
        return set()
    return {(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)}


def jaccard_similarity(a: set[Any], b: set[Any]) -> float:
    """Compute exact Jaccard similarity between two sets."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def deduplicate_raw_postings(
    postings: list[dict[str, Any]],
    *,
    jaccard_threshold: float = 0.75,
) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicate postings via normalized `(title, company)` and 3-gram Jaccard similarity."""
    kept: list[dict[str, Any]] = []
    kept_trigrams: list[set[tuple[str, str, str]]] = []
    seen_title_company: set[tuple[str, str]] = set()
    dropped = 0

    for item in postings:
        title_norm = re.sub(r"\s+", " ", str(item.get("title") or "").strip().lower())
        company_norm = re.sub(r"\s+", " ", str(item.get("company") or "").strip().lower())
        key = (title_norm, company_norm)
        if title_norm and company_norm and key in seen_title_company:
            dropped += 1
            continue

        desc = str(item.get("description") or "")
        trigrams = _word_trigrams(desc)
        is_dup = False
        if trigrams:
            n_cur = len(trigrams)
            for prev in kept_trigrams:
                n_prev = len(prev)
                if n_prev == 0:
                    continue
                if min(n_cur, n_prev) / max(n_cur, n_prev) < jaccard_threshold:
                    continue
                if jaccard_similarity(trigrams, prev) >= jaccard_threshold:
                    is_dup = True
                    break
        if is_dup:
            dropped += 1
            continue

        if title_norm and company_norm:
            seen_title_company.add(key)
        kept.append(item)
        kept_trigrams.append(trigrams)

    return kept, dropped


def infer_role_type(title: str, description: str, role_query: str = "") -> RoleType:
    """Deterministically infer canonical `RoleType` from title, query, and description."""
    title_q = f"{title} {role_query}".lower()
    full = f"{title_q} {description[:1200].lower()}"

    if re.search(
        r"\b(?:abschlussarbeit|masterarbeit|bachelorarbeit|master\s+thesis|bachelor\s+thesis|"
        r"thesis\s+student)\b",
        title_q,
    ):
        return "abschlussarbeit"
    if re.search(
        r"\b(?:hiwi|wissenschaftliche[rn]?\s+hilfskraft|studentische[rn]?\s+hilfskraft|"
        r"student\s+research\s+assistant|research\s+assistant)\b",
        title_q,
    ):
        return "hiwi"
    if re.search(r"\b(?:werkstudent\w*|working\s+student)\b", title_q):
        return "werkstudent"
    if re.search(r"\b(?:pflichtpraktikum|mandatory\s+internship)\b", full):
        return "praktikum_pflicht"
    if re.search(r"\b(?:praktikum|praktikant\w*|intern\b|internship)\b", title_q):
        return "praktikum_freiwillig"
    if re.search(
        r"\b(?:junior|absolvent\w*|graduate|entry[- ]level|berufseinstieg|trainee)\b",
        title_q,
    ):
        return "junior"
    # Fallback scan on full snippet for Werkstudent / Abschlussarbeit / HiWi
    if re.search(r"\b(?:werkstudent\w*|working\s+student)\b", full):
        return "werkstudent"
    if re.search(r"\b(?:abschlussarbeit|masterarbeit|bachelorarbeit)\b", full):
        return "abschlussarbeit"
    if re.search(r"\b(?:praktikum|internship)\b", full):
        return "praktikum_freiwillig"
    return "other"


def infer_work_mode(description: str, *, remote_flag: bool = False) -> WorkMode:
    """Deterministically classify remote / hybrid / onsite / unknown."""
    if remote_flag or re.search(
        r"\b(?:100\s*%\s*remote|fully\s+remote|full[- ]remote|komplett\s+remote|"
        r"deutschlandweit\s+remote|remote[- ]first)\b",
        description,
        flags=re.I,
    ):
        return "remote"
    if re.search(
        r"\b(?:hybrid|mobiles?\s+arbeiten|home[- ]?office|remote\s+möglich|teilweise\s+remote|"
        r"flexible\s+arbeitsort)\b",
        description,
        flags=re.I,
    ):
        return "hybrid"
    if re.search(
        r"\b(?:vor\s+ort|präsenz|on[- ]?site|am\s+standort)\b",
        description,
        flags=re.I,
    ):
        return "onsite"
    return "unknown"


def normalize_city(raw_location: str, description: str = "") -> str:
    """Normalize German city strings (stripping zip codes / regions) to canonical city names."""
    cleaned = re.sub(r"\b\d{5}\b", "", raw_location or "")
    cleaned = re.sub(r"\([^)]*\)", "", cleaned).strip(" ,;-")
    lower = cleaned.lower()

    for alias, canonical in _CITY_ALIASES.items():
        if alias in lower:
            return canonical

    if cleaned:
        first_part = re.split(r"[,;/|]", cleaned)[0].strip()
        if first_part and len(first_part) <= 40:
            return first_part

    desc_head = description[:600].lower()
    for alias, canonical in _CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", desc_head):
            return canonical
    return "Germany"


def extract_tech_skills(title: str, description: str) -> list[str]:
    """Match canonical tech skills from `TECH_TAXONOMY` cleanly using word boundaries."""
    haystack = f"{title}\n{description}"
    found = [term for term, pattern in _TECH_PATTERNS if pattern.search(haystack)]
    return sorted(set(found))


def extract_german_level_hint(description: str) -> CEFRLevel | None:
    """Return the highest explicit German CEFR hint found in a posting."""
    for level, pattern in _GERMAN_LEVEL_PATTERNS:
        if pattern.search(description):
            return level
    return None


def infer_company_archetype(
    company: str,
    title: str,
    tone: str,
    role_type: RoleType,
) -> str:
    """Infer coarse German employer archetype (konzern | mittelstand | startup | research)."""
    blob = f"{company} {title}"
    if role_type == "hiwi" or _RESEARCH_ORG_RE.search(blob):
        return "research"
    if _KONZERN_ORG_RE.search(company):
        return "konzern"
    if tone in {"du", "english_casual"}:
        return "startup"
    return "mittelstand"


def extract_derived_record(raw_posting: dict[str, Any], *, record_id: str) -> dict[str, Any]:
    """Convert one raw job posting into a copyright-clean derived metadata record.

    Contains ZERO raw description text snippets, ZERO prose sentences, and ZERO contact PII.
    """
    title = str(raw_posting.get("title") or "")
    company = str(raw_posting.get("company") or "")
    description = str(raw_posting.get("description") or "")
    location = str(raw_posting.get("location") or "")
    role_query = str(raw_posting.get("role_query") or "")
    remote_flag = bool(raw_posting.get("remote", False))

    language = detect_language(description)
    tone = detect_tone(description, language)
    role_type = infer_role_type(title, description, role_query=role_query)
    work_mode = infer_work_mode(f"{title}\n{location}\n{description}", remote_flag=remote_flag)
    city = normalize_city(location, description)
    tech_skills = extract_tech_skills(title, description)
    german_hint = extract_german_level_hint(description)
    photo_forbidden = detect_photo_forbidden(description)
    archetype = infer_company_archetype(company, title, tone, role_type)
    word_count = len(_WORD_TOKEN_RE.findall(description))

    return {
        "record_id": record_id,
        "source": str(raw_posting.get("source") or "unknown"),
        "source_url": str(raw_posting.get("url") or ""),
        "role_type": role_type,
        "language": language,
        "tone": tone,
        "city": city,
        "work_mode": work_mode,
        "company_archetype_hint": archetype,
        "photo_explicitly_forbidden": photo_forbidden,
        "detected_tech_skills": tech_skills,
        "required_german_level_hint": german_hint,
        "word_count": word_count,
        "extracted_at": datetime.now(UTC).isoformat(),
    }


def summarize_derived_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary distribution counts for logging and synthetic JD grounding."""
    sources = Counter(r["source"] for r in records)
    roles = Counter(r["role_type"] for r in records)
    langs = Counter(r["language"] for r in records)
    tones = Counter(r["tone"] for r in records)
    modes = Counter(r["work_mode"] for r in records)
    archetypes = Counter(r["company_archetype_hint"] for r in records)
    cities = Counter(r["city"] for r in records)
    skills = Counter(skill for r in records for skill in r.get("detected_tech_skills", []))
    german_hints = Counter(str(r.get("required_german_level_hint") or "none") for r in records)
    photo_forbid_count = sum(1 for r in records if r.get("photo_explicitly_forbidden"))
    avg_words = (
        round(sum(int(r.get("word_count", 0)) for r in records) / len(records), 1)
        if records
        else 0.0
    )

    return {
        "total_derived": len(records),
        "sources": dict(sources),
        "role_types": dict(roles),
        "languages": dict(langs),
        "tones": dict(tones),
        "work_modes": dict(modes),
        "archetypes": dict(archetypes),
        "top_cities": dict(cities.most_common(15)),
        "top_skills": dict(skills.most_common(25)),
        "german_level_hints": dict(german_hints),
        "photo_explicitly_forbidden_count": photo_forbid_count,
        "avg_word_count": avg_words,
    }


def run_derive_and_purge(
    *,
    ba_limit: int = 350,
    arbeitnow_limit: int = 250,
    arbeitnow_max_pages: int = 15,
    min_chars: int = 500,
    ba_delay_s: float = 0.15,
    arbeitnow_delay_s: float = 0.35,
    raw_dir: Path = Path("data/raw/week7_pull"),
    out_path: Path = Path("data/derived/train_jd_fields.jsonl"),
    jaccard_threshold: float = 0.75,
    ba_queries: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect live JDs into `data/raw/`, extract derived metadata, and ALWAYS purge raw files."""
    raw_postings: list[dict[str, Any]] = []
    source_errors: dict[str, str] = {}

    try:
        if ba_limit > 0:
            try:
                ba_jobs = collect_ba_jobs(
                    queries=ba_queries or EXPANDED_BA_QUERIES,
                    limit=ba_limit,
                    min_chars=min_chars,
                    delay_s=ba_delay_s,
                    enforce_tdm_check=True,
                )
                save_jsonl(ba_jobs, raw_dir / "ba.jsonl")
                raw_postings.extend(ba_jobs)
            except Exception as exc:  # noqa: BLE001
                source_errors["bundesagentur"] = str(exc)

        if arbeitnow_limit > 0:
            try:
                an_jobs = collect_arbeitnow_jobs(
                    limit=arbeitnow_limit,
                    max_pages=arbeitnow_max_pages,
                    min_chars=min_chars,
                    delay_s=arbeitnow_delay_s,
                    enforce_tdm_check=True,
                )
                save_jsonl(an_jobs, raw_dir / "arbeitnow.jsonl")
                raw_postings.extend(an_jobs)
            except Exception as exc:  # noqa: BLE001
                source_errors["arbeitnow"] = str(exc)

        deduped, dropped_dups = deduplicate_raw_postings(
            raw_postings,
            jaccard_threshold=jaccard_threshold,
        )
        derived_records = [
            extract_derived_record(item, record_id=f"DERIVED_{idx:04d}")
            for idx, item in enumerate(deduped, start=1)
        ]
        save_jsonl(derived_records, out_path)

        summary = summarize_derived_records(derived_records)
        summary["raw_collected"] = len(raw_postings)
        summary["duplicates_dropped"] = dropped_dups
        summary["source_errors"] = source_errors
        return derived_records, summary
    finally:
        # Mandatory § 44b Abs. 2 S. 2 UrhG cleanup: always purge raw files even on partial failure.
        purge_raw_directory(raw_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect live German tech JDs, extract derived fields, and purge raw text."
    )
    parser.add_argument("--ba-limit", type=int, default=350)
    parser.add_argument("--arbeitnow-limit", type=int, default=250)
    parser.add_argument("--arbeitnow-max-pages", type=int, default=15)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--ba-delay", type=float, default=0.15)
    parser.add_argument("--arbeitnow-delay", type=float, default=0.35)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/week7_pull"))
    parser.add_argument("--out", type=Path, default=Path("data/derived/train_jd_fields.jsonl"))
    parser.add_argument("--jaccard-threshold", type=float, default=0.75)
    args = parser.parse_args(argv)

    records, summary = run_derive_and_purge(
        ba_limit=args.ba_limit,
        arbeitnow_limit=args.arbeitnow_limit,
        arbeitnow_max_pages=args.arbeitnow_max_pages,
        min_chars=args.min_chars,
        ba_delay_s=args.ba_delay,
        arbeitnow_delay_s=args.arbeitnow_delay,
        raw_dir=args.raw_dir,
        out_path=args.out,
        jaccard_threshold=args.jaccard_threshold,
    )
    print(f"Saved {len(records)} copyright-clean derived records to {args.out}")
    print("Attribution: Arbeitnow.com (for Arbeitnow postings) & Bundesagentur für Arbeit API")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
