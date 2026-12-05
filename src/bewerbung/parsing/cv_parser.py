"""CV PDF/text extraction, ATS reading-order sanity check, and cached Call-0 profile parsing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import yaml
from jinja2 import Environment, FileSystemLoader

from bewerbung.llm.client import LLMClient
from bewerbung.parsing.schemas import CandidateProfile

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "bewerbungshelfer"
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass(slots=True)
class CVExtractionResult:
    raw_text: str
    page_count: int
    char_count: int
    ats_ok: bool
    ats_warnings: list[str] = field(default_factory=list)
    text_sha256: str = ""


def _analyze_ats_readability(text: str, page_count: int) -> list[str]:
    """Run deterministic ATS sanity heuristics on extracted CV PDF text."""
    warnings: list[str] = []
    cleaned = text.strip()

    if len(cleaned) < 100:
        warnings.append(
            "Very little selectable text extracted (<100 chars). Your CV may be a scanned/image "
            "PDF — ATS systems (Personio, Workday, SuccessFactors) cannot parse image-only CVs."
        )
        return warnings

    if page_count > 2:
        warnings.append(
            f"CV is {page_count} pages long. German student/junior tech CVs "
            "are typically 1–2 pages."
        )

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if lines:
        very_short = sum(1 for line in lines if len(line) <= 3)
        if len(lines) >= 20 and (very_short / len(lines)) > 0.25:
            warnings.append(
                "High fraction of fragmented 1–3 char lines detected — multi-column tables or "
                "graphic sidebars may be scrambling reading order for ATS parsers."
            )

    if "\ufffd" in cleaned or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", cleaned):
        warnings.append(
            "Broken character encodings / replacement symbols detected (font encoding issue)."
        )

    return warnings


def extract_cv_text(cv_path: Path) -> CVExtractionResult:
    """Extract text from a CV PDF (or plain text/markdown file) and run ATS checks."""
    suffix = cv_path.suffix.lower()
    if suffix == ".pdf":
        doc = pymupdf.open(cv_path)
        try:
            page_count = len(doc)
            pages = [page.get_text("text") for page in doc]
            seen_uris: set[str] = set()
            uris: list[str] = []
            for page in doc:
                for link in page.get_links():
                    uri = str(link.get("uri") or "").strip()
                    if uri.startswith(("http://", "https://")) and uri not in seen_uris:
                        seen_uris.add(uri)
                        uris.append(uri)
        finally:
            doc.close()
        text = "\n\n".join(pages).strip()
        if uris:
            link_block = "\n".join(f"- {u}" for u in uris)
            text = f"{text}\n\nEmbedded PDF Links:\n{link_block}"
    else:
        text = cv_path.read_text(encoding="utf-8").strip()
        page_count = 1

    warnings = _analyze_ats_readability(text, page_count)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return CVExtractionResult(
        raw_text=text,
        page_count=page_count,
        char_count=len(text),
        ats_ok=len(warnings) == 0,
        ats_warnings=warnings,
        text_sha256=digest,
    )


def load_structured_profile(path: Path) -> CandidateProfile:
    """Load an already-verified CandidateProfile from JSON or YAML (skips Call 0)."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw)
        if isinstance(data, list) and data:
            data = data[0]
        return CandidateProfile.model_validate(data)
    return CandidateProfile.model_validate_json(raw)


def parse_cv_to_profile(
    cv_path: Path,
    llm_client: LLMClient,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> tuple[CandidateProfile, CVExtractionResult, bool]:
    """Call 0: parse CV into cached CandidateProfile -> (profile, extraction, from_cache)."""
    if cv_path.suffix.lower() in {".json", ".yaml", ".yml"}:
        profile = load_structured_profile(cv_path)
        raw = cv_path.read_text(encoding="utf-8")
        ext = CVExtractionResult(
            raw_text=raw,
            page_count=1,
            char_count=len(raw),
            ats_ok=True,
            text_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        )
        return profile, ext, True

    extract = extract_cv_text(cv_path)
    cache_file = cache_dir / f"profile_{extract.text_sha256[:16]}.json"
    if not force_refresh and cache_file.exists():
        cached_profile = CandidateProfile.model_validate_json(
            cache_file.read_text(encoding="utf-8")
        )
        return cached_profile, extract, True

    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("profile_extract.jinja")
    prompt = template.render(
        schema_json=json.dumps(CandidateProfile.model_json_schema(), ensure_ascii=False),
        cv_text=extract.raw_text[:10000],
    )
    profile, _, _ = llm_client.complete_json(
        [
            {"role": "system", "content": "Extract candidate CV facts into strict JSON."},
            {"role": "user", "content": prompt},
        ],
        CandidateProfile,
        temperature=0.0,
        max_tokens=3000,
        retries=1,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    return profile, extract, False
