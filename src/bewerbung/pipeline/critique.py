"""German Lebenslauf audit (0-LLM deterministic + frozen critique.jinja) & grounded bullets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field

from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.llm.client import LLMClient, LLMResponse
from bewerbung.parsing.schemas import CandidateProfile

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_HOME_COUNTRY_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "CV_RELIGION_OR_CASTE",
        r"\b(?:religion|konfession|hindu|muslim|christian|catholic|caste|kaste)\b",
        "Remove religion/confession/caste — never included on German tech CVs (AGG).",
    ),
    (
        "CV_MARITAL_STATUS",
        r"\b(?:marital\s+status|familienstand|ledig|verheiratet|unmarried|single\s+status)\b",
        "Remove marital status ('Familienstand') — outdated and unnecessary in Germany.",
    ),
    (
        "CV_PARENTS_NAME",
        r"\b(?:father'?s?\s+name|mother'?s?\s+name|name\s+des\s+vaters|name\s+der\s+mutter)\b",
        "Remove parents' names — never included in German Lebensläufe.",
    ),
    (
        "CV_GOVERNMENT_ID",
        r"\b(?:passport\s*(?:no|nr|number)|reisepass[- ]?nr|aadhaar|cnic|national\s+id|"
        r"personalausweis[- ]?nr)\b",
        "Remove passport or national ID numbers for privacy and German CV norms.",
    ),
)

_MM_YYYY_RE = re.compile(r"^\s*(\d{1,2})\s*[/.-]\s*(\d{4})\s*$")
_YYYY_MM_RE = re.compile(r"^\s*(\d{4})\s*[-/]\s*(\d{1,2})\s*$")
_YYYY_RE = re.compile(r"^\s*(\d{4})\s*$")


@dataclass(slots=True)
class CVAuditFinding:
    code: str
    severity: Literal["high", "medium", "low"]
    message: str
    suggested_fix: str


@dataclass(slots=True)
class CVAuditReport:
    passed: bool
    findings: list[CVAuditFinding] = field(default_factory=list)
    detected_gaps_months: list[tuple[str, str, int]] = field(default_factory=list)


class CritiqueIssueItem(BaseModel):
    severity: Literal["high", "medium", "low"] = "medium"
    category: str
    quote: str = ""
    explanation: str
    suggested_fix: str = ""


class LLMCritiqueReport(BaseModel):
    summary: str = ""
    issues: list[CritiqueIssueItem] = Field(default_factory=list)
    revised_excerpt: str = ""


class TailoredItem(BaseModel):
    item_id: str = Field(..., description="Exact experience/project ID e.g. exp_1 or proj_1")
    tailored_bullets: list[str] = Field(default_factory=list)


class BulletTailoringPayload(BaseModel):
    items: list[TailoredItem] = Field(default_factory=list)


@dataclass(slots=True)
class TailoredBulletResult:
    item_id: str
    original_bullets: list[str]
    tailored_bullets: list[str]
    rejected_for_grounding: list[str] = field(default_factory=list)


def _parse_year_month(raw: str | None, *, default_end: date) -> int | None:
    """Convert MM/YYYY, YYYY-MM, YYYY, or 'present' into an integer month index."""
    if not raw or not raw.strip():
        return None
    s = raw.strip().lower()
    if s in {"present", "heute", "aktuell", "current", "now", "ongoing"}:
        return default_end.year * 12 + default_end.month
    m = _MM_YYYY_RE.match(s)
    if m:
        month, year = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return year * 12 + month
    m = _YYYY_MM_RE.match(s)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return year * 12 + month
    m = _YYYY_RE.match(s)
    if m:
        return int(m.group(1)) * 12 + 6
    return None


def _fmt_ym(month_idx: int) -> str:
    year = (month_idx - 1) // 12
    month = ((month_idx - 1) % 12) + 1
    return f"{month:02d}/{year}"


def detect_timeline_gaps(
    profile: CandidateProfile,
    *,
    min_gap_months: int = 4,
    today: date | None = None,
) -> list[tuple[str, str, int]]:
    """Find unexplained timeline gaps (>3 months) across merged education + experience intervals."""
    ref_day = today or date.today()
    intervals: list[tuple[int, int]] = []

    for edu in profile.education:
        start = _parse_year_month(edu.start_date, default_end=ref_day)
        end = _parse_year_month(edu.expected_graduation, default_end=ref_day)
        if start is not None:
            intervals.append((start, max(start, end if end is not None else start)))

    for exp in profile.experience:
        start = _parse_year_month(exp.start_date, default_end=ref_day)
        end = _parse_year_month(exp.end_date, default_end=ref_day)
        if start is not None:
            intervals.append(
                (
                    start,
                    max(
                        start,
                        end if end is not None else (ref_day.year * 12 + ref_day.month),
                    ),
                )
            )

    if len(intervals) < 2:
        return []

    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))

    gaps: list[tuple[str, str, int]] = []
    for (_, prev_e), (next_s, _) in zip(merged, merged[1:], strict=False):
        gap_months = next_s - prev_e - 1
        if gap_months >= min_gap_months:
            gaps.append((_fmt_ym(prev_e), _fmt_ym(next_s), gap_months))
    return gaps


def audit_lebenslauf_deterministic(
    profile: CandidateProfile,
    *,
    raw_cv_text: str = "",
    photo_forbidden: bool = False,
    today: date | None = None,
) -> CVAuditReport:
    """Zero-LLM German Lebenslauf norms audit (gaps >3 mo, home-country leaks, links, grades)."""
    findings: list[CVAuditFinding] = []

    # 1. Home-country non-German personal fields in raw CV text
    if raw_cv_text.strip():
        for code, pattern, fix in _HOME_COUNTRY_PATTERNS:
            if re.search(pattern, raw_cv_text, flags=re.IGNORECASE):
                findings.append(
                    CVAuditFinding(
                        code=code,
                        severity="high",
                        message=f"Detected non-German home-country field ({code}) in CV text.",
                        suggested_fix=fix,
                    )
                )

    # 2. Unexplained timeline gaps > 3 months
    gaps = detect_timeline_gaps(profile, min_gap_months=4, today=today)
    for start_str, end_str, months in gaps:
        findings.append(
            CVAuditFinding(
                code="CV_TIMELINE_GAP",
                severity="medium",
                message=f"Timeline gap of ~{months} months between {start_str} and {end_str}.",
                suggested_fix=(
                    "German recruiters expect a seamless ('lückenlos') CV. Add a concise 1-line "
                    "entry (e.g. 'Studienvorbereitung, Visumsverfahren und Deutschkurs')."
                ),
            )
        )

    # 3. GitHub / technical portfolio link check
    has_tech_link = any(
        k in profile.links for k in ("github", "gitlab", "portfolio", "website")
    ) or any(proj.url for proj in profile.projects)
    if not has_tech_link:
        findings.append(
            CVAuditFinding(
                code="CV_MISSING_GITHUB",
                severity="medium",
                message="No GitHub, GitLab, or portfolio URL found in your profile.",
                suggested_fix="Add a clickable GitHub/portfolio URL with 2–3 pinned tech repos.",
            )
        )

    # 4. Foreign grade without German Bavarian conversion
    for edu in profile.education:
        if edu.grade_original and edu.grade_german is None:
            findings.append(
                CVAuditFinding(
                    code="CV_UNCONVERTED_GRADE",
                    severity="low",
                    message=(
                        f"Degree '{edu.degree} {edu.field}' lists '{edu.grade_original}' "
                        "without a German-equivalent grade."
                    ),
                    suggested_fix=(
                        "Use the Bavarian Grade Converter (with your transcript's N_min) and "
                        "show e.g. '8.1/10 (entspricht ca. 2,1 nach Bayerischer Formel)'."
                    ),
                )
            )

    # 5. Photo ban reminder
    if photo_forbidden:
        findings.append(
            CVAuditFinding(
                code="CV_PHOTO_FORBIDDEN",
                severity="high",
                message="Target posting explicitly forbids photos ('ohne Foto' / anonymized).",
                suggested_fix="Export your Lebenslauf strictly WITHOUT a profile photo.",
            )
        )

    # 6. Weak / empty bullet impact check
    if not profile.experience and not profile.projects:
        findings.append(
            CVAuditFinding(
                code="CV_NO_EXPERIENCE_OR_PROJECTS",
                severity="high",
                message="Neither work experience nor technical projects are listed.",
                suggested_fix=(
                    "Add 2–3 university or personal coding projects with measurable outcomes."
                ),
            )
        )

    has_high = any(f.severity == "high" for f in findings)
    return CVAuditReport(
        passed=not has_high,
        findings=findings,
        detected_gaps_months=gaps,
    )


def run_llm_document_critique(
    *,
    doc_type: Literal["Anschreiben", "Lebenslauf"],
    draft_text: str,
    llm_client: LLMClient,
    jd_text: str = "",
) -> tuple[LLMCritiqueReport, LLMResponse]:
    """Run the frozen `v0.1.0` `critique.jinja` prompt returning structured review findings."""
    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("critique.jinja")
    prompt = template.render(
        doc_type=doc_type,
        jd_text=jd_text.strip() or "None provided",
        draft_text=draft_text[:6000],
    )
    report, resp, _ = llm_client.complete_json(
        [
            {
                "role": "system",
                "content": "Return ONLY valid JSON matching the requested German audit schema.",
            },
            {"role": "user", "content": prompt},
        ],
        LLMCritiqueReport,
        temperature=0.0,
        max_tokens=1400,
        retries=1,
    )
    return report, resp


def tailor_cv_bullets(
    *,
    profile: CandidateProfile,
    jd_text: str,
    llm_client: LLMClient,
    language: Literal["de", "en"] = "en",
) -> tuple[list[TailoredBulletResult], LLMResponse]:
    """Tailor existing CV bullets to a JD with strict deterministic anti-hallucination verification.

    Any rewritten bullet that introduces an unverified tech skill, metric, or CEFR level is
    automatically rejected and replaced with the original truthful bullet.
    """
    source_items: list[dict[str, object]] = []
    orig_map: dict[str, list[str]] = {}
    for exp in profile.experience:
        if exp.highlights:
            source_items.append(
                {
                    "item_id": exp.id,
                    "title": f"{exp.role} @ {exp.organization}",
                    "bullets": exp.highlights,
                }
            )
            orig_map[exp.id] = list(exp.highlights)
    for proj in profile.projects:
        bullets = [f"{proj.name} ({', '.join(proj.tech_stack)}): {proj.summary}"]
        source_items.append(
            {
                "item_id": proj.id,
                "title": proj.name,
                "bullets": bullets,
            }
        )
        orig_map[proj.id] = bullets

    if not source_items:
        empty_resp = LLMResponse(
            content="{}",
            raw_content="{}",
            thinking=None,
            model=llm_client.config.model,
            prompt_tokens=0,
            completion_tokens=0,
            latency_s=0.0,
        )
        return [], empty_resp

    schema_json = json.dumps(BulletTailoringPayload.model_json_schema(), ensure_ascii=False)
    prompt = (
        f"Rewrite the candidate's existing CV bullets in `{language}` so they align cleanly with "
        "the target job description's terminology while remaining 100% truthful.\n"
        "NON-NEGOTIABLE RULES:\n"
        "- NEVER invent ANY new tool, programming language, framework, metric, percentage, "
        "company, or responsibility not already present in the original bullets or profile.\n"
        "- Keep each bullet concise (1 line, action verb + verified tool + verified outcome).\n"
        "- Preserve exact `item_id` values.\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Verified Skills: {', '.join(profile.skills)}\n"
        f"Original Items:\n{json.dumps(source_items, indent=2, ensure_ascii=False)}\n\n"
        f"Target Job Posting:\n{jd_text[:2500]}"
    )

    payload, resp, _ = llm_client.complete_json(
        [
            {
                "role": "system",
                "content": (
                    "Tailor CV bullets strictly using verified candidate facts. "
                    "Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        BulletTailoringPayload,
        temperature=0.1,
        max_tokens=1400,
        retries=1,
    )

    by_id = {item.item_id: item.tailored_bullets for item in payload.items}
    results: list[TailoredBulletResult] = []
    for item_id, orig_bullets in orig_map.items():
        proposed = by_id.get(item_id) or orig_bullets
        accepted: list[str] = []
        rejected: list[str] = []
        for idx, bullet in enumerate(proposed):
            clean_b = bullet.strip()
            if not clean_b:
                continue
            ground = check_entity_grounding(clean_b, profile)
            if ground.passed:
                accepted.append(clean_b)
            else:
                rejected.append(
                    f"{clean_b} [blocked: {', '.join(u.claim for u in ground.unsupported_claims)}]"
                )
                if idx < len(orig_bullets):
                    accepted.append(orig_bullets[idx])
        if not accepted:
            accepted = list(orig_bullets)
        results.append(
            TailoredBulletResult(
                item_id=item_id,
                original_bullets=orig_bullets,
                tailored_bullets=accepted,
                rejected_for_grounding=rejected,
            )
        )
    return results, resp
