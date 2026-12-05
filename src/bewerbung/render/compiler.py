"""In-process Typst DIN 5008 Anschreiben compiler with bundled OFL font & strict 1-page check."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pymupdf
import typst

from bewerbung.parsing.schemas import CandidateProfile, ParsedJD
from bewerbung.utils.salutation import build_closing, build_salutation, format_address_recipient

RENDER_DIR = Path(__file__).resolve().parent
FONTS_DIR = RENDER_DIR / "fonts"
ANSCHREIBEN_TEMPLATE = RENDER_DIR / "templates" / "anschreiben.typ"
LEBENSLAUF_TEMPLATE = RENDER_DIR / "templates" / "lebenslauf.typ"


@dataclass(slots=True)
class CompiledPDFResult:
    pdf_bytes: bytes
    page_count: int
    is_one_page: bool
    filename: str
    plain_text_letter: str


def _slugify(text: str, max_len: int = 36) -> str:
    replacements = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned).strip("_")
    if len(cleaned) > max_len:
        cut = cleaned[:max_len]
        if "_" in cut and not cleaned[max_len].startswith("_"):
            cut = cut.rsplit("_", 1)[0]
        cleaned = cut.strip("_")
    return cleaned or "Bewerbung"


def build_pdf_filename(role_title: str, full_name: str, *, language: str = "de") -> str:
    prefix = "CoverLetter" if language == "en" else "Anschreiben"
    role_slug = _slugify(role_title, max_len=36)
    name_slug = _slugify(full_name, max_len=28)
    return f"{prefix}_{role_slug}_{name_slug}.pdf"


def _format_location_date(city: str, today: date, *, language: str) -> str:
    if language == "en":
        return f"{city}, {today.strftime('%B %d, %Y').replace(' 0', ' ')}"
    return f"{city}, {today.strftime('%d.%m.%Y')}"


def _default_anlagen(profile: CandidateProfile, *, language: str) -> tuple[str, str]:
    is_student = profile.permit_type == "student_16b" or any(
        edu.expected_graduation for edu in profile.education
    )
    if language == "en":
        items = (
            "CV, Enrollment Certificate, Academic Transcripts, References"
            if is_student
            else "CV, Degree Certificates, References"
        )
        return "Attachments", items
    items = (
        "Lebenslauf, Immatrikulationsbescheinigung, Notenspiegel, Zeugnisse"
        if is_student
        else "Lebenslauf, Abschlusszeugnisse, Arbeitszeugnisse"
    )
    return "Anlagen", items


def compile_anschreiben_pdf(
    *,
    profile: CandidateProfile,
    parsed_jd: ParsedJD,
    letter_body: str,
    target_language: str | None = None,
    today: date | None = None,
    out_path: Path | None = None,
) -> CompiledPDFResult:
    """Render a verified DIN 5008 A4 Anschreiben PDF in-process using bundled Inter OFL font."""
    lang = target_language or ("en" if parsed_jd.language == "en" else "de")
    tone = parsed_jd.tone
    if lang == "en" and tone in {"sie", "du"}:
        tone = "english_formal"

    now = today or date.today()
    salutation = build_salutation(parsed_jd.contact_person, language=lang, tone=tone)
    closing = build_closing(language=lang, tone=tone)
    recipient_lines = format_address_recipient(
        parsed_jd.company,
        parsed_jd.contact_person,
        city_line=parsed_jd.location,
        language=lang,
    )

    subject = (
        f"Application: {parsed_jd.role_title}"
        if lang == "en"
        else f"Bewerbung als {parsed_jd.role_title}"
    )
    if lang == "de" and parsed_jd.role_title.lower().startswith("bewerbung"):
        subject = parsed_jd.role_title

    contact_parts = [p for p in (profile.city, profile.email, profile.phone) if p]
    if profile.links.get("github"):
        contact_parts.append(profile.links["github"].replace("https://", ""))
    sender_contact_line = "  |  ".join(contact_parts)
    return_address_line = f"{profile.full_name} · {profile.city}" + (
        f" · {profile.email}" if profile.email else ""
    )

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", letter_body.strip()) if p.strip()]
    anlagen_label, anlagen = _default_anlagen(profile, language=lang)
    location_date = _format_location_date(profile.city, now, language=lang)

    payload = {
        "language": lang,
        "sender_name": profile.full_name,
        "sender_contact_line": sender_contact_line,
        "return_address_line": return_address_line,
        "recipient_lines": recipient_lines,
        "location_date": location_date,
        "subject": subject,
        "salutation": salutation,
        "paragraphs": paragraphs,
        "closing": closing,
        "anlagen_label": anlagen_label,
        "anlagen": anlagen,
    }

    pdf_bytes = typst.compile(
        str(ANSCHREIBEN_TEMPLATE),
        sys_inputs={"data": json.dumps(payload, ensure_ascii=False)},
        font_paths=[str(FONTS_DIR)],
    )

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_count = len(doc)
    finally:
        doc.close()

    filename = build_pdf_filename(parsed_jd.role_title, profile.full_name, language=lang)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)

    plain_text = "\n\n".join([salutation, *paragraphs, f"{closing}\n{profile.full_name}"])
    return CompiledPDFResult(
        pdf_bytes=pdf_bytes,
        page_count=page_count,
        is_one_page=(page_count == 1),
        filename=filename,
        plain_text_letter=plain_text,
    )


def build_cv_filename(full_name: str, *, language: str = "de") -> str:
    prefix = "CV" if language == "en" else "Lebenslauf"
    return f"{prefix}_{_slugify(full_name, max_len=32)}.pdf"


def _format_permit_availability(profile: CandidateProfile, *, language: str) -> str:
    parts: list[str] = []
    if profile.earliest_start_date:
        label = "Available from" if language == "en" else "Verfügbar ab"
        parts.append(f"{label} {profile.earliest_start_date}")
    if profile.available_hours_per_week:
        unit = "h/week" if language == "en" else "Std./Woche"
        parts.append(f"{profile.available_hours_per_week} {unit}")
    if profile.permit_note:
        parts.append(profile.permit_note)
    elif profile.permit_type == "student_16b":
        parts.append(
            "Student residence permit (§ 16b AufenthG: 140 full / 280 half days or 20 h/week)"
            if language == "en"
            else (
                "Aufenthaltserlaubnis § 16b AufenthG "
                "(140 ganze / 280 halbe Tage bzw. 20 Std./Woche)"
            )
        )
    elif profile.permit_type == "graduate_20":
        parts.append(
            "Graduate job-seeker permit (§ 20 AufenthG, unrestricted work)"
            if language == "en"
            else "Aufenthaltserlaubnis § 20 AufenthG (uneingeschränkte Erwerbstätigkeit)"
        )
    return " · ".join(parts)


def compile_lebenslauf_pdf(
    *,
    profile: CandidateProfile,
    language: str = "de",
    headline: str = "",
    tailored_bullets_by_id: dict[str, list[str]] | None = None,
    out_path: Path | None = None,
) -> CompiledPDFResult:
    """Compile a single-column ATS-safe German/English Lebenslauf PDF with bundled Inter font."""
    lang = "en" if language == "en" else "de"
    overrides = tailored_bullets_by_id or {}

    contact_parts = [p for p in (profile.city, profile.email, profile.phone) if p]
    for key in ("github", "linkedin", "portfolio"):
        if profile.links.get(key):
            contact_parts.append(profile.links[key].replace("https://", "").replace("http://", ""))

    exp_rows = []
    for exp in profile.experience:
        end_label = exp.end_date or ("Present" if lang == "en" else "Heute")
        exp_rows.append(
            {
                "role": exp.role,
                "organization": exp.organization,
                "location": exp.location or "",
                "dates": f"{exp.start_date} – {end_label}",
                "bullets": overrides.get(exp.id) or list(exp.highlights),
            }
        )

    edu_rows = []
    for edu in profile.education:
        start = edu.start_date or ""
        end = edu.expected_graduation or ("Present" if lang == "en" else "Heute")
        dates = f"{start} – {end}".strip(" –")
        grade_parts: list[str] = []
        if edu.grade_german is not None:
            g_raw = f"{edu.grade_german:.1f}"
            g_str = g_raw.replace(".", ",") if lang == "de" else g_raw
            grade_parts.append(
                f"German grade: {g_str}" if lang == "en" else f"Notendurchschnitt: {g_str}"
            )
        if edu.grade_original:
            grade_parts.append(f"Original: {edu.grade_original}")
        edu_rows.append(
            {
                "degree": edu.degree,
                "field": edu.field,
                "institution": edu.institution,
                "dates": dates,
                "grade_line": " · ".join(grade_parts),
            }
        )

    proj_rows = []
    for proj in profile.projects:
        proj_rows.append(
            {
                "name": proj.name,
                "tech_line": ", ".join(proj.tech_stack),
                "bullets": overrides.get(proj.id) or [proj.summary],
                "url": (proj.url or "").replace("https://", "").replace("http://", ""),
            }
        )

    lang_line = (
        f"German ({profile.german_level}) · English ({profile.english_level})"
        if lang == "en"
        else f"Deutsch ({profile.german_level}) · Englisch ({profile.english_level})"
    )

    headings = (
        {
            "experience": "Experience",
            "education": "Education",
            "projects": "Selected Technical Projects",
            "skills": "Skills, Languages & Work Authorization",
        }
        if lang == "en"
        else {
            "experience": "Berufserfahrung",
            "education": "Ausbildung",
            "projects": "Ausgewählte Projekte",
            "skills": "Kenntnisse, Sprachen & Rahmenbedingungen",
        }
    )
    labels = (
        {
            "tech_skills": "Technologies",
            "languages": "Languages",
            "availability": "Availability & Permit",
        }
        if lang == "en"
        else {
            "tech_skills": "Technologien",
            "languages": "Sprachen",
            "availability": "Verfügbarkeit & Aufenthalt",
        }
    )

    payload = {
        "language": lang,
        "doc_title": f"{'CV' if lang == 'en' else 'Lebenslauf'} — {profile.full_name}",
        "full_name": profile.full_name,
        "contact_line": "  |  ".join(contact_parts),
        "headline": headline.strip(),
        "experience": exp_rows,
        "education": edu_rows,
        "projects": proj_rows,
        "skills_line": ", ".join(profile.skills),
        "languages_line": lang_line,
        "availability_line": _format_permit_availability(profile, language=lang),
        "headings": headings,
        "labels": labels,
    }

    pdf_bytes = typst.compile(
        str(LEBENSLAUF_TEMPLATE),
        sys_inputs={"data": json.dumps(payload, ensure_ascii=False)},
        font_paths=[str(FONTS_DIR)],
    )

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_count = len(doc)
        extracted_text = "\n\n".join(page.get_text("text") for page in doc).strip()
    finally:
        doc.close()

    filename = build_cv_filename(profile.full_name, language=lang)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)

    return CompiledPDFResult(
        pdf_bytes=pdf_bytes,
        page_count=page_count,
        is_one_page=(page_count == 1),
        filename=filename,
        plain_text_letter=extracted_text,
    )
