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
