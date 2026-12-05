"""Pure, testable UI helpers for the Bewerbungshelfer Streamlit Studio."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf

from bewerbung.checks.entity_grounding import GroundingReport
from bewerbung.parsing.schemas import CandidateProfile, FitReport, GateIssue

SAMPLE_DE_JD = """\
Werkstudent Machine Learning & Backend Engineering (m/w/d)
Unternehmen: PfalzData Systems GmbH
Standort: Kaiserslautern (Hybrid, 2 Tage vor Ort)
Ansprechpartnerin: Frau Prof. Dr. Anna Schmidt

Ihre Aufgaben:
- Entwicklung und Wartung von Python-Backend-Services (FastAPI) für lokale KI-Assistenten
- Aufbau und Optimierung von PostgreSQL-Datenbanken und Docker-Container-Workflows
- Mitarbeit bei der Evaluation von Sprachmodellen und RAG-Pipelines

Ihr Profil:
- Eingeschriebener Masterstudent (m/w/d) in Informatik, Data Science oder KI
- Sehr gute Programmierkenntnisse in Python, REST-APIs (FastAPI) und SQL
- Praktische Erfahrung mit Docker und Git; Kubernetes von Vorteil
- Gute Englischkenntnisse (C1); Deutschkenntnisse ab A2/B1 willkommen

Rahmenbedingungen:
- 16–20 Stunden pro Woche während der Vorlesungszeit, ab Februar 2027
- Bitte bewerben Sie sich ohne Foto.
"""

SAMPLE_FLAWED_LETTER = """\
Sehr geehrte Frau Prof. Dr. Schmidt,

Ich bewerbe mich um die Stelle. Hiermit bewerbe ich mich auf Ihre Ausschreibung als Werkstudent.
Mit großem Interesse habe ich gelesen, dass ich bei ihnen im Team arbeiten darf.
Ich bin ein leidenschaftlicher Entwickler und habe 32% schnellere Abfragen gebaut.
Mit meiner Aufenthaltserlaubnis darf ich 120 ganze / 240 halbe Tage im Jahr arbeiten.

Mit freundlichen Grüßen,
Max Mustermann
"""


def render_pdf_preview_png(pdf_bytes: bytes, *, dpi: int = 150) -> bytes:
    """Render page 1 of a compiled DIN 5008 PDF to crisp PNG bytes for live UI preview."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(doc) == 0:
            return b""
        return bytes(doc[0].get_pixmap(dpi=dpi).tobytes("png"))
    finally:
        doc.close()


def highlight_grounding_html(text: str, report: GroundingReport) -> str:
    """Render HTML-safe letter text with red highlights on flagged partial-grounding claims."""
    escaped = html.escape(text)
    if not report.unsupported_claims:
        return escaped.replace("\n", "<br>")

    terms = sorted(
        {c.claim.strip() for c in report.unsupported_claims if c.claim.strip()},
        key=len,
        reverse=True,
    )
    if not terms:
        return escaped.replace("\n", "<br>")

    pattern = re.compile(
        "|".join(re.escape(html.escape(t)) for t in terms),
        flags=re.IGNORECASE,
    )

    def _wrap(match: re.Match[str]) -> str:
        val = match.group(0)
        return (
            '<mark style="background-color:#FEE2E2;color:#991B1B;'
            'padding:1px 5px;border-radius:4px;font-weight:600;'
            'border-bottom:2px solid #EF4444;">'
            f"{val}</mark>"
        )

    return pattern.sub(_wrap, escaped).replace("\n", "<br>")


def highlight_linter_html(text: str, issues: list[GateIssue]) -> str:
    """Highlight exact character-span linter issues inline with XSS-safe HTML marks."""
    spans: list[tuple[int, int, str, str]] = []
    text_len = len(text)
    for issue in issues:
        if issue.span is None:
            continue
        start, end = issue.span
        if 0 <= start < end <= text_len:
            spans.append((start, end, issue.severity, f"[{issue.code}] {issue.message}"))

    if not spans:
        return html.escape(text).replace("\n", "<br>")

    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out: list[str] = []
    cursor = 0
    for start, end, severity, title in spans:
        if start < cursor:
            continue
        out.append(html.escape(text[cursor:start]))
        snippet = html.escape(text[start:end])
        safe_title = html.escape(title, quote=True)
        if severity == "error":
            style = (
                "background-color:#FEE2E2;color:#991B1B;padding:1px 4px;"
                "border-radius:4px;border-bottom:2px solid #DC2626;font-weight:600;"
            )
        else:
            style = (
                "background-color:#FEF3C7;color:#92400E;padding:1px 4px;"
                "border-radius:4px;border-bottom:2px solid #D97706;font-weight:600;"
            )
        out.append(f'<mark title="{safe_title}" style="{style}">{snippet}</mark>')
        cursor = end

    out.append(html.escape(text[cursor:]))
    return "".join(out).replace("\n", "<br>")


def compute_match_summary(fit_report: FitReport) -> dict[str, int]:
    """Count matched / partial / gap requirements for visual summary metrics."""
    counts = {"matched": 0, "partial": 0, "gap": 0, "total": len(fit_report.evidence_map)}
    for ev in fit_report.evidence_map:
        if ev.status in counts:
            counts[ev.status] += 1
    return counts


def build_presend_checklist(
    fit_report: FitReport,
    profile: CandidateProfile,
    *,
    page_count: int,
    has_grounding_flags: bool,
) -> list[tuple[bool, str]]:
    """Build an actionable pre-send verification checklist for German tech applications."""
    jd = fit_report.parsed_jd
    items: list[tuple[bool, str]] = [
        (
            page_count == 1,
            f"DIN 5008 Anschreiben compiles to strictly 1 A4 page (currently {page_count} page).",
        ),
        (
            not has_grounding_flags,
            "Verify every skill, project attribution, metric, and CEFR level against your real CV.",
        ),
    ]
    if jd.photo_explicitly_forbidden:
        items.append(
            (
                True,
                "Posting explicitly forbids a photo ('ohne Foto' / anonymized) — "
                "ensure your CV PDF has NO photo attached.",
            )
        )
    else:
        items.append(
            (
                True,
                "Photo is optional in Germany (AGG); include only if recent and professional.",
            )
        )

    if profile.permit_type == "student_16b":
        items.append(
            (
                True,
                "Attach current Immatrikulationsbescheinigung + Notenspiegel; confirm § 16b "
                "conditions (140 full / 280 half days or 20 h/week; not legal advice).",
            )
        )
    elif profile.permit_type == "graduate_20":
        items.append(
            (
                True,
                "Attach degree certificate + Anabin/ZAB note if applicable; confirm § 20 "
                "permit dates with Ausländerbehörde (not legal advice).",
            )
        )

    if jd.role_type == "praktikum_pflicht":
        items.append(
            (
                True,
                "Attach official university Pflichtpraktikum confirmation (Prüfungsordnung).",
            )
        )
    return items


def load_starter_persona_choices(
    path: Path = Path("eval/bakeoff/starter_personas.yaml"),
) -> dict[str, CandidateProfile]:
    """Load built-in demo personas so first-time users can test immediately without uploading."""
    import yaml

    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    out: dict[str, CandidateProfile] = {}
    for item in raw:
        p = CandidateProfile.model_validate(item)
        label = f"{p.full_name} ({p.city}, DE={p.german_level}, {p.permit_type})"
        out[label] = p
    return out
