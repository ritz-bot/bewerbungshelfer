"""Unit & integration tests for Week-6 v0.2.0 CV audit, bullet tailoring, Typst CV & bundler."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pymupdf

from bewerbung.cli import main as cli_main
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.cv_parser import extract_cv_text, load_structured_profile
from bewerbung.parsing.schemas import CandidateProfile, EducationItem, ParsedJD
from bewerbung.pipeline.critique import (
    audit_lebenslauf_deterministic,
    detect_timeline_gaps,
    run_llm_document_critique,
    tailor_cv_bullets,
)
from bewerbung.render.compiler import compile_anschreiben_pdf, compile_lebenslauf_pdf
from bewerbung.utils.pdf_bundler import bundle_application_pdfs


class _ScriptedClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        del kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._responses.pop(0)))],
            usage=SimpleNamespace(prompt_tokens=90, completion_tokens=70),
        )


def test_deterministic_lebenslauf_audit_catches_gaps_home_fields_and_missing_links() -> None:
    profile = CandidateProfile(
        full_name="Test Applicant",
        city="Kaiserslautern",
        german_level="B1",
        english_level="C1",
        education=[
            EducationItem(
                id="edu_1",
                degree="M.Sc.",
                field="Data Science",
                institution="RPTU",
                start_date="04/2025",
                expected_graduation="03/2027",
                grade_original="3.4/4.0",
                grade_german=None,
            ),
            EducationItem(
                id="edu_2",
                degree="B.S.",
                field="CS",
                institution="Home Uni",
                start_date="09/2019",
                expected_graduation="06/2024",
            ),
        ],
        experience=[],
        projects=[],
        links={},
    )
    raw_cv = (
        "Personal Details: Marital Status: Single | Religion: Hindu | "
        "Father's Name: Rajesh Example | Passport No: Z1234567"
    )
    gaps = detect_timeline_gaps(profile, min_gap_months=4, today=date(2026, 12, 5))
    assert len(gaps) == 1
    assert gaps[0][2] == 9

    report = audit_lebenslauf_deterministic(
        profile, raw_cv_text=raw_cv, photo_forbidden=True, today=date(2026, 12, 5)
    )
    codes = {f.code for f in report.findings}
    assert report.passed is False
    assert {
        "CV_RELIGION_OR_CASTE",
        "CV_MARITAL_STATUS",
        "CV_PARENTS_NAME",
        "CV_GOVERNMENT_ID",
        "CV_TIMELINE_GAP",
        "CV_MISSING_GITHUB",
        "CV_UNCONVERTED_GRADE",
        "CV_PHOTO_FORBIDDEN",
        "CV_NO_EXPERIENCE_OR_PROJECTS",
    } <= codes


def test_tailor_cv_bullets_blocks_hallucinated_skills_and_keeps_truthful_rewrites() -> None:
    profile = load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))
    payload = json.dumps(
        {
            "items": [
                {
                    "item_id": "exp_1",
                    "tailored_bullets": [
                        "Engineered FastAPI REST APIs handling 12k requests/min in Python.",
                        "Migrated legacy SAP ABAP and Rust services cutting latency by 75%.",
                    ],
                },
                {
                    "item_id": "proj_1",
                    "tailored_bullets": [
                        "Built local FAISS + FastAPI PDF Q&A assistant over 400+ slides in Docker.",
                    ],
                },
            ]
        }
    )
    client = LLMClient(LLMConfig(model="qwen3.5:9b"), client=_ScriptedClient([payload]))  # type: ignore[arg-type]
    results, _ = tailor_cv_bullets(
        profile=profile,
        jd_text="Werkstudent Python FastAPI & Docker",
        llm_client=client,
        language="en",
    )
    by_id = {r.item_id: r for r in results}
    assert len(by_id["exp_1"].rejected_for_grounding) == 1
    assert "SAP ABAP" in by_id["exp_1"].rejected_for_grounding[0]
    # Reverted second bullet safely to original truthful profile bullet
    assert "32%" in by_id["exp_1"].tailored_bullets[1]
    assert by_id["proj_1"].rejected_for_grounding == []


def test_run_llm_document_critique_uses_frozen_prompt() -> None:
    critique_json = json.dumps(
        {
            "summary": "Solid draft with 1 cliché.",
            "issues": [
                {
                    "severity": "high",
                    "category": "cliche",
                    "quote": "Hiermit bewerbe ich mich",
                    "explanation": "Avoid generic German cliché opener.",
                    "suggested_fix": "Start with concrete role-specific engineering evidence.",
                }
            ],
            "revised_excerpt": "die Entwicklung stabiler Python-APIs...",
        }
    )
    client = LLMClient(LLMConfig(model="qwen3.5:9b"), client=_ScriptedClient([critique_json]))  # type: ignore[arg-type]
    rep, _ = run_llm_document_critique(
        doc_type="Anschreiben",
        draft_text="Hiermit bewerbe ich mich...",
        llm_client=client,
    )
    assert rep.issues[0].category == "cliche"


def test_compile_lebenslauf_pdf_ats_reading_order_and_pdf_bundler(tmp_path: Path) -> None:
    profile = load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))

    # Compile German & English single-column ATS Typst CVs
    cv_de = compile_lebenslauf_pdf(
        profile=profile,
        language="de",
        headline="M.Sc. Informatik · Python, FastAPI, PostgreSQL & Docker",
        out_path=tmp_path / "cv_de.pdf",
    )
    assert cv_de.page_count == 1
    assert cv_de.filename == "Lebenslauf_Aarav_Sharma.pdf"
    ext = extract_cv_text(tmp_path / "cv_de.pdf")
    assert ext.ats_ok is True
    assert ext.page_count == 1
    # Verify deterministic top-to-bottom single-column reading order
    txt = ext.raw_text
    assert (
        txt.index("BERUFSERFAHRUNG")
        < txt.index("AUSBILDUNG")
        < txt.index("AUSGEWÄHLTE PROJEKTE")
        < txt.index("KENNTNISSE")
    )

    cv_en = compile_lebenslauf_pdf(profile=profile, language="en")
    assert cv_en.page_count == 1
    assert cv_en.filename == "CV_Aarav_Sharma.pdf"
    assert "EXPERIENCE" in cv_en.plain_text_letter

    # Compile a matching Anschreiben and test BOTH bundler modes (merged + separate ZIP)
    jd = ParsedJD(company="PfalzData GmbH", role_title="Werkstudent AI", location="Kaiserslautern")
    letter_pdf = compile_anschreiben_pdf(
        profile=profile,
        parsed_jd=jd,
        letter_body="die Entwicklung stabiler Backend-Services passt ideal zu meinem Profil.",
    )

    merged = bundle_application_pdfs(
        documents=[
            (letter_pdf.filename, letter_pdf.pdf_bytes),
            (cv_de.filename, cv_de.pdf_bytes),
        ],
        full_name=profile.full_name,
        mode="merged",
        role_title=jd.role_title,
        language="de",
        out_path=tmp_path / "mappe.pdf",
    )
    assert merged.page_count == 2
    assert merged.within_size_limit is True
    assert merged.size_mb < 5.0
    assert merged.filename.startswith("Bewerbungsmappe_")
    doc = pymupdf.open(stream=merged.payload_bytes, filetype="pdf")
    try:
        assert len(doc) == 2
        assert "Bewerbung als Werkstudent AI" in doc[0].get_text("text")
        assert "BERUFSERFAHRUNG" in doc[1].get_text("text")
    finally:
        doc.close()

    separate = bundle_application_pdfs(
        documents=[
            (letter_pdf.filename, letter_pdf.pdf_bytes),
            (cv_de.filename, cv_de.pdf_bytes),
        ],
        full_name=profile.full_name,
        mode="separate",
        role_title=jd.role_title,
        language="de",
    )
    assert separate.mime_type == "application/zip"
    assert separate.page_count == 2
    with zipfile.ZipFile(io.BytesIO(separate.payload_bytes), "r") as zf:
        assert set(zf.namelist()) == {letter_pdf.filename, cv_de.filename}

    # CLI `cv` subcommand smoke test
    rc = cli_main(["cv", "--cv", "eval/bakeoff/starter_personas.yaml", "--out", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "Lebenslauf_Aarav_Sharma.pdf").exists()
