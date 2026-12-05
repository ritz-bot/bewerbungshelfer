"""Unit tests for deterministic JD language/tone detection and hard-blocker scanning."""

from __future__ import annotations

from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.parsing.schemas import CandidateProfile, EducationItem


def _sample_profile(
    *,
    german_level: str = "A2",
    city: str = "Kaiserslautern",
    earliest_start: str = "2027-02-01",
    expected_grad: str = "09/2027",
) -> CandidateProfile:
    return CandidateProfile(
        full_name="Aarav Sharma",
        city=city,
        german_level=german_level,  # type: ignore[arg-type]
        english_level="C1",
        earliest_start_date=earliest_start,
        education=[
            EducationItem(
                id="edu_1",
                degree="M.Sc.",
                field="Computer Science",
                institution="RPTU Kaiserslautern-Landau",
                expected_graduation=expected_grad,
            )
        ],
    )


def test_language_tone_and_photo_detection() -> None:
    de_du = (
        "Wir suchen dich als Werkstudent für unser Team! Deine Aufgaben und dein Profil: "
        "Du bringst Python und SQL Kenntnisse mit. Bitte sende deine Bewerbung ohne Foto."
    )
    assert detect_language(de_du) == "de"
    assert detect_tone(de_du) == "du"
    assert detect_photo_forbidden(de_du) is True

    de_sie = (
        "Wir suchen eine*n Werkstudent*in im Bereich Informatik. Ihre Aufgaben umfassen "
        "Softwareentwicklung. Ihr Profil: Sie verfügen über Erfahrung mit Python."
    )
    assert detect_language(de_sie) == "de"
    assert detect_tone(de_sie) == "sie"
    assert detect_photo_forbidden(de_sie) is False

    en_jd = (
        "We are looking for a Working Student in Machine Learning to join our team. "
        "Your responsibilities and skills include Python, PyTorch, and Docker."
    )
    assert detect_language(en_jd) == "en"
    assert detect_tone(en_jd) == "english_formal"


def test_scan_hard_blockers_catches_c1_pflicht_location_and_short_study() -> None:
    profile = _sample_profile(
        german_level="A2",
        city="Kaiserslautern",
        earliest_start="2027-02-01",
        expected_grad="05/2027",  # Only 3 months left!
    )
    jd = (
        "Werkstudent Data Science am Standort München (Hybrid, 3 Tage vor Ort). "
        "Voraussetzung ist ein Pflichtpraktikum sowie verhandlungssichere Deutschkenntnisse (C1)."
    )
    blockers = scan_hard_blockers(jd, profile)
    codes = {b.code for b in blockers}
    assert "GERMAN_LEVEL_GAP" in codes
    assert "PFLICHTPRAKTIKUM_ONLY" in codes
    assert "LOCATION_MISMATCH" in codes
    assert "SHORT_REMAINING_STUDY" in codes


def test_scan_hard_blockers_clean_when_remote_and_c1_met() -> None:
    profile = _sample_profile(german_level="C1", city="Kaiserslautern", expected_grad="09/2028")
    jd = (
        "Werkstudent Python (100% remote, Büro in Berlin). "
        "Sehr gute Deutschkenntnisse (C1) erwünscht."
    )
    blockers = scan_hard_blockers(jd, profile)
    assert blockers == []
