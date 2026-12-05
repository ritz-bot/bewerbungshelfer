"""Modified Bavarian Formula (Modifizierte Bayerische Formel) grade converter.

IMPORTANT: `n_min` (minimum passing grade) varies across universities even within the same
country (e.g., Indian 10-point CGPA passing thresholds can be 4.0, 5.0, or 6.0). Callers MUST
pass the explicit `n_min` from the applicant's transcript; presets are non-binding suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GradePreset:
    preset_id: str
    label: str
    n_max: float
    n_min_suggestion: float
    note: str


GRADE_PRESETS: tuple[GradePreset, ...] = (
    GradePreset(
        preset_id="india_cgpa_10",
        label="India — 10-point CGPA (verify N_min: 4.0 / 5.0 / 6.0!)",
        n_max=10.0,
        n_min_suggestion=5.0,
        note=(
            "Check your transcript legend: Indian universities vary between "
            "4.0, 5.0, and 6.0 minimum passing CGPA."
        ),
    ),
    GradePreset(
        preset_id="pakistan_gpa_4",
        label="Pakistan / US — 4.0 GPA scale",
        n_max=4.0,
        n_min_suggestion=2.0,
        note="Most Bachelor's programs require 2.0/4.0 to pass; verify on your transcript.",
    ),
    GradePreset(
        preset_id="nigeria_cgpa_5",
        label="Nigeria — 5.0 CGPA scale",
        n_max=5.0,
        n_min_suggestion=1.0,
        note="Verify whether your institution uses 1.0 or 1.5 as minimum passing CGPA.",
    ),
    GradePreset(
        preset_id="china_100",
        label="China / Percentage — 100-point scale",
        n_max=100.0,
        n_min_suggestion=60.0,
        note="Standard Chinese passing threshold is 60/100; confirm on official grading legend.",
    ),
    GradePreset(
        preset_id="percentage_40",
        label="Percentage (40% passing, e.g. several Indian/Commonwealth unis)",
        n_max=100.0,
        n_min_suggestion=40.0,
        note="Confirm whether 40% or 50% is listed as the minimum passing mark.",
    ),
)

DISCLAIMER = (
    "Informational estimate using the Modified Bavarian Formula. Official conversions are "
    "performed by uni-assist or the German university; verify recognition via Anabin."
)


@dataclass(frozen=True, slots=True)
class GradeConversionResult:
    original_grade: float
    n_max: float
    n_min: float
    german_grade: float
    german_formatted: str
    classification_de: str
    disclaimer: str = DISCLAIMER


def classify_german_grade(grade: float) -> str:
    if grade <= 1.5:
        return "sehr gut"
    if grade <= 2.5:
        return "gut"
    if grade <= 3.5:
        return "befriedigend"
    return "ausreichend"


def convert_bavarian_grade(
    grade: float,
    *,
    n_max: float,
    n_min: float,
) -> GradeConversionResult:
    """Convert a foreign grade to the German 1.0–4.0 scale via the Modified Bavarian Formula."""
    if n_max <= n_min:
        raise ValueError(f"n_max ({n_max}) must be strictly greater than n_min ({n_min}).")
    if grade > n_max:
        raise ValueError(f"grade ({grade}) cannot exceed n_max ({n_max}).")
    if grade < n_min:
        raise ValueError(
            f"grade ({grade}) is below minimum passing threshold n_min ({n_min})."
        )

    raw = 1.0 + 3.0 * (n_max - grade) / (n_max - n_min)
    clamped = max(1.0, min(4.0, raw))
    rounded = round(clamped, 1)
    german_formatted = f"{rounded:.1f}".replace(".", ",")
    return GradeConversionResult(
        original_grade=grade,
        n_max=n_max,
        n_min=n_min,
        german_grade=rounded,
        german_formatted=german_formatted,
        classification_de=classify_german_grade(rounded),
    )
