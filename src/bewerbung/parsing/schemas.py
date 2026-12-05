"""Canonical Pydantic v2 schemas for Bewerbungshelfer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

CEFRLevel = Literal["A1", "A2", "B1", "B2", "C1", "C2", "native"]
RoleType = Literal[
    "werkstudent",
    "praktikum_pflicht",
    "praktikum_freiwillig",
    "hiwi",
    "abschlussarbeit",
    "junior",
    "other",
]
WorkMode = Literal["onsite", "hybrid", "remote", "unknown"]
PostingLanguage = Literal["de", "en", "mixed"]
ToneRegister = Literal["sie", "du", "english_formal", "english_casual"]
ApplicantPermitType = Literal["student_16b", "graduate_20", "eu_eea", "other"]
BlockerSeverity = Literal["hard", "warning"]


class ExperienceItem(BaseModel):
    id: str = Field(..., description="Stable short ID like exp_1 for evidence referencing")
    role: str
    organization: str
    location: str | None = None
    start_date: str = Field(..., description="MM/YYYY or YYYY")
    end_date: str | None = Field(default=None, description="MM/YYYY, YYYY, or 'present'")
    highlights: list[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    id: str = Field(..., description="Stable short ID like proj_1")
    name: str
    tech_stack: list[str] = Field(default_factory=list)
    summary: str
    url: str | None = None


class EducationItem(BaseModel):
    id: str = Field(..., description="Stable short ID like edu_1")
    degree: str
    field: str
    institution: str
    start_date: str | None = None
    expected_graduation: str | None = None
    grade_original: str | None = None
    grade_german: float | None = Field(default=None, ge=1.0, le=5.0)


class CandidateProfile(BaseModel):
    """Single source of truth for all candidate facts (user-verified and cached)."""

    profile_id: str = "user_default"
    full_name: str
    email: str | None = None
    phone: str | None = None
    city: str
    origin_country: str | None = None
    german_level: CEFRLevel
    english_level: CEFRLevel
    permit_type: ApplicantPermitType = "student_16b"
    permit_note: str | None = None
    available_hours_per_week: int | None = Field(default=20, ge=1, le=45)
    earliest_start_date: str | None = None
    education: list[EducationItem] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    weak_spots: list[str] = Field(default_factory=list)
    links: dict[str, str] = Field(default_factory=dict)

    @field_validator("links", mode="before")
    @classmethod
    def _clean_links(cls, value: Any) -> dict[str, str]:
        if not isinstance(value, dict):
            return {}
        return {
            str(k).strip().lower(): str(v).strip()
            for k, v in value.items()
            if v is not None and str(v).strip()
        }


class ContactPerson(BaseModel):
    """Extracted contact info; gender must only be set when explicitly stated in the JD."""

    full_name: str | None = None
    last_name: str | None = None
    titles: list[str] = Field(default_factory=list, description="e.g. ['Prof.', 'Dr.']")
    stated_salutation: Literal["Herr", "Frau", "neutral", "unknown"] = "unknown"


class HardBlocker(BaseModel):
    code: str = Field(
        ...,
        description="Code e.g. GERMAN_C1_REQUIRED, PFLICHTPRAKTIKUM_ONLY, LOCATION_MISMATCH",
    )
    severity: BlockerSeverity = "hard"
    message: str
    evidence_quote: str | None = None


class ParsedJD(BaseModel):
    """Structured Call-1 output: JD extraction + hard-blocker triage."""

    company: str
    role_title: str
    role_type: RoleType = "other"
    contact_person: ContactPerson = Field(default_factory=ContactPerson)
    must_have: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    hours_per_week: str | None = None
    start_date: str | None = None
    location: str | None = None
    work_mode: WorkMode = "unknown"
    language: PostingLanguage = "de"
    tone: ToneRegister = "sie"
    required_german_level: CEFRLevel | None = None
    photo_explicitly_forbidden: bool = False
    hard_blockers: list[HardBlocker] = Field(default_factory=list)
    fit_summary: str = ""


class EvidenceMapping(BaseModel):
    requirement: str
    status: Literal["matched", "partial", "gap"]
    profile_ids: list[str] = Field(default_factory=list)
    evidence_note: str = ""


class FitReport(BaseModel):
    parsed_jd: ParsedJD
    evidence_map: list[EvidenceMapping] = Field(default_factory=list)
    overall_fit: Literal["strong", "moderate", "weak", "blocked"] = "moderate"
    recommended_action: Literal["apply", "apply_with_caveats", "skip"] = "apply_with_caveats"


class LetterPlan(BaseModel):
    selling_points: list[str] = Field(default_factory=list)
    referenced_profile_ids: list[str] = Field(default_factory=list)
    gap_strategy: str = ""
    motivation_hook: str = ""
    target_language: Literal["de", "en"] = "de"
    target_tone: ToneRegister = "sie"


class GateIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"] = "error"
    message: str
    span: tuple[int, int] | None = None


class GateResult(BaseModel):
    passed: bool
    issues: list[GateIssue] = Field(default_factory=list)
    word_count: int = 0
    page_count: int | None = None
    languagetool_errors_per_100w: float | None = None
