"""Deterministic JD pre-scanner: language, Du/Sie register, photo ban, and hard blockers."""

from __future__ import annotations

import re
from datetime import date

from bewerbung.parsing.schemas import (
    CandidateProfile,
    CEFRLevel,
    HardBlocker,
    PostingLanguage,
    ToneRegister,
)

CEFR_RANK: dict[CEFRLevel, int] = {
    "A1": 1,
    "A2": 2,
    "B1": 3,
    "B2": 4,
    "C1": 5,
    "C2": 6,
    "native": 7,
}

_DE_STOPWORDS = {
    "und",
    "der",
    "die",
    "das",
    "für",
    "mit",
    "wir",
    "suchen",
    "deine",
    "ihre",
    "aufgaben",
    "profil",
    "studium",
    "werkstudent",
    "praktikum",
    "kenntnisse",
    "bereich",
    "sowie",
}
_EN_STOPWORDS = {
    "and",
    "the",
    "for",
    "with",
    "we",
    "are",
    "looking",
    "your",
    "responsibilities",
    "requirements",
    "experience",
    "working",
    "student",
    "skills",
    "team",
    "about",
    "join",
}

_DU_MARKERS_RE = re.compile(
    r"\b(?:du\s+bist|du\s+hast|du\s+bringst|deine\s+aufgaben|dein\s+profil|bewirb\s+dich|"
    r"freuen\s+uns\s+auf\s+dich|bei\s+uns\s+erwartet\s+dich|dein\s+studium)\b",
    flags=re.IGNORECASE,
)
_SIE_MARKERS_RE = re.compile(
    r"\b(?:Ihre\s+Aufgaben|Ihr\s+Profil|Sie\s+bringen|Sie\s+verfügen|Wir\s+bieten\s+Ihnen|"
    r"bewerben\s+Sie\s+sich|Ihre\s+Bewerbung)\b"
)
_PHOTO_FORBIDDEN_RE = re.compile(
    r"\b(?:ohne\s+(?:bewerbungs)?foto|bitte\s+kein\s+foto|anonymisierte[rn]?\s+bewerbung|"
    r"do\s+not\s+include\s+a\s+photo|no\s+photo|without\s+(?:a\s+)?(?:application\s+)?photo)\b",
    flags=re.IGNORECASE,
)
_GERMAN_C1_RE = re.compile(
    r"(?:(?:verhandlungssichere[ns]?|muttersprachliche[ns]?|sehr\s+gute|fließende|fliessende|"
    r"fluent|business[- ]fluent)\s+(?:deutschkenntnisse|deutsch|german)|"
    r"(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\b"
    r"(?:c1|c2|verhandlungssicher|muttersprachlich|fließend|fluent)\b)",
    flags=re.IGNORECASE,
)
_GERMAN_B2_RE = re.compile(
    r"(?:gute\s+deutschkenntnisse|"
    r"(?:deutschkenntnisse|deutsch|german)(?:(?!englisch|english)[^.,;\n]){0,25}\bb2\b)",
    flags=re.IGNORECASE,
)
_PFLICHT_ONLY_RE = re.compile(
    r"(?:(?:ausschließlich|nur|zwingend|voraussetzung)[^.\n]{0,40}pflichtpraktikum|"
    r"pflichtpraktikum[^.\n]{0,40}(?:zwingend|vorausgesetzt|erforderlich|nachweis))",
    flags=re.IGNORECASE,
)
_REMOTE_OK_RE = re.compile(
    r"\b(?:100\s*%\s*remote|fully\s+remote|full[- ]remote|"
    r"komplett\s+remote|deutschlandweit\s+remote)\b",
    flags=re.IGNORECASE,
)
_MAJOR_CITIES = (
    "Berlin",
    "München",
    "Munich",
    "Hamburg",
    "Frankfurt",
    "Stuttgart",
    "Köln",
    "Cologne",
    "Düsseldorf",
    "Karlsruhe",
    "Mannheim",
    "Kaiserslautern",
    "Nürnberg",
    "Dresden",
    "Leipzig",
    "Aachen",
    "Bonn",
    "Hannover",
)


def detect_language(jd_text: str) -> PostingLanguage:
    tokens = re.findall(r"[a-zA-ZäöüÄÖÜß]+", jd_text.lower())
    de_hits = sum(1 for t in tokens if t in _DE_STOPWORDS)
    en_hits = sum(1 for t in tokens if t in _EN_STOPWORDS)
    total = de_hits + en_hits
    if total == 0:
        return "de"
    de_ratio = de_hits / total
    if de_ratio >= 0.65:
        return "de"
    if de_ratio <= 0.35:
        return "en"
    return "mixed"


def detect_tone(jd_text: str, language: PostingLanguage | None = None) -> ToneRegister:
    lang = language or detect_language(jd_text)
    if lang == "en":
        return "english_formal"
    du_count = len(_DU_MARKERS_RE.findall(jd_text))
    sie_count = len(_SIE_MARKERS_RE.findall(jd_text))
    if du_count > 0 and du_count >= sie_count:
        return "du"
    return "sie"


def detect_photo_forbidden(jd_text: str) -> bool:
    return bool(_PHOTO_FORBIDDEN_RE.search(jd_text))


def _parse_ym(val: str | None) -> date | None:
    if not val:
        return None
    m_mm_yyyy = re.match(r"^\s*(\d{1,2})/(\d{4})\s*$", val)
    if m_mm_yyyy:
        return date(int(m_mm_yyyy.group(2)), int(m_mm_yyyy.group(1)), 1)
    m_iso = re.match(r"^\s*(\d{4})-(\d{2})(?:-\d{2})?\s*$", val)
    if m_iso:
        return date(int(m_iso.group(1)), int(m_iso.group(2)), 1)
    return None


def scan_hard_blockers(jd_text: str, profile: CandidateProfile) -> list[HardBlocker]:
    """Deterministically detect obvious German-hiring disqualifiers before Call 1 / Call 2."""
    blockers: list[HardBlocker] = []
    cand_rank = CEFR_RANK[profile.german_level]

    # 1. Hidden German language requirement
    m_c1 = _GERMAN_C1_RE.search(jd_text)
    if m_c1 and cand_rank < CEFR_RANK["C1"]:
        blockers.append(
            HardBlocker(
                code="GERMAN_LEVEL_GAP",
                severity="hard",
                message=(
                    f"Posting requires fluent/C1 German, but your verified profile is "
                    f"{profile.german_level}."
                ),
                evidence_quote=m_c1.group(0).strip(),
            )
        )
    else:
        m_b2 = _GERMAN_B2_RE.search(jd_text)
        if m_b2 and cand_rank < CEFR_RANK["B2"]:
            blockers.append(
                HardBlocker(
                    code="GERMAN_LEVEL_GAP",
                    severity="warning",
                    message=(
                        f"Posting asks for good/B2 German, while your profile is "
                        f"{profile.german_level}."
                    ),
                    evidence_quote=m_b2.group(0).strip(),
                )
            )

    # 2. Mandatory Pflichtpraktikum-only listing
    m_pflicht = _PFLICHT_ONLY_RE.search(jd_text)
    if m_pflicht:
        blockers.append(
            HardBlocker(
                code="PFLICHTPRAKTIKUM_ONLY",
                severity="hard",
                message=(
                    "Posting explicitly requires a mandatory internship (Pflichtpraktikum). "
                    "Verify your Prüfungsordnung requires one before applying."
                ),
                evidence_quote=m_pflicht.group(0).strip(),
            )
        )

    # 3. City / relocation mismatch (non-remote postings in a different city)
    if not _REMOTE_OK_RE.search(jd_text):
        cand_city_norm = profile.city.strip().lower()
        found_cities = [
            city
            for city in _MAJOR_CITIES
            if re.search(rf"\b{re.escape(city)}\b", jd_text, flags=re.IGNORECASE)
        ]
        same_city = any(
            c.lower() in cand_city_norm or cand_city_norm in c.lower() for c in found_cities
        )
        if found_cities and not same_city:
            blockers.append(
                HardBlocker(
                    code="LOCATION_MISMATCH",
                    severity="warning",
                    message=(
                        f"Posting mentions {', '.join(found_cities[:2])} without 100% remote, "
                        f"while your profile city is {profile.city}. "
                        "State relocation/commuting clearly."
                    ),
                    evidence_quote=found_cities[0],
                )
            )

    # 4. Short remaining study duration (< 6 months for student roles)
    if re.search(r"\b(?:werkstudent|working\s+student)\b", jd_text, flags=re.I):
        start = _parse_ym(profile.earliest_start_date)
        parsed_grads = (_parse_ym(edu.expected_graduation) for edu in profile.education)
        grad_dates = [d for d in parsed_grads if d is not None]
        if start and grad_dates:
            latest_grad = max(grad_dates)
            months_left = (latest_grad.year - start.year) * 12 + (latest_grad.month - start.month)
            if 0 <= months_left < 6:
                blockers.append(
                    HardBlocker(
                        code="SHORT_REMAINING_STUDY",
                        severity="warning",
                        message=(
                            f"Only ~{months_left} months between earliest start and expected "
                            "graduation; many Werkstudent teams require ≥ 6–12 months."
                        ),
                    )
                )

    return blockers
