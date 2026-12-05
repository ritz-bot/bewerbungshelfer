"""Call 1: Deterministic JD pre-scan + structured JSON parsing + requirement->evidence matching."""

from __future__ import annotations

import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from bewerbung.checks.blockers import (
    CEFR_RANK,
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.llm.client import LLMClient, LLMResponse
from bewerbung.parsing.schemas import (
    CandidateProfile,
    EvidenceMapping,
    FitReport,
    HardBlocker,
    ParsedJD,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_WORD_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9+#.-]{2,}")
_STOP = {
    "und",
    "oder",
    "mit",
    "für",
    "von",
    "der",
    "die",
    "das",
    "ein",
    "eine",
    "im",
    "in",
    "auf",
    "the",
    "and",
    "with",
    "for",
    "experience",
    "knowledge",
    "good",
    "strong",
    "kenntnisse",
    "erfahrung",
    "gute",
    "sehr",
    "bereich",
}


def _match_requirement_to_profile(req: str, profile: CandidateProfile) -> EvidenceMapping:
    """Deterministic keyword-overlap pre-matcher linking JD requirements to profile item IDs."""
    req_tokens = {t.lower() for t in _WORD_RE.findall(req) if t.lower() not in _STOP}
    if not req_tokens:
        return EvidenceMapping(requirement=req, status="gap", evidence_note="Needs review")

    matched_ids: list[str] = []
    hits: set[str] = set()

    # Check flat skill list
    skill_lower = {s.lower(): s for s in profile.skills}
    for tok in req_tokens:
        if tok in skill_lower:
            hits.add(skill_lower[tok])

    # Check experience, projects, education
    for exp in profile.experience:
        blob = " ".join([exp.role, exp.organization, *exp.highlights]).lower()
        overlap = {t for t in req_tokens if t in blob}
        if overlap:
            matched_ids.append(exp.id)
            hits.update(overlap)

    for proj in profile.projects:
        blob = " ".join([proj.name, proj.summary, *proj.tech_stack]).lower()
        overlap = {t for t in req_tokens if t in blob}
        if overlap:
            matched_ids.append(proj.id)
            hits.update(overlap)

    for edu in profile.education:
        blob = " ".join([edu.degree, edu.field, edu.institution]).lower()
        overlap = {t for t in req_tokens if t in blob}
        if overlap:
            matched_ids.append(edu.id)
            hits.update(overlap)

    if len(hits) >= 2 or (hits and matched_ids):
        status = "matched"
    elif hits:
        status = "partial"
    else:
        status = "gap"

    note = f"Matched: {', '.join(sorted(hits)[:5])}" if hits else "No direct match in profile"
    return EvidenceMapping(
        requirement=req,
        status=status,  # type: ignore[arg-type]
        profile_ids=matched_ids,
        evidence_note=note,
    )


_NON_BLOCKER_MSG_RE = re.compile(
    r"\b(?:no\s+blocker|no\s+gap|no\s+mismatch|meets\s+the\s+minimum|kein\s+blocker)\b",
    flags=re.IGNORECASE,
)


def _merge_blockers(
    det_blockers: list[HardBlocker],
    llm_blockers: list[HardBlocker],
    *,
    parsed_jd: ParsedJD | None = None,
    profile: CandidateProfile | None = None,
) -> list[HardBlocker]:
    merged: list[HardBlocker] = list(det_blockers)
    seen_codes = {b.code.upper() for b in det_blockers}
    for blocker in llm_blockers:
        code = blocker.code.upper()
        if code in seen_codes:
            continue
        if _NON_BLOCKER_MSG_RE.search(blocker.message):
            continue
        if (
            code == "GERMAN_LEVEL_GAP"
            and parsed_jd is not None
            and profile is not None
            and parsed_jd.required_german_level is not None
            and CEFR_RANK.get(profile.german_level, 0)
            >= CEFR_RANK.get(parsed_jd.required_german_level, 0)
        ):
            continue
        merged.append(blocker)
        seen_codes.add(code)
    return merged


def run_triage(
    jd_text: str,
    profile: CandidateProfile,
    llm_client: LLMClient,
) -> tuple[FitReport, LLMResponse]:
    """Call 1: Deterministic pre-scan + LLM ParsedJD JSON + merged FitReport."""
    det_lang = detect_language(jd_text)
    det_tone = detect_tone(jd_text, det_lang)
    det_photo_forbid = detect_photo_forbidden(jd_text)
    det_blockers = scan_hard_blockers(jd_text, profile)

    hints = (
        f"detected_language={det_lang}, detected_tone={det_tone}, "
        f"photo_forbidden={det_photo_forbid}, "
        f"deterministic_blockers={[b.code for b in det_blockers]}"
    )

    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("triage.jinja")
    prompt = template.render(
        schema_json=json.dumps(ParsedJD.model_json_schema(), ensure_ascii=False),
        profile=profile,
        pre_scan_hints=hints,
        jd_text=jd_text[:5000],
    )

    parsed_jd, resp, _ = llm_client.complete_json(
        [
            {
                "role": "system",
                "content": "Parse the German/English tech job posting into strict ParsedJD JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        ParsedJD,
        temperature=0.0,
        max_tokens=1500,
        retries=1,
    )

    # Enforce deterministic overrides where code is more reliable than LLM
    parsed_jd.language = det_lang
    parsed_jd.tone = det_tone
    if det_photo_forbid:
        parsed_jd.photo_explicitly_forbidden = True
    parsed_jd.hard_blockers = _merge_blockers(
        det_blockers, parsed_jd.hard_blockers, parsed_jd=parsed_jd, profile=profile
    )

    # Build deterministic requirement -> evidence map
    all_reqs = [*parsed_jd.must_have, *parsed_jd.nice_to_have[:3]]
    evidence_map = [_match_requirement_to_profile(req, profile) for req in all_reqs]

    has_hard_blocker = any(b.severity == "hard" for b in parsed_jd.hard_blockers)
    matched_count = sum(1 for e in evidence_map if e.status == "matched")
    if has_hard_blocker:
        overall_fit = "blocked"
        action = "skip"
    elif evidence_map and (matched_count / len(evidence_map)) >= 0.6:
        overall_fit = "strong"
        action = "apply"
    elif matched_count >= 1:
        overall_fit = "moderate"
        action = "apply_with_caveats"
    else:
        overall_fit = "weak"
        action = "apply_with_caveats"

    report = FitReport(
        parsed_jd=parsed_jd,
        evidence_map=evidence_map,
        overall_fit=overall_fit,  # type: ignore[arg-type]
        recommended_action=action,  # type: ignore[arg-type]
    )
    return report, resp
