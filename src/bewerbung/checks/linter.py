"""Zero-dependency deterministic German formal norms, cliché, leak, and outdated-law linter."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from bewerbung.parsing.schemas import GateIssue, GateResult, ToneRegister

DEFAULT_RULES_PATH = Path("config/rules.yaml")

_XML_OR_META_RE = re.compile(
    r"(?:<(?:plan|letter|think|/?plan|/?letter|/?think)\b[^>]*>|"
    r"^\s*(?:here is (?:your|the) (?:cover letter|anschreiben)|"
    r"sure,|hier ist (?:ihr|dein) anschreiben))",
    flags=re.IGNORECASE | re.MULTILINE,
)
_MARKDOWN_BOLD_RE = re.compile(r"\*\*[^*\n]{2,80}\*\*")
_CLOSING_COMMA_RE = re.compile(
    r"(?:Mit\s+freundlichen\s+Grüßen|Viele\s+Grüße|Freundliche\s+Grüße)\s*,",
    flags=re.IGNORECASE,
)
_WRONG_PROF_SALUTATION_RE = re.compile(
    r"Sehr\s+geehrte[r]?\s+(?:Frau|Herr)\s+Prof\.\s*(?:Dr\.\s*)?",
    flags=re.IGNORECASE,
)
# Scoped patterns catching lowercase formal pronouns while matching capitalized German nouns.
_LOWERCASE_FORMAL_PRONOUN_RE = re.compile(
    r"\b(?:"
    r"(?i:bei|mit|von|zu|für|an|über)\s+ihnen|"
    r"(?i:in|bei|zu|mit|an)\s+ihrem\s+(?i:team|unternehmen|hause|standort|bereich|institut)|"
    r"(?i:für|über|durch|auf)\s+ihre\s+"
    r"(?i:ausschreibung|stelle|stellenanzeige|anzeige|rückmeldung|einladung|unterstützung|antwort)|"
    r"ihr\s+(?i:team|unternehmen|institut|lehrstuhl|produkt)|"
    r"ihrer\s+(?i:ausschreibung|stelle|stellenanzeige|arbeitsgruppe|abteilung|firma)"
    r")\b"
)
_DU_PRONOUN_RE = re.compile(r"\b(?:dir|dich|dein|deine|deinem|deinen|deiner)\b", flags=re.I)
_SIE_MIX_IN_DU_RE = re.compile(r"\b(?:Ihnen|Ihrem|Ihren|Ihrer|Sehr geehrte)\b")
_NON_NOUN_OPENER_UPPER_RE = re.compile(
    r"^(Ich|Mit|Als|Durch|In|Im|Für|Bei|Während|Gerne|Nach|Vor|"
    r"Da|Weil|Auf|Über|Bereits|Aktuell|Derzeit|Die|Der|Das|Seit|Zum|Zur)\b"
)
_PERCENT_NO_SPACE_RE = re.compile(r"\b(\d+(?:,\d+)?)%")


def normalize_german_body_typography(
    body: str,
    *,
    language: str,
    tone: ToneRegister,
) -> str:
    """Apply lossless DIN 5008 micro-fixes so Call 3 is never wasted on trivial typography.

    - Lowercases known German non-noun opening words after the salutation comma (`Als` -> `als`).
    - Inserts DIN 5008 non-breaking/standard space before `%` (`32%` -> `32 %`).
    """
    cleaned = body.strip()
    if language != "de" or tone not in {"sie", "du"} or not cleaned:
        return cleaned

    m_upper = _NON_NOUN_OPENER_UPPER_RE.match(cleaned)
    if m_upper:
        word = m_upper.group(1)
        cleaned = word.lower() + cleaned[len(word) :]

    cleaned = _PERCENT_NO_SPACE_RE.sub(r"\1 %", cleaned)
    return cleaned
_SALUTATION_LINE_RE = re.compile(
    r"^(?:Sehr\s+geehrte[^\n]*,|Guten\s+Tag[^\n]*,|Hallo[^\n]*,)\s*\n+",
    flags=re.MULTILINE,
)
_GERMAN_LEAK_IN_EN_RE = re.compile(
    r"(?:Über\s+eine\s+Einladung|Mit\s+freundlichen\s+Grüßen|"
    r"Sehr\s+geehrte|persönlichen\s+Gespräch|freue\s+ich\s+mich|"
    r"Hiermit\s+bewerbe\s+ich\s+mich)",
    flags=re.IGNORECASE,
)


@lru_cache(maxsize=4)
def load_rules(rules_path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    return yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}


def _extract_first_body_line(text: str, *, is_body_only: bool) -> str:
    if not is_body_only:
        match = _SALUTATION_LINE_RE.search(text)
        if match:
            remainder = text[match.end() :].lstrip()
            return remainder.splitlines()[0].strip() if remainder else ""
    stripped = text.strip()
    return stripped.splitlines()[0].strip() if stripped else ""


def lint_letter(
    text: str,
    *,
    language: str = "de",
    tone: ToneRegister = "sie",
    is_body_only: bool = False,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> GateResult:
    """Run all deterministic German/English formal-application checks on a letter."""
    rules = load_rules(rules_path)
    norms = rules.get("anschreiben_norms") or {}
    legal = rules.get("legal_rules") or {}

    issues: list[GateIssue] = []
    words = [w for w in text.split() if w.strip()]
    word_count = len(words)

    # 1. XML tags / meta-text / placeholder / markdown leak guard
    for m in _XML_OR_META_RE.finditer(text):
        issues.append(
            GateIssue(
                code="XML_OR_META_LEAK",
                severity="error",
                message=f"Leaked XML tag or meta-commentary in letter: {m.group(0)!r}",
                span=(m.start(), m.end()),
            )
        )
    for pat in norms.get("placeholder_patterns") or []:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            issues.append(
                GateIssue(
                    code="PLACEHOLDER_LEAK",
                    severity="error",
                    message=f"Unfilled template placeholder detected: {m.group(0)!r}",
                    span=(m.start(), m.end()),
                )
            )
    for m in _MARKDOWN_BOLD_RE.finditer(text):
        issues.append(
            GateIssue(
                code="MARKDOWN_LEAK",
                severity="error",
                message=f"Markdown formatting leaked into plain letter text: {m.group(0)!r}",
                span=(m.start(), m.end()),
            )
        )
    for m in re.finditer(r"\b(?:exp|proj|edu)_\d+\b", text):
        issues.append(
            GateIssue(
                code="PROFILE_ID_LEAK",
                severity="error",
                message=f"Internal profile reference ID leaked into letter: {m.group(0)!r}",
                span=(m.start(), m.end()),
            )
        )

    # 2. Outdated German legal rules (loaded from config/rules.yaml, never hardcoded!)
    permit_16b = legal.get("student_permit_16b") or {}
    full_days = permit_16b.get("full_days_per_year", 140)
    half_days = permit_16b.get("half_days_per_year", 280)
    for pat in permit_16b.get("outdated_patterns") or []:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            issues.append(
                GateIssue(
                    code="OUTDATED_LAW_120_240",
                    severity="error",
                    message=(
                        f"Outdated pre-2024 work-day limit detected ({m.group(0)!r}). "
                        f"Current § 16b AufenthG limit is {full_days} full / {half_days} half days."
                    ),
                    span=(m.start(), m.end()),
                )
            )

    # 3. Banned clichés (DE / EN)
    cliche_list = (
        norms.get("banned_cliches_en")
        if language == "en" or tone in {"english_formal", "english_casual"}
        else norms.get("banned_cliches_de")
    ) or []
    for entry in cliche_list:
        for m in re.finditer(entry["pattern"], text, flags=re.IGNORECASE):
            issues.append(
                GateIssue(
                    code="CLICHE_DETECTED",
                    severity="error",
                    message=entry["label"],
                    span=(m.start(), m.end()),
                )
            )

    # 4. German-specific formal rules
    if language == "de" and tone in {"sie", "du"}:
        for m in _CLOSING_COMMA_RE.finditer(text):
            issues.append(
                GateIssue(
                    code="CLOSING_COMMA_ERROR",
                    severity="error",
                    message=(
                        "German closing phrase must NOT end with a comma "
                        "('Mit freundlichen Grüßen')."
                    ),
                    span=(m.start(), m.end()),
                )
            )
        for m in _WRONG_PROF_SALUTATION_RE.finditer(text):
            issues.append(
                GateIssue(
                    code="PROF_DR_SALUTATION_ERROR",
                    severity="error",
                    message=(
                        "Per Duden/DIN 5008, spell out 'Professor'/'Professorin' in the salutation "
                        "and drop 'Dr.' (e.g. 'Sehr geehrte Frau Professorin Schmidt,')."
                    ),
                    span=(m.start(), m.end()),
                )
            )

        if tone == "sie":
            for m in _LOWERCASE_FORMAL_PRONOUN_RE.finditer(text):
                issues.append(
                    GateIssue(
                        code="LOWERCASE_FORMAL_PRONOUN",
                        severity="error",
                        message=f"Capitalize formal German address pronoun: {m.group(0)!r}",
                        span=(m.start(), m.end()),
                    )
                )
            for m in _DU_PRONOUN_RE.finditer(text):
                issues.append(
                    GateIssue(
                        code="REGISTER_MIX_DU_IN_SIE",
                        severity="error",
                        message=(
                            f"Informal 'Du' pronoun ({m.group(0)!r}) "
                            "inside formal 'Sie' letter."
                        ),
                        span=(m.start(), m.end()),
                    )
                )
        elif tone == "du":
            for m in _SIE_MIX_IN_DU_RE.finditer(text):
                issues.append(
                    GateIssue(
                        code="REGISTER_MIX_SIE_IN_DU",
                        severity="error",
                        message=f"Formal 'Sie' phrasing ({m.group(0)!r}) mixed into a 'Du' letter.",
                        span=(m.start(), m.end()),
                    )
                )

        # Lowercase after salutation comma check
        first_line = _extract_first_body_line(text, is_body_only=is_body_only)
        m_upper = _NON_NOUN_OPENER_UPPER_RE.match(first_line)
        if m_upper:
            issues.append(
                GateIssue(
                    code="AFTER_SALUTATION_UPPERCASE",
                    severity="error",
                    message=(
                        f"After the salutation comma, start non-noun word {m_upper.group(1)!r} "
                        f"in lowercase ({m_upper.group(1).lower()!r})."
                    ),
                )
            )

        # Warnings (non-blocking quality polish)
        for m in _PERCENT_NO_SPACE_RE.finditer(text):
            issues.append(
                GateIssue(
                    code="DIN_PERCENT_SPACE",
                    severity="warning",
                    message=f"DIN 5008 uses a space before %: {m.group(0)!r} -> add space.",
                    span=(m.start(), m.end()),
                )
            )
        konj_pat = norms.get("konjunktiv_pattern")
        konj_thresh = int(norms.get("konjunktiv_wall_threshold", 4))
        if konj_pat:
            konj_hits = re.findall(konj_pat, text, flags=re.IGNORECASE)
            if len(konj_hits) >= konj_thresh:
                issues.append(
                    GateIssue(
                        code="KONJUNKTIV_WALL",
                        severity="warning",
                        message=(
                            f"Found {len(konj_hits)} tentative Konjunktiv forms "
                            "(würde/könnte/möchte); prefer direct active verbs."
                        ),
                    )
                )

    # 4b. Cross-language leak check for English cover letters
    if language == "en":
        for m in _GERMAN_LEAK_IN_EN_RE.finditer(text):
            issues.append(
                GateIssue(
                    code="LANGUAGE_LEAK_DE_IN_EN",
                    severity="error",
                    message=(
                        f"German phrase {m.group(0)!r} leaked into an English cover letter; "
                        "rewrite completely in English."
                    ),
                    span=(m.start(), m.end()),
                )
            )

    # 5. Word count bounds (body-only excludes deterministic salutation/closing/subject)
    if is_body_only:
        min_words = int(norms.get("min_words_body", 220))
        max_words = int(norms.get("max_words_body", 420))
    else:
        min_words = int(norms.get("min_words", 250))
        max_words = int(norms.get("max_words", 450))
    if word_count < min_words:
        issues.append(
            GateIssue(
                code="WORD_COUNT_LOW",
                severity="error",
                message=f"Letter is too short ({word_count} words; minimum is {min_words}).",
            )
        )
    elif word_count > max_words:
        issues.append(
            GateIssue(
                code="WORD_COUNT_HIGH",
                severity="error",
                message=(
                    f"Letter is too long ({word_count} words; "
                    f"max {max_words} for 1-page DIN 5008)."
                ),
            )
        )

    passed = not any(issue.severity == "error" for issue in issues)
    return GateResult(passed=passed, issues=issues, word_count=word_count)
