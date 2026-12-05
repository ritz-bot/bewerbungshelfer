"""Local partial entity & claim grounding check against verified `CandidateProfile`.

Honest scope (ADR-007):
- Catches invented tech skills/tools, unverified numeric metrics, and inflated CEFR levels.
- Understands honest gap-framing sentences (e.g. 'arbeite mich in Kubernetes ein' / 'rather than
  Kubernetes') so honest gap acknowledgment does NOT trigger false-positive hallucination alerts.
- Does NOT catch paraphrased soft claims ('led a team'); offline cross-family LLM judge covers
  full semantic factuality in CI/eval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bewerbung.checks.blockers import CEFR_RANK
from bewerbung.parsing.schemas import CandidateProfile, GateIssue

PARTIAL_CHECK_DISCLAIMER = (
    "Partial local fact check (skills, metrics, CEFR levels) — verify every claim before sending."
)

# Curated high-signal tech taxonomy commonly hallucinated in SWE / AI / Data cover letters.
TECH_TAXONOMY: tuple[str, ...] = (
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "Rust",
    "Golang",
    "COBOL",
    "Scala",
    "Kotlin",
    "Swift",
    "Ruby",
    "PHP",
    "PyTorch",
    "TensorFlow",
    "Keras",
    "JAX",
    "scikit-learn",
    "XGBoost",
    "LightGBM",
    "Hugging Face",
    "LangChain",
    "LlamaIndex",
    "FAISS",
    "Chroma",
    "MLflow",
    "Airflow",
    "Spark",
    "Kafka",
    "Snowflake",
    "BigQuery",
    "dbt",
    "Databricks",
    "FastAPI",
    "Django",
    "Flask",
    "Spring Boot",
    "React",
    "Angular",
    "Vue",
    "Next.js",
    "Node.js",
    "GraphQL",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Elasticsearch",
    "SQL",
    "Docker",
    "Kubernetes",
    "Terraform",
    "Ansible",
    "Jenkins",
    "GitHub Actions",
    "GitLab CI",
    "AWS",
    "Azure",
    "GCP",
    "Linux",
    "SAP ABAP",
    "SAP",
    "Tableau",
    "Power BI",
)

# Legal/calendar constants that legitimately appear in German applications without being in the CV.
ALLOWED_NUMERIC_TOKENS: set[str] = {
    "140",
    "280",
    "20",
    "16",
    "18",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "12",
    "2025",
    "2026",
    "2027",
    "2028",
    "2029",
    "2030",
    "5008",
}

_GAP_FRAMING_RE = re.compile(
    r"(?:arbeite\s+mich[^.\n]{0,45}ein|einarbeiten|noch\s+keine|fehlt\s+mir|"
    r"noch\s+nicht\s+(?:eingesetzt|produktiv|genutzt|gearbeitet)|"
    r"keine\s+(?:direkte[ns]?\s+|produktive[ns]?\s+|bisherige[ns]?\s+|spezifische[ns]?\s+)?erfahrung|"
    r"erfahrung[^.\n]{0,35}(?:nicht\s+vor|besitze\s+ich\s+(?:bisher\s+)?nicht|fehlt)|"
    r"rather\s+than|eager\s+to\s+learn|ramp\s+up|new\s+to|currently\s+learning|"
    r"(?:quickly|rapidly|readily)\s+(?:learn\w*|pick\s+up|adopt\w*|transition\w*)|"
    r"listed\s+as\s+a\s+(?:plus|nice[- ]to[- ]have|bonus)|"
    r"(?:have\s+not|haven't|not\s+yet)\s+(?:used|worked\s+with|had\s+direct)|"
    r"no\s+(?:prior\s+|direct\s+|production\s+)?experience|limited\s+experience|lack\s+direct|"
    r"bisher\s+nicht|auf\s+dieser\s+(?:basis|grundlage)[^.\n]{0,40}ein)",
    flags=re.IGNORECASE,
)
_PERCENT_OR_BIG_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%|\b\d{1,3}(?:[.,]\d{3})+\b")
_DE_CEFR_CLAIM_RE = re.compile(
    r"(?:deutsch(?:kenntnisse)?|german)[^.,;\n]{0,30}?\b(A1|A2|B1|B2|C1|C2)\b",
    flags=re.IGNORECASE,
)
_EN_CEFR_CLAIM_RE = re.compile(
    r"(?:englisch(?:kenntnisse)?|english)[^.,;\n]{0,30}?\b(A1|A2|B1|B2|C1|C2)\b",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class UnsupportedClaim:
    category: str  # "skill" | "metric" | "cefr"
    claim: str
    message: str
    span: tuple[int, int] | None = None


@dataclass(slots=True)
class GroundingReport:
    passed: bool
    unsupported_claims: list[UnsupportedClaim] = field(default_factory=list)
    disclaimer: str = PARTIAL_CHECK_DISCLAIMER

    def to_gate_issues(self) -> list[GateIssue]:
        return [
            GateIssue(
                code=f"UNSUPPORTED_{c.category.upper()}",
                severity="error",
                message=c.message,
                span=c.span,
            )
            for c in self.unsupported_claims
        ]


def _profile_corpus(profile: CandidateProfile) -> str:
    parts: list[str] = [
        profile.full_name,
        profile.city,
        profile.origin_country or "",
        profile.permit_note or "",
        profile.earliest_start_date or "",
        str(profile.available_hours_per_week or ""),
        *profile.skills,
        *profile.weak_spots,
    ]
    for edu in profile.education:
        parts.extend(
            [
                edu.degree,
                edu.field,
                edu.institution,
                edu.start_date or "",
                edu.expected_graduation or "",
                edu.grade_original or "",
                f"{edu.grade_german:.1f}" if edu.grade_german is not None else "",
                f"{edu.grade_german:.1f}".replace(".", ",") if edu.grade_german is not None else "",
            ]
        )
    for exp in profile.experience:
        parts.extend(
            [
                exp.role,
                exp.organization,
                exp.location or "",
                exp.start_date,
                exp.end_date or "",
                *exp.highlights,
            ]
        )
    for proj in profile.projects:
        parts.extend([proj.name, proj.summary, *proj.tech_stack])
    return "\n".join(parts)


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    right_dot = text.find(".", end)
    right_nl = text.find("\n", end)
    candidates = [x for x in (right_dot, right_nl) if x != -1]
    right = min(candidates) if candidates else len(text)
    return text[left + 1 : right].strip()


def _normalize_number(token: str) -> str:
    clean = re.sub(r"[%\s]", "", token).lower()
    # Normalize German 12.000 / 12,000 / 12k representations into plain digits where possible
    clean = clean.replace(".", "").replace(",", "")
    return clean


def check_entity_grounding(letter_text: str, profile: CandidateProfile) -> GroundingReport:
    """Check letter skills, numeric metrics, and CEFR claims against the verified profile."""
    corpus = _profile_corpus(profile)
    corpus_lower = corpus.lower()
    unsupported: list[UnsupportedClaim] = []

    # 1. Tech skills / tools grounding (skipping honest gap-framing sentences)
    for term in TECH_TAXONOMY:
        if term.lower() in corpus_lower:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags=re.I)
        for m in pattern.finditer(letter_text):
            sentence = _sentence_around(letter_text, m.start(), m.end())
            if _GAP_FRAMING_RE.search(sentence):
                continue
            unsupported.append(
                UnsupportedClaim(
                    category="skill",
                    claim=m.group(0),
                    message=f"Skill/tool '{m.group(0)}' is not present in your verified profile.",
                    span=(m.start(), m.end()),
                )
            )
            break

    # 2. Percentage and large-number metrics grounding
    profile_numbers = {_normalize_number(tok) for tok in re.findall(r"\d+(?:[.,]\d+)?", corpus)}
    # Also expand shorthand like "12k" -> "12000"
    for k_match in re.findall(r"\b(\d+)k\b", corpus, flags=re.I):
        profile_numbers.add(str(int(k_match) * 1000))

    for m in _PERCENT_OR_BIG_NUM_RE.finditer(letter_text):
        norm = _normalize_number(m.group(0))
        if norm in ALLOWED_NUMERIC_TOKENS or norm in profile_numbers:
            continue
        unsupported.append(
            UnsupportedClaim(
                category="metric",
                claim=m.group(0),
                message=f"Numeric metric '{m.group(0)}' does not appear in your verified profile.",
                span=(m.start(), m.end()),
            )
        )

    # 3. CEFR inflation check (German & English)
    for m in _DE_CEFR_CLAIM_RE.finditer(letter_text):
        claimed = m.group(1).upper()
        if claimed in CEFR_RANK and CEFR_RANK[claimed] > CEFR_RANK[profile.german_level]:  # type: ignore[index]
            unsupported.append(
                UnsupportedClaim(
                    category="cefr",
                    claim=f"Deutsch {claimed}",
                    message=(
                        f"Letter claims German {claimed}, higher than your verified "
                        f"profile level ({profile.german_level})."
                    ),
                    span=(m.start(), m.end()),
                )
            )
    for m in _EN_CEFR_CLAIM_RE.finditer(letter_text):
        claimed = m.group(1).upper()
        if claimed in CEFR_RANK and CEFR_RANK[claimed] > CEFR_RANK[profile.english_level]:  # type: ignore[index]
            unsupported.append(
                UnsupportedClaim(
                    category="cefr",
                    claim=f"English {claimed}",
                    message=(
                        f"Letter claims English {claimed}, higher than your verified "
                        f"profile level ({profile.english_level})."
                    ),
                    span=(m.start(), m.end()),
                )
            )

    return GroundingReport(passed=len(unsupported) == 0, unsupported_claims=unsupported)
