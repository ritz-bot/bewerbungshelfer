"""Resumable multi-teacher synthetic data engine for Bewerbungshelfer (Weeks 7–8).

Core guarantees:
1. Permissive-only teachers (Apache-2.0 / MIT): rotates Mistral Large 3, Qwen3.5-122B-A10B, and
   DeepSeek V3.2 across all 4 tone archetypes (`konzern`, `mittelstand`, `startup`, `research`)
   to prevent single-teacher style collapse. Hard-blocks proprietary & CC-BY-NC models.
2. Exact frozen `v0.1.0` prompt fidelity: renders `src/bewerbung/prompts/*.jinja` verbatim so
   SFT training messages match runtime inference byte-for-byte.
3. Deterministic Gate + ORPO pair capture: runs linter, local entity grounding, and DIN 5008
   1-page Typst PDF compilation on every writer output. When a teacher fails the gate, runs 1
   surgical Call-3 repair and logs BOTH clean SFT examples AND `(rejected, chosen)` ORPO pairs.
4. Hard `--max-cost-usd` circuit breaker persisted across resumes, plus `--local-dry-run`
   targeting local Ollama (`qwen3.5:9b`, $0.00) for free end-to-end verification.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from jinja2 import Environment, FileSystemLoader

from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.checks.languagetool import LTMode, check_languagetool
from bewerbung.checks.linter import lint_letter, normalize_german_body_typography
from bewerbung.kb.router import KnowledgeRouter
from bewerbung.llm.client import LLMClient, LLMConfig, LLMResponse
from bewerbung.llm.structured import parse_plan_and_letter
from bewerbung.parsing.schemas import (
    CandidateProfile,
    FitReport,
    GateIssue,
    GateResult,
    ParsedJD,
    ToneRegister,
)
from bewerbung.pipeline.critique import BulletTailoringPayload, LLMCritiqueReport
from bewerbung.pipeline.triage import _match_requirement_to_profile, _merge_blockers
from bewerbung.pipeline.writer import (
    _DETERMINISTIC_ONLY_DOC_IDS,
    resolve_target_language_and_tone,
)
from bewerbung.render.compiler import compile_anschreiben_pdf

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "src" / "bewerbung" / "prompts"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LOCAL_OLLAMA_BASE_URL = "http://localhost:11434/v1"

TaskName = Literal["triage", "writer", "critique", "cv_tailor"]
ALL_TASKS: tuple[TaskName, ...] = ("triage", "writer", "critique", "cv_tailor")

# Surface vs substantive gate failure codes for ORPO pair categorization (Week 8: <=30% surface)
SURFACE_ISSUE_CODES: set[str] = {
    "CLICHE_DETECTED",
    "CLOSING_COMMA_ERROR",
    "PERCENT_SPACING",
    "SIE_CAPITALIZATION",
    "PROF_DR_TITLE",
    "DATE_FORMAT",
}


@dataclass(frozen=True, slots=True)
class TeacherSpec:
    model_id: str
    license_name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    is_local: bool = False


PERMISSIVE_TEACHERS: dict[str, TeacherSpec] = {
    "mistralai/mistral-large-2512": TeacherSpec(
        model_id="mistralai/mistral-large-2512",
        license_name="Apache-2.0",
        input_usd_per_1m=0.50,
        output_usd_per_1m=1.50,
    ),
    "qwen/qwen3.5-122b-a10b": TeacherSpec(
        model_id="qwen/qwen3.5-122b-a10b",
        license_name="Apache-2.0",
        input_usd_per_1m=0.26,
        output_usd_per_1m=2.08,
    ),
    "deepseek/deepseek-v3.2": TeacherSpec(
        model_id="deepseek/deepseek-v3.2",
        license_name="MIT",
        input_usd_per_1m=0.259,
        output_usd_per_1m=0.80,
    ),
    # Local Ollama dry-run / testing models ($0.00, Apache-2.0)
    "qwen3.5:9b": TeacherSpec(
        model_id="qwen3.5:9b",
        license_name="Apache-2.0",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        is_local=True,
    ),
    "qwen3.5:4b": TeacherSpec(
        model_id="qwen3.5:4b",
        license_name="Apache-2.0",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        is_local=True,
    ),
}

DEFAULT_OPENROUTER_TEACHERS: tuple[str, ...] = (
    "mistralai/mistral-large-2512",
    "qwen/qwen3.5-122b-a10b",
    "deepseek/deepseek-v3.2",
)

_FORBIDDEN_MODEL_RE = re.compile(
    r"(?:openai/|anthropic/|google/gemini|gpt-|claude-|o1-|o3-|teuken|cc-by-nc)",
    flags=re.IGNORECASE,
)

ARCHETYPE_OFFSETS: dict[str, int] = {
    "konzern": 0,
    "mittelstand": 1,
    "startup": 2,
    "research": 3,
}


def validate_teacher_license(model_id: str) -> TeacherSpec:
    """Enforce strictly Apache-2.0 / MIT permissive teachers; reject proprietary/NC models."""
    if _FORBIDDEN_MODEL_RE.search(model_id):
        raise ValueError(
            f"Refusing non-permissive/proprietary teacher '{model_id}'. "
            "Only Apache-2.0 / MIT open-weight teachers are permitted for training synthesis."
        )
    spec = PERMISSIVE_TEACHERS.get(model_id)
    if spec is None:
        allowed = ", ".join(sorted(PERMISSIVE_TEACHERS))
        raise ValueError(
            f"Unregistered teacher '{model_id}'. Add verified Apache-2.0/MIT license metadata "
            f"to PERMISSIVE_TEACHERS first. Currently registered: {allowed}"
        )
    return spec


def select_teacher_for_item(
    teachers: list[str],
    *,
    item_index: int,
    archetype: str,
) -> str:
    """Deterministically rotate teachers across tone archetypes to prevent style collapse."""
    offset = ARCHETYPE_OFFSETS.get(archetype.lower(), 0)
    return teachers[(item_index + offset) % len(teachers)]


def load_dotenv_key(env_var: str = "OPENROUTER_API_KEY", dotenv_path: Path = Path(".env")) -> str:
    """Read an API key from os.environ or gitignored `.env` without printing or logging it."""
    val = os.getenv(env_var, "").strip()
    if val:
        return val
    if dotenv_path.exists():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_var:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return ""


class BudgetExceededError(RuntimeError):
    """Raised cleanly when cumulative synthesis spend hits `--max-cost-usd`."""


@dataclass
class CostTracker:
    """Track token spend and enforce a strict USD circuit breaker across resumable runs."""

    max_cost_usd: float
    total_cost_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    calls_made: int = 0
    per_teacher_calls: dict[str, int] = field(default_factory=dict)
    per_teacher_cost_usd: dict[str, float] = field(default_factory=dict)

    def estimate_cost(self, spec: TeacherSpec, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1_000_000.0) * spec.input_usd_per_1m + (
            completion_tokens / 1_000_000.0
        ) * spec.output_usd_per_1m

    def check_before_call(
        self,
        spec: TeacherSpec,
        *,
        est_prompt_tokens: int = 2500,
        est_completion_tokens: int = 1000,
    ) -> None:
        if spec.is_local:
            return
        projected = self.total_cost_usd + self.estimate_cost(
            spec, est_prompt_tokens, est_completion_tokens
        )
        if projected > self.max_cost_usd:
            raise BudgetExceededError(
                f"Projected spend ${projected:.4f} would exceed --max-cost-usd "
                f"${self.max_cost_usd:.4f} (spent so far: ${self.total_cost_usd:.4f})."
            )

    def record_response(self, spec: TeacherSpec, resp: LLMResponse) -> float:
        cost = self.estimate_cost(spec, resp.prompt_tokens, resp.completion_tokens)
        self.total_cost_usd += cost
        self.total_prompt_tokens += resp.prompt_tokens
        self.total_completion_tokens += resp.completion_tokens
        self.calls_made += 1
        self.per_teacher_calls[spec.model_id] = self.per_teacher_calls.get(spec.model_id, 0) + 1
        self.per_teacher_cost_usd[spec.model_id] = round(
            self.per_teacher_cost_usd.get(spec.model_id, 0.0) + cost, 6
        )
        return cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_cost_usd": self.max_cost_usd,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "calls_made": self.calls_made,
            "per_teacher_calls": dict(self.per_teacher_calls),
            "per_teacher_cost_usd": dict(self.per_teacher_cost_usd),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, max_cost_usd: float) -> CostTracker:
        return cls(
            max_cost_usd=max_cost_usd,
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            total_prompt_tokens=int(data.get("total_prompt_tokens", 0)),
            total_completion_tokens=int(data.get("total_completion_tokens", 0)),
            calls_made=int(data.get("calls_made", 0)),
            per_teacher_calls=dict(data.get("per_teacher_calls") or {}),
            per_teacher_cost_usd=dict(data.get("per_teacher_cost_usd") or {}),
        )


def _jinja_env() -> Environment:
    return Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def _load_completed_keys(out_dir: Path) -> set[tuple[str, str]]:
    """Collect already-processed `(train_id, task)` keys across SFT and rejected checkpoints."""
    completed: set[tuple[str, str]] = set()
    for fname in ("sft_raw.jsonl", "rejected_raw.jsonl"):
        p = out_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row.get("train_id") or "")
            task = str(row.get("task") or "")
            if tid and task:
                completed.add((tid, task))
    return completed


def _load_saved_triage(out_dir: Path) -> dict[str, ParsedJD]:
    """Reload completed `triage` ParsedJD records so resumes never re-pay for Call 1."""
    saved: dict[str, ParsedJD] = {}
    sft_path = out_dir / "sft_raw.jsonl"
    if not sft_path.exists():
        return saved
    for line in sft_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task") == "triage" and row.get("train_id") and row.get("messages"):
            try:
                content = row["messages"][-1]["content"]
                saved[str(row["train_id"])] = ParsedJD.model_validate_json(content)
            except Exception:  # noqa: BLE001
                continue
    return saved


def _classify_pair_category(issues: list[GateIssue]) -> Literal["surface", "substantive"]:
    """Tag preference pair as `surface` only if ALL blocking errors are surface/formatting rules."""
    blocking = [i for i in issues if i.severity == "error"] or issues
    if blocking and all(i.code in SURFACE_ISSUE_CODES for i in blocking):
        return "surface"
    return "substantive"


def _evaluate_writer_gate(
    *,
    letter_body: str,
    profile: CandidateProfile,
    fit_report: FitReport,
    target_lang: str,
    target_tone: ToneRegister,
    lt_mode: LTMode = "off",
    today: date | None = None,
    pdf_lock: threading.Lock | None = None,
) -> GateResult:
    lint_res = lint_letter(
        letter_body,
        language=target_lang,
        tone=target_tone,
        is_body_only=True,
    )
    grounding = check_entity_grounding(letter_body, profile)
    if pdf_lock is not None:
        with pdf_lock:
            pdf_res = compile_anschreiben_pdf(
                profile=profile,
                parsed_jd=fit_report.parsed_jd,
                letter_body=letter_body,
                target_language=target_lang,
                today=today or date(2027, 1, 10),
            )
    else:
        pdf_res = compile_anschreiben_pdf(
            profile=profile,
            parsed_jd=fit_report.parsed_jd,
            letter_body=letter_body,
            target_language=target_lang,
            today=today or date(2027, 1, 10),
        )
    lt_res = check_languagetool(letter_body, language=target_lang, mode=lt_mode)

    all_issues: list[GateIssue] = [
        *lint_res.issues,
        *grounding.to_gate_issues(),
        *lt_res.issues,
    ]
    if not pdf_res.is_one_page:
        all_issues.append(
            GateIssue(
                code="PDF_PAGE_OVERFLOW",
                severity="error",
                message=(
                    f"Compiled DIN 5008 PDF spilled onto {pdf_res.page_count} pages "
                    "(must be strictly 1 page). Tighten wording under 350 words."
                ),
            )
        )
    passed = not any(i.severity == "error" for i in all_issues)
    return GateResult(
        passed=passed,
        issues=all_issues,
        word_count=lint_res.word_count,
        page_count=pdf_res.page_count,
        languagetool_errors_per_100w=lt_res.errors_per_100w,
    )


def build_triage_messages(jd_text: str, profile: CandidateProfile) -> list[dict[str, str]]:
    """Build exact runtime Call-1 `triage.jinja` messages."""
    det_lang = detect_language(jd_text)
    det_tone = detect_tone(jd_text, det_lang)
    det_photo = detect_photo_forbidden(jd_text)
    det_blockers = scan_hard_blockers(jd_text, profile)
    hints = (
        f"detected_language={det_lang}, detected_tone={det_tone}, "
        f"photo_forbidden={det_photo}, "
        f"deterministic_blockers={[b.code for b in det_blockers]}"
    )
    prompt = (
        _jinja_env()
        .get_template("triage.jinja")
        .render(
            schema_json=json.dumps(ParsedJD.model_json_schema(), ensure_ascii=False),
            profile=profile,
            pre_scan_hints=hints,
            jd_text=jd_text[:5000],
        )
    )
    return [
        {
            "role": "system",
            "content": "Parse the German/English tech job posting into strict ParsedJD JSON.",
        },
        {"role": "user", "content": prompt},
    ]


def build_writer_messages(
    fit_report: FitReport,
    profile: CandidateProfile,
    *,
    kb_router: KnowledgeRouter,
    include_exemplars: bool = False,
) -> tuple[list[dict[str, str]], str, ToneRegister, list[str]]:
    """Build exact runtime Call-2 `writer.jinja` messages."""
    target_lang, target_tone = resolve_target_language_and_tone(fit_report)
    norm_docs, exemplars = kb_router.route(
        role_type=fit_report.parsed_jd.role_type,
        language=target_lang,
        applicant_type=profile.permit_type,
        tone=target_tone,
        max_exemplars=1 if include_exemplars else 0,
    )
    body_norms = [d for d in norm_docs if d.doc_id not in _DETERMINISTIC_ONLY_DOC_IDS]
    prompt = (
        _jinja_env()
        .get_template("writer.jinja")
        .render(
            target_language=target_lang,
            target_tone=target_tone,
            norm_docs=body_norms,
            exemplars=exemplars if include_exemplars else [],
            profile_json=profile.model_dump_json(indent=2),
            parsed_jd_json=fit_report.model_dump_json(indent=2),
            user_notes="",
        )
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Follow the <plan>...</plan><letter>...</letter> format strictly. "
                "Write ONLY the letter body inside <letter> with zero invented facts."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    routed_ids = [d.doc_id for d in (*body_norms, *(exemplars if include_exemplars else []))]
    return messages, target_lang, target_tone, routed_ids


def build_repair_messages(
    *,
    draft_letter: str,
    gate_issues: list[GateIssue],
    profile: CandidateProfile,
    target_language: str,
    target_tone: ToneRegister,
) -> list[dict[str, str]]:
    """Build exact runtime Call-3 `repair.jinja` messages."""
    blocking = [i for i in gate_issues if i.severity == "error"] or gate_issues
    has_overflow = any(i.code in {"PDF_PAGE_OVERFLOW", "WORD_COUNT_HIGH"} for i in blocking)
    max_words = 350 if has_overflow else 400
    prompt = (
        _jinja_env()
        .get_template("repair.jinja")
        .render(
            target_language=target_language,
            target_tone=target_tone,
            max_words=max_words,
            gate_issues=blocking,
            profile_json=profile.model_dump_json(indent=2),
            draft_letter=draft_letter,
        )
    )
    return [
        {
            "role": "system",
            "content": (
                "Return ONLY <letter>...</letter> containing the surgically repaired "
                "letter body. Do not invent any facts."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def build_critique_messages(
    *,
    doc_type: Literal["Anschreiben", "Lebenslauf"],
    draft_text: str,
    jd_text: str,
) -> list[dict[str, str]]:
    """Build exact runtime `critique.jinja` messages."""
    prompt = (
        _jinja_env()
        .get_template("critique.jinja")
        .render(
            doc_type=doc_type,
            jd_text=jd_text.strip() or "None provided",
            draft_text=draft_text[:6000],
        )
    )
    return [
        {
            "role": "system",
            "content": "Return ONLY valid JSON matching the requested German audit schema.",
        },
        {"role": "user", "content": prompt},
    ]


def build_cv_tailor_messages(
    *,
    profile: CandidateProfile,
    jd_text: str,
    language: Literal["de", "en"],
) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    """Build exact runtime `tailor_cv_bullets` messages."""
    source_items: list[dict[str, object]] = []
    orig_map: dict[str, list[str]] = {}
    for exp in profile.experience:
        if exp.highlights:
            source_items.append(
                {
                    "item_id": exp.id,
                    "title": f"{exp.role} @ {exp.organization}",
                    "bullets": exp.highlights,
                }
            )
            orig_map[exp.id] = list(exp.highlights)
    for proj in profile.projects:
        bullets = [f"{proj.name} ({', '.join(proj.tech_stack)}): {proj.summary}"]
        source_items.append({"item_id": proj.id, "title": proj.name, "bullets": bullets})
        orig_map[proj.id] = bullets

    schema_json = json.dumps(BulletTailoringPayload.model_json_schema(), ensure_ascii=False)
    prompt = (
        f"Rewrite the candidate's existing CV bullets in `{language}` so they align cleanly with "
        "the target job description's terminology while remaining 100% truthful.\n"
        "NON-NEGOTIABLE RULES:\n"
        "- NEVER invent ANY new tool, programming language, framework, metric, percentage, "
        "company, or responsibility not already present in the original bullets or profile.\n"
        "- Keep each bullet concise (1 line, action verb + verified tool + verified outcome).\n"
        "- Preserve exact `item_id` values.\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Verified Skills: {', '.join(profile.skills)}\n"
        f"Original Items:\n{json.dumps(source_items, indent=2, ensure_ascii=False)}\n\n"
        f"Target Job Posting:\n{jd_text[:2500]}"
    )
    return (
        [
            {
                "role": "system",
                "content": (
                    "Tailor CV bullets strictly using verified candidate facts. "
                    "Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        orig_map,
    )


def _synthesize_flawed_cv_excerpt(profile: CandidateProfile, rng: random.Random) -> str:
    """Create a realistic synthetic flawed CV excerpt from a training persona for critique SFT."""
    flaw = rng.choice(["religion_marital", "outdated_visa", "missing_metrics", "unconverted_grade"])
    lines = [
        f"CURRICULUM VITAE — {profile.full_name}",
        f"City: {profile.city}",
    ]
    if flaw == "religion_marital":
        lines.append("Marital Status: Single | Religion: Private | Father's Name: Mr. R. Kumar")
    elif flaw == "outdated_visa":
        lines.append("Work Permit: Student visa allowing 120 full or 240 half days per year.")
    else:
        lines.append(
            f"Languages: German ({profile.german_level}), English ({profile.english_level})"
        )

    lines.append("\nEducation:")
    for edu in profile.education:
        grade_str = (
            edu.grade_original
            if (flaw == "unconverted_grade" and edu.grade_original)
            else f"German grade {edu.grade_german}"
        )
        lines.append(f"- {edu.degree} {edu.field}, {edu.institution} ({grade_str})")

    lines.append("\nExperience & Projects:")
    if flaw == "missing_metrics":
        lines.append("- Worked on backend development and helped the team with software tasks.")
    else:
        for exp in profile.experience:
            lines.append(f"- {exp.role} @ {exp.organization}: {'; '.join(exp.highlights)}")
        for proj in profile.projects:
            lines.append(f"- {proj.name} ({', '.join(proj.tech_stack)}): {proj.summary}")
    return "\n".join(lines)


def _build_fit_report_from_parsed(
    parsed_jd: ParsedJD,
    jd_text: str,
    profile: CandidateProfile,
) -> FitReport:
    det_lang = detect_language(jd_text)
    det_tone = detect_tone(jd_text, det_lang)
    det_photo = detect_photo_forbidden(jd_text)
    det_blockers = scan_hard_blockers(jd_text, profile)

    parsed_jd.language = det_lang
    parsed_jd.tone = det_tone
    if det_photo:
        parsed_jd.photo_explicitly_forbidden = True
    parsed_jd.hard_blockers = _merge_blockers(
        det_blockers, parsed_jd.hard_blockers, parsed_jd=parsed_jd, profile=profile
    )

    all_reqs = [*parsed_jd.must_have, *parsed_jd.nice_to_have[:3]]
    evidence_map = [_match_requirement_to_profile(req, profile) for req in all_reqs]
    has_hard = any(b.severity == "hard" for b in parsed_jd.hard_blockers)
    matched = sum(1 for e in evidence_map if e.status == "matched")
    if has_hard:
        overall_fit, action = "blocked", "skip"
    elif evidence_map and (matched / len(evidence_map)) >= 0.6:
        overall_fit, action = "strong", "apply"
    elif matched >= 1:
        overall_fit, action = "moderate", "apply_with_caveats"
    else:
        overall_fit, action = "weak", "apply_with_caveats"

    return FitReport(
        parsed_jd=parsed_jd,
        evidence_map=evidence_map,
        overall_fit=overall_fit,  # type: ignore[arg-type]
        recommended_action=action,  # type: ignore[arg-type]
    )


def _format_plan_letter_assistant(plan_text: str, letter_body: str) -> str:
    return f"<plan>\n{plan_text.strip()}\n</plan>\n<letter>\n{letter_body.strip()}\n</letter>"


def _save_run_state(
    out_dir: Path,
    *,
    cost_tracker: CostTracker,
    stats: dict[str, Any],
    teachers: list[str],
    local_dry_run: bool,
) -> None:
    state = {
        "updated_at": datetime.now(UTC).isoformat(),
        "local_dry_run": local_dry_run,
        "teachers": teachers,
        "cost": cost_tracker.to_dict(),
        "stats": stats,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / "run_state.json.tmp"
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, out_dir / "run_state.json")


def run_multi_teacher_synthesis(
    *,
    jds_path: Path,
    personas_path: Path,
    out_dir: Path,
    tasks: list[TaskName],
    teachers: list[str],
    limit: int = 50,
    max_cost_usd: float = 2.0,
    local_dry_run: bool = False,
    lt_mode: LTMode = "off",
    include_exemplars: bool = False,
    seed: int = 202607,
    workers: int = 1,
    verbose: bool = True,
    client_factory: Any | None = None,
) -> dict[str, Any]:
    """Run resumable multi-teacher synthesis across tasks with hard spend safety cap."""
    teacher_specs = {t: validate_teacher_license(t) for t in teachers}
    state_lock = threading.Lock()
    pdf_lock = threading.Lock()
    budget_stop = threading.Event()

    def _log(msg: str) -> None:
        if verbose:
            with state_lock:
                print(msg, flush=True)

    # Load inputs
    personas_by_id: dict[str, CandidateProfile] = {}
    for line in personas_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = CandidateProfile.model_validate_json(line)
            personas_by_id[p.profile_id] = p

    jd_rows = [
        json.loads(line)
        for line in jds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected_rows = jd_rows[:limit]

    # Resume state & cost tracker
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "run_state.json"
    if state_path.exists():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        cost_tracker = CostTracker.from_dict(
            prev_state.get("cost") or {}, max_cost_usd=max_cost_usd
        )
    else:
        cost_tracker = CostTracker(max_cost_usd=max_cost_usd)

    completed_keys = _load_completed_keys(out_dir)
    saved_triage = _load_saved_triage(out_dir)

    # Setup LLM clients per teacher
    api_key = "ollama" if local_dry_run else load_dotenv_key("OPENROUTER_API_KEY")
    if not local_dry_run and not api_key and client_factory is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY not found in environment or `.env`. "
            "Set OPENROUTER_API_KEY in `.env` or run with `--local-dry-run` for €0 local Ollama."
        )

    clients: dict[str, LLMClient] = {}
    for model_id in teachers:
        if client_factory is not None:
            clients[model_id] = client_factory(model_id)
        else:
            cfg = LLMConfig(
                base_url=LOCAL_OLLAMA_BASE_URL if local_dry_run else OPENROUTER_BASE_URL,
                api_key=api_key,
                model=model_id,
                timeout_s=150.0,
                enable_thinking=False,
            )
            clients[model_id] = LLMClient(cfg)

    kb_router = KnowledgeRouter()

    sft_path = out_dir / "sft_raw.jsonl"
    pref_path = out_dir / "preference_raw.jsonl"
    rej_path = out_dir / "rejected_raw.jsonl"

    stats: dict[str, Any] = {
        "rows_considered": len(selected_rows),
        "skipped_resumed": 0,
        "sft_written": Counter(),
        "preference_pairs_written": 0,
        "rejected_written": 0,
        "writer_first_pass_ok": 0,
        "writer_repaired_ok": 0,
        "writer_failed_both": 0,
        "stopped_for_budget": False,
        "errors": 0,
    }

    def _reserve_budget(
        spec: TeacherSpec,
        *,
        est_prompt_tokens: int,
        est_completion_tokens: int,
    ) -> None:
        with state_lock:
            if budget_stop.is_set():
                raise BudgetExceededError("Stopped because budget cap was reached.")
            cost_tracker.check_before_call(
                spec,
                est_prompt_tokens=est_prompt_tokens,
                est_completion_tokens=est_completion_tokens,
            )

    def _process_one_row(idx: int, row: dict[str, Any]) -> None:
        if budget_stop.is_set():
            return
        row_rng = random.Random(seed + idx)
        train_id = str(row["train_id"])
        persona = personas_by_id[str(row["persona_id"])]
        archetype = str(row.get("archetype") or "mittelstand")
        jd_text = str(row["jd_text"])

        teacher_id = select_teacher_for_item(teachers, item_index=idx, archetype=archetype)
        spec = teacher_specs[teacher_id]
        client = clients[teacher_id]

        cached_fit_report: FitReport | None = None

        try:
            # --- TASK 1: TRIAGE (Call 1) ---
            if "triage" in tasks or "writer" in tasks:
                with state_lock:
                    triage_done = (train_id, "triage") in completed_keys
                    writer_done = (train_id, "writer") in completed_keys
                    saved_parsed = saved_triage.get(train_id)
                need_triage_sft = "triage" in tasks and not triage_done
                need_writer = "writer" in tasks and not writer_done

                if not need_triage_sft and need_writer and saved_parsed is not None:
                    cached_fit_report = _build_fit_report_from_parsed(
                        saved_parsed, jd_text, persona
                    )
                    if "triage" in tasks:
                        with state_lock:
                            stats["skipped_resumed"] += 1
                elif need_triage_sft or need_writer:
                    _reserve_budget(spec, est_prompt_tokens=1800, est_completion_tokens=700)
                    triage_msgs = build_triage_messages(jd_text, persona)
                    try:
                        parsed_jd, resp, first_try = client.complete_json(
                            triage_msgs,
                            ParsedJD,
                            temperature=0.0,
                            max_tokens=1500,
                            retries=1,
                        )
                        with state_lock:
                            call_cost = cost_tracker.record_response(spec, resp)
                            total_spent = cost_tracker.total_cost_usd
                        cached_fit_report = _build_fit_report_from_parsed(
                            parsed_jd, jd_text, persona
                        )

                        if need_triage_sft:
                            canonical_json = cached_fit_report.parsed_jd.model_dump_json()
                            with state_lock:
                                _append_jsonl(
                                    sft_path,
                                    {
                                        "sample_id": f"{train_id}__triage",
                                        "train_id": train_id,
                                        "persona_id": persona.profile_id,
                                        "task": "triage",
                                        "archetype": archetype,
                                        "teacher": teacher_id,
                                        "teacher_license": spec.license_name,
                                        "language": cached_fit_report.parsed_jd.language,
                                        "tone": cached_fit_report.parsed_jd.tone,
                                        "first_try_json": first_try,
                                        "cost_usd": round(call_cost, 6),
                                        "messages": [
                                            *triage_msgs,
                                            {"role": "assistant", "content": canonical_json},
                                        ],
                                        "created_at": datetime.now(UTC).isoformat(),
                                    },
                                )
                                completed_keys.add((train_id, "triage"))
                                saved_triage[train_id] = cached_fit_report.parsed_jd
                                stats["sft_written"]["triage"] += 1
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | triage | "
                                f"{teacher_id} | OK ({resp.latency_s}s) | "
                                f"spent=${total_spent:.4f}"
                            )
                    except BudgetExceededError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        with state_lock:
                            stats["errors"] += 1
                            stats["rejected_written"] += 1
                            _append_jsonl(
                                rej_path,
                                {
                                    "train_id": train_id,
                                    "task": "triage",
                                    "teacher": teacher_id,
                                    "error": str(exc),
                                    "created_at": datetime.now(UTC).isoformat(),
                                },
                            )
                        _log(
                            f"[{idx + 1}/{len(selected_rows)}] {train_id} | triage | "
                            f"ERR: {str(exc)[:120]}"
                        )
                elif "triage" in tasks:
                    with state_lock:
                        stats["skipped_resumed"] += 1

            # --- TASK 2: WRITER (Call 2 + Gate + Conditional Call 3 Repair + ORPO Pair) ---
            if "writer" in tasks:
                with state_lock:
                    writer_already_done = (train_id, "writer") in completed_keys
                if writer_already_done:
                    with state_lock:
                        stats["skipped_resumed"] += 1
                elif cached_fit_report is not None:
                    writer_msgs, target_lang, target_tone, routed_ids = build_writer_messages(
                        cached_fit_report,
                        persona,
                        kb_router=kb_router,
                        include_exemplars=include_exemplars,
                    )
                    _reserve_budget(spec, est_prompt_tokens=3200, est_completion_tokens=900)
                    try:
                        w_resp = client.complete(
                            writer_msgs,
                            temperature=0.35,
                            max_tokens=1100,
                            enable_thinking=False,
                        )
                        with state_lock:
                            w_cost = cost_tracker.record_response(spec, w_resp)
                        parsed_wl = parse_plan_and_letter(w_resp.content)
                        norm_body = normalize_german_body_typography(
                            parsed_wl.letter_body, language=target_lang, tone=target_tone
                        )
                        gate_res = _evaluate_writer_gate(
                            letter_body=norm_body,
                            profile=persona,
                            fit_report=cached_fit_report,
                            target_lang=target_lang,
                            target_tone=target_tone,
                            lt_mode=lt_mode,
                            pdf_lock=pdf_lock,
                        )

                        if gate_res.passed:
                            assistant_text = _format_plan_letter_assistant(
                                parsed_wl.plan_text, norm_body
                            )
                            with state_lock:
                                stats["writer_first_pass_ok"] += 1
                                _append_jsonl(
                                    sft_path,
                                    {
                                        "sample_id": f"{train_id}__writer",
                                        "train_id": train_id,
                                        "persona_id": persona.profile_id,
                                        "task": "writer",
                                        "archetype": archetype,
                                        "teacher": teacher_id,
                                        "teacher_license": spec.license_name,
                                        "language": target_lang,
                                        "tone": target_tone,
                                        "routed_kb_ids": routed_ids,
                                        "word_count": gate_res.word_count,
                                        "page_count": gate_res.page_count,
                                        "repaired": False,
                                        "cost_usd": round(w_cost, 6),
                                        "messages": [
                                            *writer_msgs,
                                            {"role": "assistant", "content": assistant_text},
                                        ],
                                        "created_at": datetime.now(UTC).isoformat(),
                                    },
                                )
                                completed_keys.add((train_id, "writer"))
                                stats["sft_written"]["writer"] += 1
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | writer | "
                                f"{teacher_id} | PASS 1st-try ({gate_res.word_count}w, "
                                f"{w_resp.latency_s}s)"
                            )
                        else:
                            # Gate failed -> 1 surgical Call 3 repair -> capture ORPO pair!
                            failed_codes = [
                                i.code for i in gate_res.issues if i.severity == "error"
                            ]
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | writer | "
                                f"REPAIRING {failed_codes}..."
                            )
                            repair_msgs = build_repair_messages(
                                draft_letter=norm_body,
                                gate_issues=gate_res.issues,
                                profile=persona,
                                target_language=target_lang,
                                target_tone=target_tone,
                            )
                            _reserve_budget(
                                spec, est_prompt_tokens=2600, est_completion_tokens=800
                            )
                            r_resp = client.complete(
                                repair_msgs,
                                temperature=0.15,
                                max_tokens=1000,
                                enable_thinking=False,
                            )
                            with state_lock:
                                r_cost = cost_tracker.record_response(spec, r_resp)
                            rep_body = normalize_german_body_typography(
                                parse_plan_and_letter(r_resp.content).letter_body,
                                language=target_lang,
                                tone=target_tone,
                            )
                            rep_gate = _evaluate_writer_gate(
                                letter_body=rep_body,
                                profile=persona,
                                fit_report=cached_fit_report,
                                target_lang=target_lang,
                                target_tone=target_tone,
                                lt_mode=lt_mode,
                                pdf_lock=pdf_lock,
                            )

                            if rep_gate.passed:
                                chosen_text = _format_plan_letter_assistant(
                                    parsed_wl.plan_text, rep_body
                                )
                                rejected_text = _format_plan_letter_assistant(
                                    parsed_wl.plan_text, norm_body
                                )
                                with state_lock:
                                    stats["writer_repaired_ok"] += 1
                                    # 1) Clean writer SFT row
                                    _append_jsonl(
                                        sft_path,
                                        {
                                            "sample_id": f"{train_id}__writer",
                                            "train_id": train_id,
                                            "persona_id": persona.profile_id,
                                            "task": "writer",
                                            "archetype": archetype,
                                            "teacher": teacher_id,
                                            "teacher_license": spec.license_name,
                                            "language": target_lang,
                                            "tone": target_tone,
                                            "routed_kb_ids": routed_ids,
                                            "word_count": rep_gate.word_count,
                                            "page_count": rep_gate.page_count,
                                            "repaired": True,
                                            "cost_usd": round(w_cost + r_cost, 6),
                                            "messages": [
                                                *writer_msgs,
                                                {"role": "assistant", "content": chosen_text},
                                            ],
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                    # 2) Repair SFT row
                                    _append_jsonl(
                                        sft_path,
                                        {
                                            "sample_id": f"{train_id}__repair",
                                            "train_id": train_id,
                                            "persona_id": persona.profile_id,
                                            "task": "repair",
                                            "archetype": archetype,
                                            "teacher": teacher_id,
                                            "teacher_license": spec.license_name,
                                            "language": target_lang,
                                            "tone": target_tone,
                                            "repaired_codes": failed_codes,
                                            "cost_usd": round(r_cost, 6),
                                            "messages": [
                                                *repair_msgs,
                                                {
                                                    "role": "assistant",
                                                    "content": f"<letter>\n{rep_body}\n</letter>",
                                                },
                                            ],
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                    # 3) ORPO preference pair
                                    _append_jsonl(
                                        pref_path,
                                        {
                                            "pair_id": f"{train_id}__writer_orpo",
                                            "train_id": train_id,
                                            "persona_id": persona.profile_id,
                                            "task": "writer",
                                            "archetype": archetype,
                                            "teacher": teacher_id,
                                            "language": target_lang,
                                            "tone": target_tone,
                                            "pair_category": _classify_pair_category(
                                                gate_res.issues
                                            ),
                                            "rejection_codes": failed_codes,
                                            "prompt_messages": writer_msgs,
                                            "chosen": chosen_text,
                                            "rejected": rejected_text,
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                    completed_keys.add((train_id, "writer"))
                                    stats["sft_written"]["writer"] += 1
                                    stats["sft_written"]["repair"] += 1
                                    stats["preference_pairs_written"] += 1
                                _log(
                                    f"[{idx + 1}/{len(selected_rows)}] {train_id} | writer+repair "
                                    f"| PASS+ORPO ({rep_gate.word_count}w, {r_resp.latency_s}s)"
                                )
                            else:
                                with state_lock:
                                    stats["writer_failed_both"] += 1
                                    stats["rejected_written"] += 1
                                    _append_jsonl(
                                        rej_path,
                                        {
                                            "train_id": train_id,
                                            "task": "writer",
                                            "teacher": teacher_id,
                                            "initial_codes": failed_codes,
                                            "repaired_codes": [
                                                i.code
                                                for i in rep_gate.issues
                                                if i.severity == "error"
                                            ],
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                    completed_keys.add((train_id, "writer"))
                                _log(
                                    f"[{idx + 1}/{len(selected_rows)}] {train_id} | writer | "
                                    "FAIL both passes"
                                )
                    except BudgetExceededError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        with state_lock:
                            stats["errors"] += 1
                            stats["rejected_written"] += 1
                            _append_jsonl(
                                rej_path,
                                {
                                    "train_id": train_id,
                                    "task": "writer",
                                    "teacher": teacher_id,
                                    "error": str(exc),
                                    "created_at": datetime.now(UTC).isoformat(),
                                },
                            )

            # --- TASK 3: CRITIQUE (Frozen critique.jinja on synthetic flawed CV excerpt) ---
            if "critique" in tasks:
                with state_lock:
                    critique_done = (train_id, "critique") in completed_keys
                if critique_done:
                    with state_lock:
                        stats["skipped_resumed"] += 1
                else:
                    flawed_cv = _synthesize_flawed_cv_excerpt(persona, row_rng)
                    critique_msgs = build_critique_messages(
                        doc_type="Lebenslauf",
                        draft_text=flawed_cv,
                        jd_text=jd_text,
                    )
                    _reserve_budget(spec, est_prompt_tokens=1600, est_completion_tokens=700)
                    try:
                        c_report, c_resp, _ = client.complete_json(
                            critique_msgs,
                            LLMCritiqueReport,
                            temperature=0.0,
                            max_tokens=2000,
                            retries=1,
                        )
                        with state_lock:
                            c_cost = cost_tracker.record_response(spec, c_resp)
                            if c_report.issues:
                                _append_jsonl(
                                    sft_path,
                                    {
                                        "sample_id": f"{train_id}__critique",
                                        "train_id": train_id,
                                        "persona_id": persona.profile_id,
                                        "task": "critique",
                                        "archetype": archetype,
                                        "teacher": teacher_id,
                                        "teacher_license": spec.license_name,
                                        "cost_usd": round(c_cost, 6),
                                        "messages": [
                                            *critique_msgs,
                                            {
                                                "role": "assistant",
                                                "content": c_report.model_dump_json(),
                                            },
                                        ],
                                        "created_at": datetime.now(UTC).isoformat(),
                                    },
                                )
                                stats["sft_written"]["critique"] += 1
                            else:
                                stats["rejected_written"] += 1
                                _append_jsonl(
                                    rej_path,
                                    {
                                        "train_id": train_id,
                                        "task": "critique",
                                        "teacher": teacher_id,
                                        "error": "Critique returned 0 issues on flawed CV excerpt",
                                        "created_at": datetime.now(UTC).isoformat(),
                                    },
                                )
                            completed_keys.add((train_id, "critique"))
                        if c_report.issues:
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | critique | "
                                f"{teacher_id} | OK ({len(c_report.issues)} issues, "
                                f"{c_resp.latency_s}s)"
                            )
                        else:
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | critique | "
                                "REJECT (0 issues)"
                            )
                    except BudgetExceededError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        with state_lock:
                            stats["errors"] += 1
                            stats["rejected_written"] += 1
                            _append_jsonl(
                                rej_path,
                                {
                                    "train_id": train_id,
                                    "task": "critique",
                                    "teacher": teacher_id,
                                    "error": str(exc),
                                    "created_at": datetime.now(UTC).isoformat(),
                                },
                            )
                        _log(
                            f"[{idx + 1}/{len(selected_rows)}] {train_id} | critique | "
                            f"ERR: {str(exc)[:120]}"
                        )

            # --- TASK 4: CV BULLET TAILOR (Grounded bullet rewriting) ---
            if "cv_tailor" in tasks:
                with state_lock:
                    cv_done = (train_id, "cv_tailor") in completed_keys
                if cv_done:
                    with state_lock:
                        stats["skipped_resumed"] += 1
                else:
                    target_cv_lang: Literal["de", "en"] = (
                        "de" if row["expected"]["language"] == "de" else "en"
                    )
                    cv_msgs, orig_map = build_cv_tailor_messages(
                        profile=persona,
                        jd_text=jd_text,
                        language=target_cv_lang,
                    )
                    if orig_map:
                        _reserve_budget(
                            spec, est_prompt_tokens=1800, est_completion_tokens=700
                        )
                        try:
                            payload, t_resp, _ = client.complete_json(
                                cv_msgs,
                                BulletTailoringPayload,
                                temperature=0.1,
                                max_tokens=1200,
                                retries=1,
                            )
                            # Verify EVERY tailored bullet passes deterministic grounding
                            bad_claims: list[str] = []
                            for item in payload.items:
                                for b in item.tailored_bullets:
                                    g = check_entity_grounding(b, persona)
                                    if not g.passed:
                                        bad_claims.extend(u.claim for u in g.unsupported_claims)
                            with state_lock:
                                t_cost = cost_tracker.record_response(spec, t_resp)
                                if not bad_claims and payload.items:
                                    _append_jsonl(
                                        sft_path,
                                        {
                                            "sample_id": f"{train_id}__cv_tailor",
                                            "train_id": train_id,
                                            "persona_id": persona.profile_id,
                                            "task": "cv_tailor",
                                            "archetype": archetype,
                                            "teacher": teacher_id,
                                            "teacher_license": spec.license_name,
                                            "language": target_cv_lang,
                                            "cost_usd": round(t_cost, 6),
                                            "messages": [
                                                *cv_msgs,
                                                {
                                                    "role": "assistant",
                                                    "content": payload.model_dump_json(),
                                                },
                                            ],
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                    stats["sft_written"]["cv_tailor"] += 1
                                else:
                                    stats["rejected_written"] += 1
                                    _append_jsonl(
                                        rej_path,
                                        {
                                            "train_id": train_id,
                                            "task": "cv_tailor",
                                            "teacher": teacher_id,
                                            "unsupported_claims": sorted(set(bad_claims)),
                                            "created_at": datetime.now(UTC).isoformat(),
                                        },
                                    )
                                completed_keys.add((train_id, "cv_tailor"))
                            if not bad_claims and payload.items:
                                _log(
                                    f"[{idx + 1}/{len(selected_rows)}] {train_id} | cv_tailor | "
                                    f"{teacher_id} | OK ({t_resp.latency_s}s)"
                                )
                            else:
                                _log(
                                    f"[{idx + 1}/{len(selected_rows)}] {train_id} | cv_tailor | "
                                    f"REJECT grounding={sorted(set(bad_claims))}"
                                )
                        except BudgetExceededError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            with state_lock:
                                stats["errors"] += 1
                                stats["rejected_written"] += 1
                                _append_jsonl(
                                    rej_path,
                                    {
                                        "train_id": train_id,
                                        "task": "cv_tailor",
                                        "teacher": teacher_id,
                                        "error": str(exc),
                                        "created_at": datetime.now(UTC).isoformat(),
                                    },
                                )
                            _log(
                                f"[{idx + 1}/{len(selected_rows)}] {train_id} | cv_tailor | "
                                f"ERR: {str(exc)[:120]}"
                            )
        except BudgetExceededError as exc:
            with state_lock:
                budget_stop.set()
                stats["stopped_for_budget"] = True
                stats["budget_message"] = str(exc)
        finally:
            with state_lock:
                _save_run_state(
                    out_dir,
                    cost_tracker=cost_tracker,
                    stats={**stats, "sft_written": dict(stats["sft_written"])},
                    teachers=teachers,
                    local_dry_run=local_dry_run,
                )

    if workers <= 1:
        for idx, row in enumerate(selected_rows):
            if budget_stop.is_set():
                break
            _process_one_row(idx, row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_process_one_row, idx, row)
                for idx, row in enumerate(selected_rows)
            ]
            for fut in as_completed(futures):
                fut.result()

    final_stats = {
        **stats,
        "sft_written": dict(stats["sft_written"]),
        "cost": cost_tracker.to_dict(),
    }
    _save_run_state(
        out_dir,
        cost_tracker=cost_tracker,
        stats={**stats, "sft_written": dict(stats["sft_written"])},
        teachers=teachers,
        local_dry_run=local_dry_run,
    )
    return final_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable multi-teacher synthetic data generator with hard USD budget cap."
    )
    parser.add_argument("--jds", type=Path, default=Path("data/synth/synth_jds_600.jsonl"))
    parser.add_argument("--personas", type=Path, default=Path("data/synth/personas_300.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synth/pilot_run"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(ALL_TASKS),
        default=["triage", "writer"],
    )
    parser.add_argument("--teachers", nargs="+", default=None)
    parser.add_argument("--max-cost-usd", type=float, default=2.0)
    parser.add_argument("--local-dry-run", action="store_true")
    parser.add_argument("--local-model", type=str, default="qwen3.5:9b")
    parser.add_argument("--lt-mode", choices=["off", "local", "public"], default="off")
    parser.add_argument("--include-exemplars", action="store_true")
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    teachers = (
        [args.local_model]
        if args.local_dry_run
        else (args.teachers or list(DEFAULT_OPENROUTER_TEACHERS))
    )
    summary = run_multi_teacher_synthesis(
        jds_path=args.jds,
        personas_path=args.personas,
        out_dir=args.out_dir,
        tasks=args.tasks,
        teachers=teachers,
        limit=args.limit,
        max_cost_usd=args.max_cost_usd,
        local_dry_run=args.local_dry_run,
        lt_mode=args.lt_mode,
        include_exemplars=args.include_exemplars,
        seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
