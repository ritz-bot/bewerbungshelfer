"""End-to-end 2-3 call application orchestrator (triage -> write -> gate -> conditional repair)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from bewerbung.checks.entity_grounding import GroundingReport, check_entity_grounding
from bewerbung.checks.languagetool import LanguageToolReport, LTMode, check_languagetool
from bewerbung.checks.linter import lint_letter, normalize_german_body_typography
from bewerbung.kb.router import KnowledgeRouter
from bewerbung.llm.client import LLMClient
from bewerbung.parsing.schemas import CandidateProfile, FitReport, GateIssue, GateResult
from bewerbung.pipeline.repair import run_repair
from bewerbung.pipeline.triage import run_triage
from bewerbung.pipeline.writer import resolve_target_language_and_tone, run_writer
from bewerbung.render.compiler import CompiledPDFResult, compile_anschreiben_pdf


@dataclass(slots=True)
class ApplicationPackage:
    fit_report: FitReport
    plan_text: str
    letter_body: str
    compiled_pdf: CompiledPDFResult
    gate_result: GateResult
    grounding_report: GroundingReport
    lt_report: LanguageToolReport
    routed_kb_ids: list[str] = field(default_factory=list)
    repair_triggered: bool = False
    llm_calls_made: int = 2
    total_latency_s: float = 0.0


def _evaluate_letter(
    *,
    letter_body: str,
    profile: CandidateProfile,
    fit_report: FitReport,
    target_lang: str,
    target_tone: str,
    lt_mode: LTMode,
    today: date | None,
) -> tuple[GateResult, GroundingReport, LanguageToolReport, CompiledPDFResult]:
    lint_res = lint_letter(
        letter_body,
        language=target_lang,
        tone=target_tone,  # type: ignore[arg-type]
        is_body_only=True,
    )
    grounding = check_entity_grounding(letter_body, profile)
    pdf_res = compile_anschreiben_pdf(
        profile=profile,
        parsed_jd=fit_report.parsed_jd,
        letter_body=letter_body,
        target_language=target_lang,
        today=today,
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
    combined = GateResult(
        passed=passed,
        issues=all_issues,
        word_count=lint_res.word_count,
        page_count=pdf_res.page_count,
        languagetool_errors_per_100w=lt_res.errors_per_100w,
    )
    return combined, grounding, lt_res, pdf_res


def finalize_letter_with_gate(
    *,
    fit_report: FitReport,
    plan_text: str,
    raw_letter_body: str,
    profile: CandidateProfile,
    llm_client: LLMClient,
    routed_kb_ids: list[str],
    lt_mode: LTMode = "off",
    today: date | None = None,
    out_dir: Path | None = None,
    started_at: float | None = None,
) -> ApplicationPackage:
    """Run deterministic micro-typography, Gate, optional 1-pass Call 3 repair, and PDF compile."""
    t0 = started_at if started_at is not None else time.perf_counter()
    target_lang, target_tone = resolve_target_language_and_tone(fit_report)

    letter_body = normalize_german_body_typography(
        raw_letter_body, language=target_lang, tone=target_tone
    )
    llm_calls = 2
    repair_triggered = False

    gate_res, grounding, lt_res, pdf_res = _evaluate_letter(
        letter_body=letter_body,
        profile=profile,
        fit_report=fit_report,
        target_lang=target_lang,
        target_tone=target_tone,
        lt_mode=lt_mode,
        today=today,
    )

    if not gate_res.passed:
        repair_triggered = True
        llm_calls = 3
        repaired_body, _ = run_repair(
            draft_letter=letter_body,
            gate_issues=gate_res.issues,
            profile=profile,
            llm_client=llm_client,
            target_language=target_lang,
            target_tone=target_tone,
        )
        letter_body = normalize_german_body_typography(
            repaired_body, language=target_lang, tone=target_tone
        )
        gate_res, grounding, lt_res, pdf_res = _evaluate_letter(
            letter_body=letter_body,
            profile=profile,
            fit_report=fit_report,
            target_lang=target_lang,
            target_tone=target_tone,
            lt_mode=lt_mode,
            today=today,
        )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / pdf_res.filename).write_bytes(pdf_res.pdf_bytes)
        (out_dir / f"{Path(pdf_res.filename).stem}.txt").write_text(
            pdf_res.plain_text_letter, encoding="utf-8"
        )

    return ApplicationPackage(
        fit_report=fit_report,
        plan_text=plan_text,
        letter_body=letter_body,
        compiled_pdf=pdf_res,
        gate_result=gate_res,
        grounding_report=grounding,
        lt_report=lt_res,
        routed_kb_ids=routed_kb_ids,
        repair_triggered=repair_triggered,
        llm_calls_made=llm_calls,
        total_latency_s=round(time.perf_counter() - t0, 2),
    )


def generate_application(
    *,
    jd_text: str,
    profile: CandidateProfile,
    llm_client: LLMClient,
    kb_router: KnowledgeRouter | None = None,
    user_notes: str = "",
    lt_mode: LTMode = "off",
    today: date | None = None,
    out_dir: Path | None = None,
) -> ApplicationPackage:
    """Run Call 1 (triage) -> Call 2 (plan+write) -> Gate -> optional Call 3 (repair)."""
    t0 = time.perf_counter()
    router = kb_router or KnowledgeRouter()

    # Call 1: JD Parse + Hard-Blocker Triage + Requirement->Evidence Map
    fit_report, _ = run_triage(jd_text, profile, llm_client)

    # Call 2: KB-routed Plan + Letter Body
    plan_letter, _, routed_ids = run_writer(
        fit_report,
        profile,
        llm_client,
        kb_router=router,
        user_notes=user_notes,
    )

    return finalize_letter_with_gate(
        fit_report=fit_report,
        plan_text=plan_letter.plan_text,
        raw_letter_body=plan_letter.letter_body,
        profile=profile,
        llm_client=llm_client,
        routed_kb_ids=routed_ids,
        lt_mode=lt_mode,
        today=today,
        out_dir=out_dir,
        started_at=t0,
    )
