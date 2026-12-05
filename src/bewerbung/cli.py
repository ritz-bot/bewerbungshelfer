"""CLI entry point for Bewerbungshelfer (`generate`, `check`, `parse-cv`, `grade`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bewerbung import __version__
from bewerbung.checks.linter import lint_letter
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.cv_parser import extract_cv_text, parse_cv_to_profile
from bewerbung.pipeline.critique import audit_lebenslauf_deterministic
from bewerbung.pipeline.orchestrator import generate_application
from bewerbung.render.compiler import compile_lebenslauf_pdf
from bewerbung.utils.grade_conversion import convert_bavarian_grade


def _cmd_generate(args: argparse.Namespace) -> int:
    jd_text = args.jd.read_text(encoding="utf-8")
    cfg = LLMConfig.from_env()
    if args.model:
        cfg.model = args.model
    if args.base_url:
        cfg.base_url = args.base_url
    client = LLMClient(cfg)

    profile, cv_ext, from_cache = parse_cv_to_profile(args.cv, client)
    if cv_ext.ats_warnings:
        print("ATS CV Warnings:")
        for w in cv_ext.ats_warnings:
            print(f"  [!] {w}")
    cache_tag = "cached/structured" if from_cache else "parsed via Call 0"
    print(f"Profile: {profile.full_name} ({profile.city}, DE={profile.german_level}) [{cache_tag}]")

    pkg = generate_application(
        jd_text=jd_text,
        profile=profile,
        llm_client=client,
        user_notes=args.notes or "",
        lt_mode=args.lt,
        out_dir=args.out,
    )

    jd = pkg.fit_report.parsed_jd
    print(f"\n=== Fit Report: {jd.role_title} @ {jd.company} ===")
    print(
        f"Role: {jd.role_type} | Lang: {jd.language} | Tone: {jd.tone} | "
        f"Fit: {pkg.fit_report.overall_fit.upper()} ({pkg.fit_report.recommended_action})"
    )
    if jd.hard_blockers:
        print("Hard Blockers / Warnings:")
        for b in jd.hard_blockers:
            print(f"  [{b.severity.upper()}] {b.code}: {b.message}")
    else:
        print("Hard Blockers: None detected.")

    print(f"\nKB Docs Routed: {', '.join(pkg.routed_kb_ids)}")
    print(
        f"Gate: {'PASS' if pkg.gate_result.passed else 'FAIL'} | "
        f"Words: {pkg.gate_result.word_count} | Pages: {pkg.compiled_pdf.page_count} | "
        f"Calls: {pkg.llm_calls_made} (repair={pkg.repair_triggered}) | "
        f"Time: {pkg.total_latency_s:.1f}s"
    )
    if pkg.gate_result.issues:
        print("Gate Issues:")
        for issue in pkg.gate_result.issues:
            print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
    print(f"Grounding: {pkg.grounding_report.disclaimer}")
    print(f"\nSaved DIN 5008 PDF: {args.out / pkg.compiled_pdf.filename}")
    print(f"Saved Plain Text:   {args.out / (Path(pkg.compiled_pdf.filename).stem + '.txt')}")
    return 0 if pkg.gate_result.passed else 2


def _cmd_check(args: argparse.Namespace) -> int:
    text = args.letter.read_text(encoding="utf-8")
    res = lint_letter(
        text,
        language=args.language,
        tone=args.tone,
        is_body_only=args.body_only,
    )
    status = "PASS" if res.passed else "FAIL"
    print(f"Bewerbungs-Check: {status} ({res.word_count} words)")
    for issue in res.issues:
        print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
    return 0 if res.passed else 1


def _cmd_parse_cv(args: argparse.Namespace) -> int:
    ext = extract_cv_text(args.cv)
    print(
        f"ATS Parse Check: {'OK' if ext.ats_ok else 'WARNINGS'} | "
        f"Pages: {ext.page_count} | Chars: {ext.char_count}"
    )
    for w in ext.ats_warnings:
        print(f"  [!] {w}")
    if args.ats_only:
        print("\n--- Extracted Preview (first 600 chars) ---")
        print(ext.raw_text[:600])
        return 0

    cfg = LLMConfig.from_env()
    if args.model:
        cfg.model = args.model
    profile, _, cached = parse_cv_to_profile(args.cv, LLMClient(cfg), force_refresh=args.force)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote profile JSON to {args.out} (cached={cached})")
    else:
        print(profile.model_dump_json(indent=2))
    return 0


def _cmd_grade(args: argparse.Namespace) -> int:
    res = convert_bavarian_grade(args.score, n_max=args.max, n_min=args.min)
    print(
        f"German Grade: {res.german_formatted} ({res.classification_de}) "
        f"[from {res.original_grade} on {res.n_min}..{res.n_max}]"
    )
    print(res.disclaimer)
    return 0


def _cmd_cv(args: argparse.Namespace) -> int:
    cfg = LLMConfig.from_env()
    if args.model:
        cfg.model = args.model
    profile, ext, _ = parse_cv_to_profile(args.cv, LLMClient(cfg))
    audit = audit_lebenslauf_deterministic(
        profile, raw_cv_text=ext.raw_text, photo_forbidden=args.no_photo
    )
    print(
        f"Lebenslauf Audit: {'PASS' if audit.passed else 'WARNINGS'} | "
        f"Findings: {len(audit.findings)}"
    )
    for finding in audit.findings:
        print(f"  [{finding.severity.upper()}] {finding.code}: {finding.message}")
        print(f"     Fix: {finding.suggested_fix}")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        res = compile_lebenslauf_pdf(profile=profile, language=args.language)
        out_file = args.out / res.filename
        out_file.write_bytes(res.pdf_bytes)
        print(f"Saved ATS Typst CV ({res.page_count}p): {out_file}")
    return 0 if audit.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bewerbungshelfer",
        description="Open-source German tech job-application assistant",
    )
    parser.add_argument("--version", action="version", version=f"bewerbungshelfer {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_gen = sub.add_parser("generate", help="Run triage -> plan+letter -> gate -> 1-page PDF")
    p_gen.add_argument("--jd", type=Path, required=True, help="Path to job description text file")
    p_gen.add_argument("--cv", type=Path, required=True, help="Path to CV PDF or profile YAML/JSON")
    p_gen.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    p_gen.add_argument("--model", default=None, help="Override Ollama/LLM model name")
    p_gen.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL")
    p_gen.add_argument("--notes", default="", help="Optional user focus notes")
    p_gen.add_argument("--lt", choices=["off", "docker", "public_api"], default="off")
    p_gen.set_defaults(func=_cmd_generate)

    p_chk = sub.add_parser("check", help="Instant 0-LLM German norms & cliché linter")
    p_chk.add_argument("--letter", type=Path, required=True)
    p_chk.add_argument("--language", choices=["de", "en"], default="de")
    p_chk.add_argument(
        "--tone",
        choices=["sie", "du", "english_formal", "english_casual"],
        default="sie",
    )
    p_chk.add_argument("--body-only", action="store_true")
    p_chk.set_defaults(func=_cmd_check)

    p_cv = sub.add_parser("parse-cv", help="ATS PDF parse check + optional Call-0 JSON extraction")
    p_cv.add_argument("--cv", type=Path, required=True)
    p_cv.add_argument("--out", type=Path, default=None)
    p_cv.add_argument("--ats-only", action="store_true")
    p_cv.add_argument("--model", default=None)
    p_cv.add_argument("--force", action="store_true")
    p_cv.set_defaults(func=_cmd_parse_cv)

    p_gr = sub.add_parser("grade", help="Convert foreign grade via Modified Bavarian Formula")
    p_gr.add_argument("--score", type=float, required=True)
    p_gr.add_argument("--max", type=float, required=True)
    p_gr.add_argument("--min", type=float, required=True)
    p_gr.set_defaults(func=_cmd_grade)

    p_cv_audit = sub.add_parser("cv", help="Run German Lebenslauf audit & compile ATS Typst CV")
    p_cv_audit.add_argument("--cv", type=Path, required=True, help="CV PDF or profile YAML/JSON")
    p_cv_audit.add_argument("--out", type=Path, default=None, help="Output folder for ATS CV PDF")
    p_cv_audit.add_argument("--language", choices=["de", "en"], default="de")
    p_cv_audit.add_argument("--no-photo", action="store_true")
    p_cv_audit.add_argument("--model", default=None)
    p_cv_audit.set_defaults(func=_cmd_cv)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
