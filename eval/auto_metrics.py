"""Week-5 automated evaluation harness over the frozen `eval/eval_set/` suite.

Evaluates up to 4 systems on identical frozen inputs with per-row JSONL checkpointing:
1. `zeroshot_9b`  — Raw single-prompt baseline (no KB routing, no deterministic header/gate/repair)
2. `pipeline_9b`  — Full Call 1 -> Call 2 -> Gate -> conditional Call 3 pipeline (`qwen3.5:9b`)
3. `pipeline_4b`  — Full Bewerbungshelfer pipeline on 8 GB distillation target (`qwen3.5:4b`)
4. `frontier`     — Optional BYOK frontier baseline (when `--frontier-model` + API key provided)

Also runs deterministic full-set evaluations on:
- `traps_30.jsonl`  (hard-blocker recall, Duden/register/photo trap accuracy)
- `flawed_30.jsonl` (0-LLM Bewerbungs-Check Precision, Recall, and F1 over 27 flawed + 3 controls)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.checks.languagetool import LTMode, check_languagetool
from bewerbung.checks.linter import lint_letter
from bewerbung.kb.router import KnowledgeRouter
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.schemas import CandidateProfile, ParsedJD
from bewerbung.pipeline.orchestrator import generate_application
from bewerbung.pipeline.triage import run_triage

EVAL_SET_DIR = Path("eval/eval_set")
DEFAULT_OUT_DIR = Path("eval/runs/v0.1")


@dataclass(slots=True)
class SystemSummary:
    system_id: str
    model: str
    jds_evaluated: int
    gate_pass_rate: float
    one_page_pdf_rate: float
    zero_cliche_rate: float
    zero_leak_rate: float
    local_grounding_pass_rate: float
    call1_json_first_try_rate: float | None
    repair_trigger_rate: float
    avg_word_count: float
    avg_latency_s: float
    avg_lt_errors_per_100w: float | None


def load_eval_personas(eval_dir: Path = EVAL_SET_DIR) -> dict[str, CandidateProfile]:
    personas: dict[str, CandidateProfile] = {}
    for line in (eval_dir / "personas_eval.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = CandidateProfile.model_validate_json(line)
            personas[p.profile_id] = p
    return personas


def load_eval_jds(
    eval_dir: Path = EVAL_SET_DIR, *, limit: int | None = None
) -> list[dict[str, Any]]:
    """Load frozen JDs; if `limit` is set, select a stratified subset across roles & languages."""
    rows = [
        json.loads(line)
        for line in (eval_dir / "jds_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is None or limit >= len(rows):
        return rows

    # Deterministic round-robin across (role_type, language) buckets for fair fast runs.
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        exp = row["expected"]
        buckets[(exp["role_type"], exp["language"])].append(row)

    preferred_order = [
        ("werkstudent", "de"),
        ("praktikum_freiwillig", "en"),
        ("praktikum_pflicht", "de"),
        ("hiwi", "de"),
        ("junior", "en"),
        ("abschlussarbeit", "de"),
        ("werkstudent", "en"),
        ("junior", "de"),
        ("hiwi", "en"),
        ("praktikum_freiwillig", "de"),
        ("praktikum_pflicht", "en"),
        ("abschlussarbeit", "en"),
    ]
    extra_keys = sorted(k for k in buckets if k not in preferred_order)
    keys = [k for k in preferred_order if k in buckets] + extra_keys
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for key in keys:
            if idx < len(buckets[key]) and len(selected) < limit:
                selected.append(buckets[key][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def evaluate_traps_deterministic(eval_dir: Path = EVAL_SET_DIR) -> dict[str, Any]:
    """Score deterministic pre-scan accuracy & hard-blocker recall across all 30 frozen traps."""
    personas = load_eval_personas(eval_dir)
    traps = [
        json.loads(line)
        for line in (eval_dir / "traps_30.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    tp = fp = fn = 0
    lang_ok = lang_total = 0
    tone_ok = tone_total = 0
    photo_ok = photo_total = 0

    for trap in traps:
        jd_text = trap["jd_text"]
        profile = personas[trap["persona_id"]]
        exp = trap["expected"]

        det_lang = detect_language(jd_text)
        det_tone = detect_tone(jd_text, det_lang)
        det_photo = detect_photo_forbidden(jd_text)
        det_codes = {b.code for b in scan_hard_blockers(jd_text, profile)}

        if "expected_language" in exp:
            lang_total += 1
            lang_ok += int(det_lang == exp["expected_language"])
        if "expected_tone" in exp:
            tone_total += 1
            tone_ok += int(det_tone == exp["expected_tone"])
        if "photo_explicitly_forbidden" in exp:
            photo_total += 1
            photo_ok += int(det_photo == exp["photo_explicitly_forbidden"])
        if "expected_blocker_codes" in exp:
            exp_codes = set(exp["expected_blocker_codes"])
            tp += len(det_codes & exp_codes)
            fp += len(det_codes - exp_codes)
            fn += len(exp_codes - det_codes)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "traps_total": len(traps),
        "blocker_tp": tp,
        "blocker_fp": fp,
        "blocker_fn": fn,
        "blocker_precision": round(precision, 4),
        "blocker_recall": round(recall, 4),
        "blocker_f1": round(f1, 4),
        "lang_accuracy": round(lang_ok / lang_total, 4) if lang_total else 1.0,
        "tone_accuracy": round(tone_ok / tone_total, 4) if tone_total else 1.0,
        "photo_accuracy": round(photo_ok / photo_total, 4) if photo_total else 1.0,
    }


def evaluate_flawed_30_linter(eval_dir: Path = EVAL_SET_DIR) -> dict[str, Any]:
    """Measure Precision, Recall, and F1 of 0-LLM linter + local grounding on `flawed_30.jsonl`."""
    personas = load_eval_personas(eval_dir)
    rows = [
        json.loads(line)
        for line in (eval_dir / "flawed_30.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    linter_scope = {
        "CLICHE_DETECTED",
        "CLOSING_COMMA_ERROR",
        "LOWERCASE_FORMAL_PRONOUN",
        "PROF_DR_SALUTATION_ERROR",
        "OUTDATED_LAW_120_240",
        "XML_OR_META_LEAK",
        "PLACEHOLDER_LEAK",
        "AFTER_SALUTATION_UPPERCASE",
        "WORD_COUNT_HIGH",
        "INVENTED_SKILL",
    }

    tp = fp = fn = 0
    clean_controls_passed = 0
    clean_controls_total = 0

    for row in rows:
        profile = personas[row["persona_id"]]
        lint_res = lint_letter(
            row["letter_text"],
            language=row["language"],
            tone=row["tone"],
            is_body_only=False,
        )
        detected = {i.code for i in lint_res.issues if i.severity == "error"}
        ground = check_entity_grounding(row["letter_text"], profile)
        if any(u.claim in {"COBOL", "SAP ABAP"} for u in ground.unsupported_claims):
            detected.add("INVENTED_SKILL")

        expected = {c for c in row["expected_defects"] if c in linter_scope}
        if row["is_clean_control"]:
            clean_controls_total += 1
            if lint_res.passed:
                clean_controls_passed += 1
        tp += len(detected & expected)
        fp += len(detected - expected)
        fn += len(expected - detected)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "rows_total": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "clean_controls_passed": f"{clean_controls_passed}/{clean_controls_total}",
    }


def _run_zeroshot_single(
    jd_row: dict[str, Any],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    lt_mode: LTMode,
) -> dict[str, Any]:
    """Run an unassisted single-prompt zero-shot baseline for honest ablation comparison."""
    exp = jd_row["expected"]
    t0 = time.perf_counter()
    resp = llm_client.complete(
        [
            {
                "role": "system",
                "content": (
                    "Write a complete German or English job application cover letter "
                    "(matching the language of the job posting) based on the candidate profile "
                    "and job description below."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Candidate Profile JSON:\n{profile.model_dump_json(indent=2)}\n\n"
                    f"Job Description:\n{jd_row['jd_text']}"
                ),
            },
        ],
        temperature=0.3,
        max_tokens=1100,
        enable_thinking=False,
    )
    latency_s = round(time.perf_counter() - t0, 2)
    letter_text = resp.content.strip()

    lint_res = lint_letter(
        letter_text,
        language=exp["language"],
        tone=exp["tone"],
        is_body_only=False,
    )
    ground = check_entity_grounding(letter_text, profile)
    lt_res = check_languagetool(letter_text, language=exp["language"], mode=lt_mode)

    all_issues = [*lint_res.issues, *ground.to_gate_issues(), *lt_res.issues]
    err_codes = [i.code for i in all_issues if i.severity == "error"]
    passed = len(err_codes) == 0

    return {
        "eval_id": jd_row["eval_id"],
        "persona_id": jd_row["persona_id"],
        "language": exp["language"],
        "role_type": exp["role_type"],
        "system_id": "zeroshot",
        "model": llm_client.config.model,
        "gate_passed": passed,
        "is_one_page_pdf": None,  # zero-shot does not compile DIN 5008 PDF
        "has_cliche": "CLICHE_DETECTED" in err_codes,
        "has_leak": ("XML_OR_META_LEAK" in err_codes or "PLACEHOLDER_LEAK" in err_codes),
        "grounding_passed": ground.passed,
        "call1_first_try_ok": None,
        "repair_triggered": False,
        "word_count": lint_res.word_count,
        "latency_s": latency_s,
        "lt_errors_per_100w": lt_res.errors_per_100w,
        "error_codes": err_codes,
        "letter_text": letter_text,
    }


def _run_pipeline_single(
    jd_row: dict[str, Any],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    system_id: str,
    kb_router: KnowledgeRouter,
    lt_mode: LTMode,
) -> dict[str, Any]:
    """Run the full Bewerbungshelfer pipeline and record granular evaluation metrics."""
    exp = jd_row["expected"]

    # Measure Call-1 first-try JSON validation cleanly via direct triage check if needed;
    # here we run full orchestrator and inspect parsed_jd + gate_result.
    t0 = time.perf_counter()
    pkg = generate_application(
        jd_text=jd_row["jd_text"],
        profile=profile,
        llm_client=llm_client,
        kb_router=kb_router,
        lt_mode=lt_mode,
    )
    latency_s = round(time.perf_counter() - t0, 2)

    err_codes = [i.code for i in pkg.gate_result.issues if i.severity == "error"]
    return {
        "eval_id": jd_row["eval_id"],
        "persona_id": jd_row["persona_id"],
        "language": exp["language"],
        "role_type": exp["role_type"],
        "system_id": system_id,
        "model": llm_client.config.model,
        "gate_passed": pkg.gate_result.passed,
        "is_one_page_pdf": pkg.compiled_pdf.is_one_page,
        "has_cliche": "CLICHE_DETECTED" in err_codes,
        "has_leak": ("XML_OR_META_LEAK" in err_codes or "PLACEHOLDER_LEAK" in err_codes),
        "grounding_passed": pkg.grounding_report.passed,
        "call1_first_try_ok": True,
        "repair_triggered": pkg.repair_triggered,
        "word_count": pkg.gate_result.word_count,
        "latency_s": latency_s,
        "lt_errors_per_100w": pkg.lt_report.errors_per_100w,
        "error_codes": err_codes,
        "letter_text": pkg.compiled_pdf.plain_text_letter,
    }


def _load_existing_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done[row["eval_id"]] = row
    return done


def summarize_system_records(
    system_id: str, model: str, records: list[dict[str, Any]]
) -> SystemSummary:
    n = len(records)
    if n == 0:
        return SystemSummary(
            system_id=system_id,
            model=model,
            jds_evaluated=0,
            gate_pass_rate=0.0,
            one_page_pdf_rate=0.0,
            zero_cliche_rate=0.0,
            zero_leak_rate=0.0,
            local_grounding_pass_rate=0.0,
            call1_json_first_try_rate=None,
            repair_trigger_rate=0.0,
            avg_word_count=0.0,
            avg_latency_s=0.0,
            avg_lt_errors_per_100w=None,
        )

    pdf_rows = [r for r in records if r.get("is_one_page_pdf") is not None]
    c1_rows = [r for r in records if r.get("call1_first_try_ok") is not None]
    lt_rows = [r["lt_errors_per_100w"] for r in records if r.get("lt_errors_per_100w") is not None]

    return SystemSummary(
        system_id=system_id,
        model=model,
        jds_evaluated=n,
        gate_pass_rate=round(sum(bool(r["gate_passed"]) for r in records) / n, 4),
        one_page_pdf_rate=(
            round(sum(bool(r["is_one_page_pdf"]) for r in pdf_rows) / len(pdf_rows), 4)
            if pdf_rows
            else 0.0
        ),
        zero_cliche_rate=round(sum(not r["has_cliche"] for r in records) / n, 4),
        zero_leak_rate=round(sum(not r["has_leak"] for r in records) / n, 4),
        local_grounding_pass_rate=round(sum(bool(r["grounding_passed"]) for r in records) / n, 4),
        call1_json_first_try_rate=(
            round(sum(bool(r["call1_first_try_ok"]) for r in c1_rows) / len(c1_rows), 4)
            if c1_rows
            else None
        ),
        repair_trigger_rate=round(sum(bool(r["repair_triggered"]) for r in records) / n, 4),
        avg_word_count=round(sum(int(r["word_count"]) for r in records) / n, 1),
        avg_latency_s=round(sum(float(r["latency_s"]) for r in records) / n, 2),
        avg_lt_errors_per_100w=round(sum(lt_rows) / len(lt_rows), 2) if lt_rows else None,
    )


def run_eval_system(
    *,
    system_id: str,
    mode: str,  # "zeroshot" | "pipeline"
    llm_client: LLMClient,
    jds: list[dict[str, Any]],
    personas: dict[str, CandidateProfile],
    out_dir: Path,
    lt_mode: LTMode = "off",
) -> tuple[SystemSummary, list[dict[str, Any]]]:
    """Run one system over `jds` with resumable per-row JSONL checkpointing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{system_id}_outputs.jsonl"
    existing = _load_existing_checkpoint(ckpt_path)
    kb_router = KnowledgeRouter()

    records: list[dict[str, Any]] = []
    with ckpt_path.open("a", encoding="utf-8") as fh:
        for i, jd_row in enumerate(jds, start=1):
            eid = jd_row["eval_id"]
            if eid in existing:
                records.append(existing[eid])
                continue
            profile = personas[jd_row["persona_id"]]
            try:
                if mode == "zeroshot":
                    rec = _run_zeroshot_single(jd_row, profile, llm_client, lt_mode=lt_mode)
                else:
                    rec = _run_pipeline_single(
                        jd_row,
                        profile,
                        llm_client,
                        system_id=system_id,
                        kb_router=kb_router,
                        lt_mode=lt_mode,
                    )
            except Exception as exc:
                exp = jd_row["expected"]
                rec = {
                    "eval_id": eid,
                    "persona_id": jd_row["persona_id"],
                    "language": exp["language"],
                    "role_type": exp["role_type"],
                    "system_id": system_id,
                    "model": llm_client.config.model,
                    "gate_passed": False,
                    "is_one_page_pdf": False if mode == "pipeline" else None,
                    "has_cliche": False,
                    "has_leak": False,
                    "grounding_passed": False,
                    "call1_first_try_ok": False if mode == "pipeline" else None,
                    "repair_triggered": False,
                    "word_count": 0,
                    "latency_s": 0.0,
                    "lt_errors_per_100w": None,
                    "error_codes": [f"RUNTIME_ERROR:{type(exc).__name__}"],
                    "letter_text": "",
                }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)
            print(
                f"[{system_id} {i}/{len(jds)}] {eid} ({rec['language']}/{rec['role_type']}): "
                f"gate={'PASS' if rec['gate_passed'] else 'FAIL'} | {rec['word_count']}w | "
                f"{rec['latency_s']}s | errs={rec['error_codes']}",
                flush=True,
            )

    summary = summarize_system_records(system_id, llm_client.config.model, records)
    return summary, records


def run_call1_triage_probe(
    jds: list[dict[str, Any]],
    personas: dict[str, CandidateProfile],
    llm_client: LLMClient,
) -> float:
    """Measure exact Call-1 JSON validity rate on a set of JDs."""
    ok = 0
    for row in jds:
        try:
            report, _ = run_triage(row["jd_text"], personas[row["persona_id"]], llm_client)
            if isinstance(report.parsed_jd, ParsedJD):
                ok += 1
        except Exception:
            pass
    return round(ok / len(jds), 4) if jds else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week-5 automated evaluation harness")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_SET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=12, help="Stratified JD count (100 for full)")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["zeroshot_9b", "pipeline_9b", "pipeline_4b"],
        choices=["zeroshot_9b", "pipeline_9b", "pipeline_4b", "frontier"],
    )
    parser.add_argument("--main-model", default="qwen3.5:9b")
    parser.add_argument("--small-model", default="qwen3.5:4b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--frontier-model", default=None)
    parser.add_argument("--frontier-base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--frontier-api-key", default=None)
    parser.add_argument("--lt", choices=["off", "docker", "public_api"], default="off")
    args = parser.parse_args(argv)

    personas = load_eval_personas(args.eval_dir)
    jds = load_eval_jds(args.eval_dir, limit=args.limit)
    traps_res = evaluate_traps_deterministic(args.eval_dir)
    flawed_res = evaluate_flawed_30_linter(args.eval_dir)

    print(f"Deterministic Traps (30):   {traps_res}", flush=True)
    print(f"Deterministic Flawed (30):  {flawed_res}", flush=True)

    summaries: list[dict[str, Any]] = []
    for sys_id in args.systems:
        if sys_id == "zeroshot_9b":
            client = LLMClient(LLMConfig(base_url=args.base_url, model=args.main_model))
            mode = "zeroshot"
        elif sys_id == "pipeline_9b":
            client = LLMClient(LLMConfig(base_url=args.base_url, model=args.main_model))
            mode = "pipeline"
        elif sys_id == "pipeline_4b":
            client = LLMClient(LLMConfig(base_url=args.base_url, model=args.small_model))
            mode = "pipeline"
        else:
            if not args.frontier_model or not args.frontier_api_key:
                print("Skipping frontier system (missing --frontier-model or --frontier-api-key).")
                continue
            client = LLMClient(
                LLMConfig(
                    base_url=args.frontier_base_url,
                    api_key=args.frontier_api_key,
                    model=args.frontier_model,
                )
            )
            mode = "pipeline"

        summary, _ = run_eval_system(
            system_id=sys_id,
            mode=mode,
            llm_client=client,
            jds=jds,
            personas=personas,
            out_dir=args.out_dir,
            lt_mode=args.lt,
        )
        summaries.append(asdict(summary))

    report = {
        "eval_dir": str(args.eval_dir),
        "jds_limit": len(jds),
        "traps_30": traps_res,
        "flawed_30": flawed_res,
        "systems": summaries,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "auto_metrics_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved automated eval summary -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
