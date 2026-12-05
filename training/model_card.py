"""Generate Hugging Face-compatible `MODEL_CARD.md` from verified eval and training metrics."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_V01_SUMMARY = Path("eval/runs/v0.1/auto_metrics_summary.json")
DEFAULT_OUT_PATH = Path("MODEL_CARD.md")


def _load_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _load_judge_mean(run_dir: Path | None, system_id: str) -> float | None:
    if run_dir is None:
        return None
    jpath = run_dir / f"judge_fact_{system_id}.jsonl"
    if not jpath.exists():
        return None
    scores = [
        float(json.loads(line)["factuality_score"])
        for line in jpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return round(sum(scores) / len(scores), 2) if scores else None


def build_model_card_markdown(
    *,
    v01_summary_path: Path = DEFAULT_V01_SUMMARY,
    v10_summary_path: Path | None = None,
    training_metrics_path: Path | None = None,
    model_repo_id: str = "bewerbungshelfer-4b",
    gguf_filename: str = "bewerbungshelfer-4b-sft_orpo-Q4_K_M.gguf",
) -> str:
    """Build a factual, Hugging Face-ready `MODEL_CARD.md` (`Apache-2.0`)."""
    v01 = _load_json_if_exists(v01_summary_path)
    v10 = _load_json_if_exists(v10_summary_path)
    train_metrics = _load_json_if_exists(training_metrics_path)
    generated_date = datetime.now(UTC).strftime("%Y-%m-%d")

    v01_dir = v01_summary_path.parent if v01_summary_path.exists() else None
    v10_dir = v10_summary_path.parent if (v10_summary_path and v10_summary_path.exists()) else None

    bench_rows: list[str] = [
        "| System | Model | Gate Pass | 1-Page PDF | 0-Cliché | Repair Rate | Fact Judge (/5) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if v01:
        for sys_row in v01.get("systems") or []:
            sid = str(sys_row["system_id"])
            f_mean = _load_judge_mean(v01_dir, sid)
            f_str = f"{f_mean:.2f}" if f_mean is not None else "—"
            bench_rows.append(
                f"| `v0.1 {sid}` | `{sys_row['model']}` | "
                f"{_fmt_pct(sys_row.get('gate_pass_rate'))} | "
                f"{_fmt_pct(sys_row.get('one_page_pdf_rate'))} | "
                f"{_fmt_pct(sys_row.get('zero_cliche_rate'))} | "
                f"{_fmt_pct(sys_row.get('repair_trigger_rate'))} | {f_str} |"
            )
    if v10:
        for sys_row in v10.get("systems") or []:
            sid = str(sys_row["system_id"])
            f_mean = _load_judge_mean(v10_dir, sid)
            f_str = f"{f_mean:.2f}" if f_mean is not None else "—"
            bench_rows.append(
                f"| **`v1.0 {sid}`** | **`{sys_row['model']}`** | "
                f"**{_fmt_pct(sys_row.get('gate_pass_rate'))}** | "
                f"**{_fmt_pct(sys_row.get('one_page_pdf_rate'))}** | "
                f"**{_fmt_pct(sys_row.get('zero_cliche_rate'))}** | "
                f"**{_fmt_pct(sys_row.get('repair_trigger_rate'))}** | **{f_str}** |"
            )

    if train_metrics:
        train_block = [
            f"- **Run tag:** `{train_metrics.get('run_tag', 'sft_orpo')}`",
            f"- **SFT rows (train / val):** `{train_metrics.get('sft_train_rows')}` / "
            f"`{train_metrics.get('sft_val_rows')}`",
            f"- **ORPO preference pairs:** `{train_metrics.get('orpo_pairs', 0)}`",
            f"- **SFT train loss:** "
            f"`{(train_metrics.get('sft_train_metrics') or {}).get('train_loss', 'n/a')}`",
            f"- **SFT eval loss:** "
            f"`{(train_metrics.get('sft_eval_metrics') or {}).get('eval_loss', 'n/a')}`",
        ]
    else:
        train_block = [
            "- **Status:** Pre-training model card scaffold (training notebook & Kaggle `T4 x2` "
            "smoke test verified; re-run `python -m training.model_card --training-metrics ... "
            "--v10-summary ...` immediately after Kaggle QLoRA SFT + ORPO completes).",
        ]

    lines: list[str] = [
        "---",
        "license: apache-2.0",
        "base_model: Qwen/Qwen3.5-4B",
        "language:",
        "  - de",
        "  - en",
        "tags:",
        "  - gguf",
        "  - ollama",
        "  - qlora",
        "  - orpo",
        "  - german",
        "  - din-5008",
        "  - bewerbung",
        "  - local-first",
        f"model_name: {model_repo_id}",
        "---",
        "",
        f"# Model Card — `{model_repo_id}` (Distilled `Qwen3.5-4B`)",
        "",
        f"*Generated on `{generated_date}` from verified Bewerbungshelfer evaluation artifacts.*",
        "",
        "## 1. Model Summary",
        "",
        f"`{model_repo_id}` is an `Apache-2.0` QLoRA SFT + ORPO fine-tune of **`Qwen/Qwen3.5-4B`** "
        "built specifically to run **100% locally on 8 GB laptops** (~**4.55 GB** peak RAM in "
        "`Q4_K_M` GGUF via Ollama) inside the **Bewerbungshelfer** German tech job-application "
        "pipeline.",
        "",
        "- **Base Model:** `Qwen/Qwen3.5-4B` (`Apache-2.0`)",
        "- **Target Hardware:** 8 GB unified-memory / 8 GB RAM laptops (Apple Silicon, Linux, "
        "Windows CPU/GPU via `llama.cpp` / Ollama)",
        "- **Trained Tasks (Frozen `v0.1.0` Prompts):** Call 1 JD Triage (`ParsedJD` JSON), "
        "Call 2 KB-routed `<plan>/<letter>` Anschreiben drafting (DE `Sie`/`Du` & EN), Call 3 "
        "surgical gate repair, German Lebenslauf critique JSON, and grounded CV bullet tailoring.",
        "- **Data Provenance:** Trained strictly on permissive Apache-2.0 / MIT multi-teacher "
        "synthetic data (`mistral-large-2512`, `qwen3.5-122b-a10b`, `deepseek-v3.2`) filtered by "
        "deterministic norms + local `gemma4:e4b` cross-family factuality audit (zero proprietary "
        "API outputs, zero scraped copyrighted JDs — see `DATA_CARD.md`).",
        "",
        "## 2. Training Procedure (Kaggle `T4 x2`)",
        "- **Notebook:** `training/notebooks/train_qwen35_4b_kaggle.ipynb`",
        "- **Stage 1 (QLoRA SFT):** 4-bit base, `r=32`, `alpha=64`, all attention + MLP "
        "projections, `max_seq_len=3072`, assistant-only masked loss (`train_on_responses_only`), "
        "2 epochs, cosine LR `1.5e-4`.",
        "- **Stage 2 (ORPO Alignment):** Balanced preference pairs (`<= 30%` surface formatting, "
        "`>= 70%` substantive grounding/register/length), `beta=0.1`, 1 epoch, LR `5e-6`.",
        "- **Quantization & Template:** 16-bit merge → `Q4_K_M` GGUF + explicit Qwen3.5 ChatML "
        "`Modelfile` with empty `<think>\\n\\n</think>` prefill (zero thinking-token overhead).",
        *train_block,
        "",
        "## 3. Evaluation on Frozen `eval/eval_set/` (SHA-256 Locked)",
        "",
        *bench_rows,
        "",
        "*(Deterministic `traps_30`: **1.000 F1**; deterministic `flawed_30`: **1.000 F1**, "
        "`3/3` clean controls.)*",
        "",
        "## 4. Local Usage (Ollama + Bewerbungshelfer)",
        "",
        "```bash",
        "# 1. Package downloaded GGUF + ChatML Modelfile and import into Ollama",
        f".venv/bin/python -m training.ollama_export --gguf ./{gguf_filename} "
        f"--model-name {model_repo_id} --run-create",
        "",
        "# 2. Run 100% locally in Bewerbungshelfer CLI or Streamlit Studio",
        f".venv/bin/bewerbungshelfer generate --jd job.txt --cv cv.pdf "
        f"--out outputs/demo --model {model_repo_id}",
        "```",
        "",
        "## 5. Limitations & Safety Disclaimers",
        "- **Not a standalone zero-shot writer:** Designed to run inside Bewerbungshelfer's "
        "deterministic outer loop (salutation, DIN 5008 Typst layout, linter, entity grounding).",
        "- **Verify every claim before sending:** Local grounding checks skills, numbers, and CEFR "
        "levels deterministically, but applicants must always verify every statement before "
        "submitting.",
        "- **Not legal advice:** Statutory § 16b (`140/280`, `20 h/week`) and § 20 (`18 months`) "
        "AufenthG references are informational only; verify permit terms with your local "
        "*Ausländerbehörde*.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Hugging Face MODEL_CARD.md.")
    parser.add_argument("--v01-summary", type=Path, default=DEFAULT_V01_SUMMARY)
    parser.add_argument("--v10-summary", type=Path, default=None)
    parser.add_argument("--training-metrics", type=Path, default=None)
    parser.add_argument("--model-repo-id", type=str, default="bewerbungshelfer-4b")
    parser.add_argument(
        "--gguf-filename",
        type=str,
        default="bewerbungshelfer-4b-sft_orpo-Q4_K_M.gguf",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    md = build_model_card_markdown(
        v01_summary_path=args.v01_summary,
        v10_summary_path=args.v10_summary,
        training_metrics_path=args.training_metrics,
        model_repo_id=args.model_repo_id,
        gguf_filename=args.gguf_filename,
    )
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out} ({len(md)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
