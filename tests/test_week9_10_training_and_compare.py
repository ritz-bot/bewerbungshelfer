"""Unit & integrity tests for Weeks 9-10 Kaggle notebook, Ollama export, MODEL_CARD & compare."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from eval.compare_versions import (
    build_tech_report_markdown,
    evaluate_v1_ship_gate,
)
from training.model_card import build_model_card_markdown
from training.ollama_export import prepare_ollama_bundle, render_qwen35_modelfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_kaggle_production_notebook_json_and_every_cell_ast_valid() -> None:
    nb_path = REPO_ROOT / "training/notebooks/train_qwen35_4b_kaggle.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7

    full_code = []
    for idx, cell in enumerate(code_cells, start=1):
        raw_src = "".join(cell["source"])
        # Strip IPython shell/magic lines (`!nvidia-smi`, `%pip ...`) before Python AST check
        py_lines = [
            line
            for line in raw_src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        py_src = "\n".join(py_lines)
        ast.parse(py_src, filename=f"train_qwen35_4b_kaggle.ipynb#cell_{idx}")
        full_code.append(raw_src)

    combined = "\n".join(full_code)
    # Critical empirically verified Week-0 Kaggle guardrails MUST be present
    for required_token in (
        'CUDA_VISIBLE_DEVICES',
        "unsloth/Qwen3.5-4B",
        "train_on_responses_only",
        "ORPOTrainer",
        "_gguf",
        "mmproj",
        "<|im_start|>",
        "<think>",
    ):
        assert required_token in combined, f"Missing critical Kaggle guardrail: {required_token}"


def test_ollama_export_renders_chatml_modelfile_and_prepares_bundle(tmp_path: Path) -> None:
    mf = render_qwen35_modelfile("bewerbungshelfer-4b-Q4_K_M.gguf", temperature=0.25, num_ctx=4096)
    assert "FROM ./bewerbungshelfer-4b-Q4_K_M.gguf" in mf
    assert "<|im_start|>assistant" in mf
    assert "<think>\n\n</think>" in mf
    assert 'PARAMETER stop "<|im_end|>"' in mf
    assert "PARAMETER temperature 0.25" in mf

    fake_gguf = tmp_path / "bewerbungshelfer-4b-Q4_K_M.gguf"
    fake_gguf.write_bytes(b"GGUF_MOCK_BYTES" * 100)
    bundle = prepare_ollama_bundle(fake_gguf, model_name="bewerbungshelfer-4b")
    assert bundle.modelfile_path.exists()
    assert len(bundle.sha256) == 64
    assert bundle.create_command[:3] == ["ollama", "create", "bewerbungshelfer-4b"]

    bad_file = tmp_path / "not_a_gguf.bin"
    bad_file.write_bytes(b"123")
    with pytest.raises(ValueError, match=r"\.gguf"):
        prepare_ollama_bundle(bad_file)


def test_model_card_builds_with_baseline_and_tuned_metrics(tmp_path: Path) -> None:
    md_base = build_model_card_markdown()
    assert "license: apache-2.0" in md_base
    assert "base_model: Qwen/Qwen3.5-4B" in md_base
    assert "v0.1 pipeline_9b" in md_base
    assert "v0.1 pipeline_4b" in md_base
    assert (REPO_ROOT / "MODEL_CARD.md").exists()

    # With synthetic v1.0 summary + training_metrics.json
    v10_dir = tmp_path / "v1.0"
    v10_dir.mkdir()
    v10_sum = v10_dir / "auto_metrics_summary.json"
    v10_sum.write_text(
        json.dumps(
            {
                "systems": [
                    {
                        "system_id": "pipeline_4b",
                        "model": "bewerbungshelfer-4b",
                        "gate_pass_rate": 0.96,
                        "one_page_pdf_rate": 1.0,
                        "zero_cliche_rate": 1.0,
                        "repair_trigger_rate": 0.14,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    t_metrics = tmp_path / "training_metrics.json"
    t_metrics.write_text(
        json.dumps(
            {
                "run_tag": "sft_orpo",
                "sft_train_rows": 3200,
                "sft_val_rows": 280,
                "orpo_pairs": 950,
                "sft_train_metrics": {"train_loss": 0.41},
                "sft_eval_metrics": {"eval_loss": 0.48},
            }
        ),
        encoding="utf-8",
    )
    md_v1 = build_model_card_markdown(v10_summary_path=v10_sum, training_metrics_path=t_metrics)
    assert "v1.0 pipeline_4b" in md_v1
    assert "96.0%" in md_v1
    assert "`3200`" in md_v1


def test_compare_versions_ship_gate_and_tech_report(tmp_path: Path) -> None:
    v01_4b = {
        "gate_pass_rate": 0.6667,
        "one_page_pdf_rate": 1.0,
        "zero_cliche_rate": 1.0,
        "zero_leak_rate": 1.0,
        "repair_trigger_rate": 0.6667,
    }
    pending = evaluate_v1_ship_gate(v01_4b, None)
    assert pending.status == "PENDING_V1_EVAL"

    passing_v1 = {
        "gate_pass_rate": 0.95,
        "one_page_pdf_rate": 1.0,
        "zero_cliche_rate": 1.0,
        "zero_leak_rate": 1.0,
        "repair_trigger_rate": 0.15,
    }
    pass_verdict = evaluate_v1_ship_gate(
        v01_4b, passing_v1, v10_fact_stats={"mean_factuality": 4.45}
    )
    assert pass_verdict.status == "PASS"
    assert all(c.passed for c in pass_verdict.checks)

    failing_v1 = {**passing_v1, "gate_pass_rate": 0.78}
    fail_verdict = evaluate_v1_ship_gate(
        v01_4b, failing_v1, v10_fact_stats={"mean_factuality": 3.8}
    )
    assert fail_verdict.status == "FAIL"

    # End-to-end report generation with baseline + v1.0 + SFT-only ablation
    v10_dir = tmp_path / "v1.0"
    sft_dir = tmp_path / "v1.0_sft"
    v10_dir.mkdir()
    sft_dir.mkdir()
    (v10_dir / "auto_metrics_summary.json").write_text(
        json.dumps(
            {
                "systems": [
                    {
                        "system_id": "pipeline_4b",
                        "model": "bewerbungshelfer-4b",
                        "gate_pass_rate": 0.95,
                        "one_page_pdf_rate": 1.0,
                        "zero_cliche_rate": 1.0,
                        "zero_leak_rate": 1.0,
                        "local_grounding_pass_rate": 0.98,
                        "repair_trigger_rate": 0.15,
                        "avg_latency_s": 39.2,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (v10_dir / "judge_fact_pipeline_4b.jsonl").write_text(
        json.dumps({"grounded": True, "factuality_score": 5}) + "\n", encoding="utf-8"
    )
    (sft_dir / "auto_metrics_summary.json").write_text(
        json.dumps(
            {
                "systems": [
                    {
                        "system_id": "pipeline_4b",
                        "model": "bewerbungshelfer-4b-sft",
                        "gate_pass_rate": 0.88,
                        "one_page_pdf_rate": 1.0,
                        "zero_cliche_rate": 1.0,
                        "zero_leak_rate": 1.0,
                        "local_grounding_pass_rate": 0.92,
                        "repair_trigger_rate": 0.25,
                        "avg_latency_s": 40.5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    md = build_tech_report_markdown(
        v01_dir=REPO_ROOT / "eval/runs/v0.1",
        v10_dir=v10_dir,
        sft_only_dir=sft_dir,
    )
    assert "v1.0 SFT-Only 4B (Ablation)" in md
    assert "v1.0 SFT+ORPO 4B (Distilled)" in md
    assert "**`PASS`**" in md
    assert (REPO_ROOT / "docs/TECH_REPORT.md").exists()
