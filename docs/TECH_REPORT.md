# Bewerbungshelfer Technical Report (`v0.1` Baseline → `v1.0` Local Distillation)

*Auto-generated on `2026-12-05` from frozen `eval/eval_set/` (`SHA256SUMS`).*

## 1. Executive Summary

Bewerbungshelfer pairs a deterministic German-application engine (DIN 5008 Form B Typst compiler, Duden salutation logic, Modified Bavarian grade converter, § 16b/§ 20 AufenthG rules, cliché/leak/register linter, and partial skill/metric/CEFR grounding) with a compact local LLM (`Qwen3.5-4B`, ~4.55 GB Q4_K_M RAM on 8 GB laptops).

- **Architecture beats raw scale:** On our frozen benchmark, raw zero-shot `qwen3.5:9b` scored **0.0%** Gate Pass (50% clichés, 5/6 Markdown leaks, page overflow), while the full Bewerbungshelfer pipeline lifted `qwen3.5:9b` to **100.0%** Gate Pass.
- **Why distill `Qwen3.5-4B`:** Untuned `qwen3.5:4b` runs in **4.55 GB** RAM (~32% faster than 9B) but dropped to **66.7%** Gate Pass with a **4× higher repair rate** (`66.7%` vs `16.7%`) and semantic/date misattributions caught by our free cross-family `gemma4:e4b` fact judge.
- **Deterministic guardrails:** `traps_30` F1 = **`1.000`**, `flawed_30` F1 = **`1.000`** (`3/3` clean controls).

## 2. Frozen Evaluation Benchmark (`eval/eval_set/`)

| System | Model | RAM (Peak) | Gate Pass | 1-Page PDF | 0-Cliché | Local Grounding | Repair Rate | Avg Latency | Fact Judge (/5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.1 Zero-Shot 9B | `qwen3.5:9b` | 7.53 GB | 0.0% | 0.0% | 50.0% | 100.0% | 0.0% | 36.9s | — |
| v0.1 Pipeline 9B | `qwen3.5:9b` | 7.53 GB | 100.0% | 100.0% | 100.0% | 100.0% | 16.7% | 73.0s | 4.33 |
| v0.1 Untuned 4B | `qwen3.5:4b` | 4.55 GB | 66.7% | 100.0% | 100.0% | 83.3% | 66.7% | 49.4s | 4.33 |

## 3. Distillation Impact (`v1.0` Pending Kaggle Fine-Tune)

Run after exporting `bewerbungshelfer-4b` from Kaggle `T4 x2`:
```bash
.venv/bin/python -m eval.auto_metrics --systems pipeline_4b --small-model bewerbungshelfer-4b --out-dir eval/runs/v1.0 --limit 100
.venv/bin/python -m eval.judge --mode fact --outputs eval/runs/v1.0/pipeline_4b_outputs.jsonl --out eval/runs/v1.0/judge_fact_pipeline_4b.jsonl
.venv/bin/python -m eval.compare_versions --v01-dir eval/runs/v0.1 --v10-dir eval/runs/v1.0 --out docs/TECH_REPORT.md
```

## 4. `v1.0` Release Ship Gate: **`PENDING_V1_EVAL`**

- Ship gate criteria locked (`Gate Pass >= 90%`, `1-Page PDF = 100%`, `0% Clichés / Leaks`, `Repair Rate < 66.7%`, `Fact Judge >= 4.20/5.0`); awaiting `eval/runs/v1.0/` results.

## 5. Reproducibility & Licensing
- **Code:** `Apache-2.0` | **KB & Synthetic Dataset:** `CC-BY-4.0` | **Model Weights:** `Apache-2.0` (`Qwen/Qwen3.5-4B` base, Apache-2.0/MIT teachers only).
- **Zero Telemetry & § 44b Compliance:** 100% offline local inference via Ollama; zero third-party scraped JDs retained (`data/raw/` purged immediately after metadata extraction).
