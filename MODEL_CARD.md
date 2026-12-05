---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language:
  - de
  - en
tags:
  - gguf
  - ollama
  - qlora
  - orpo
  - german
  - din-5008
  - bewerbung
  - local-first
model_name: bewerbungshelfer-4b
---

# Model Card — `bewerbungshelfer-4b` (Distilled `Qwen3.5-4B`)

*Generated on `2026-12-05` from verified Bewerbungshelfer evaluation artifacts.*

## 1. Model Summary

`bewerbungshelfer-4b` is an `Apache-2.0` QLoRA SFT + ORPO fine-tune of **`Qwen/Qwen3.5-4B`** built specifically to run **100% locally on 8 GB laptops** (~**4.55 GB** peak RAM in `Q4_K_M` GGUF via Ollama) inside the **Bewerbungshelfer** German tech job-application pipeline.

- **Base Model:** `Qwen/Qwen3.5-4B` (`Apache-2.0`)
- **Target Hardware:** 8 GB unified-memory / 8 GB RAM laptops (Apple Silicon, Linux, Windows CPU/GPU via `llama.cpp` / Ollama)
- **Trained Tasks (Frozen `v0.1.0` Prompts):** Call 1 JD Triage (`ParsedJD` JSON), Call 2 KB-routed `<plan>/<letter>` Anschreiben drafting (DE `Sie`/`Du` & EN), Call 3 surgical gate repair, German Lebenslauf critique JSON, and grounded CV bullet tailoring.
- **Data Provenance:** Trained strictly on permissive Apache-2.0 / MIT multi-teacher synthetic data (`mistral-large-2512`, `qwen3.5-122b-a10b`, `deepseek-v3.2`) filtered by deterministic norms + local `gemma4:e4b` cross-family factuality audit (zero proprietary API outputs, zero scraped copyrighted JDs — see `DATA_CARD.md`).

## 2. Training Procedure (Kaggle `T4 x2`)
- **Notebook:** `training/notebooks/train_qwen35_4b_kaggle.ipynb`
- **Stage 1 (QLoRA SFT):** 4-bit base, `r=32`, `alpha=64`, all attention + MLP projections, `max_seq_len=3072`, assistant-only masked loss (`train_on_responses_only`), 2 epochs, cosine LR `1.5e-4`.
- **Stage 2 (ORPO Alignment):** Balanced preference pairs (`<= 30%` surface formatting, `>= 70%` substantive grounding/register/length), `beta=0.1`, 1 epoch, LR `5e-6`.
- **Quantization & Template:** 16-bit merge → `Q4_K_M` GGUF + explicit Qwen3.5 ChatML `Modelfile` with empty `<think>\n\n</think>` prefill (zero thinking-token overhead).
- **Status:** Pre-training model card scaffold (training notebook & Kaggle `T4 x2` smoke test verified; re-run `python -m training.model_card --training-metrics ... --v10-summary ...` immediately after Kaggle QLoRA SFT + ORPO completes).

## 3. Evaluation on Frozen `eval/eval_set/` (SHA-256 Locked)

| System | Model | Gate Pass | 1-Page PDF | 0-Cliché | Repair Rate | Fact Judge (/5) |
|---|---|---:|---:|---:|---:|---:|
| `v0.1 zeroshot_9b` | `qwen3.5:9b` | 0.0% | 0.0% | 50.0% | 0.0% | — |
| `v0.1 pipeline_9b` | `qwen3.5:9b` | 100.0% | 100.0% | 100.0% | 16.7% | 4.33 |
| `v0.1 pipeline_4b` | `qwen3.5:4b` | 66.7% | 100.0% | 100.0% | 66.7% | 4.33 |

*(Deterministic `traps_30`: **1.000 F1**; deterministic `flawed_30`: **1.000 F1**, `3/3` clean controls.)*

## 4. Local Usage (Ollama + Bewerbungshelfer)

```bash
# 1. Package downloaded GGUF + ChatML Modelfile and import into Ollama
.venv/bin/python -m training.ollama_export --gguf ./bewerbungshelfer-4b-sft_orpo-Q4_K_M.gguf --model-name bewerbungshelfer-4b --run-create

# 2. Run 100% locally in Bewerbungshelfer CLI or Streamlit Studio
.venv/bin/bewerbungshelfer generate --jd job.txt --cv cv.pdf --out outputs/demo --model bewerbungshelfer-4b
```

## 5. Limitations & Safety Disclaimers
- **Not a standalone zero-shot writer:** Designed to run inside Bewerbungshelfer's deterministic outer loop (salutation, DIN 5008 Typst layout, linter, entity grounding).
- **Verify every claim before sending:** Local grounding checks skills, numbers, and CEFR levels deterministically, but applicants must always verify every statement before submitting.
- **Not legal advice:** Statutory § 16b (`140/280`, `20 h/week`) and § 20 (`18 months`) AufenthG references are informational only; verify permit terms with your local *Ausländerbehörde*.
