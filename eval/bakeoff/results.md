# Week-0 Model Bake-Off Results

**Hardware:** Apple M2 Pro, 16 GB Unified Memory (Ollama 0.40.19, `reasoning_effort="none"`)  
**Dataset:** 10 balanced real JDs (5 Bundesagentur DE + 5 Arbeitnow EN/DACH) × 3 starter personas = **30 prompts per model** (120 generations total).

## Quantitative Summary

| Model | Prompts | Call-1 JSON 1st-Try | Avg tok/s | Peak Mem (GB) | 250–450w Fit | Cliché Hits | `MfG,` Comma Bug | LT Errors/100w | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`qwen3.5:9b`** | 30 | 73.3% | 17.0 | 7.53 | **30/30 (100%)** | **0/30 (0%)** | **0/30 (0%)** | _pending LT_ | **Main (16 GB) Winner** |
| **`qwen3.5:4b`** | 30 | 73.3% | 29.0 | **4.55** | 28/30 (93%) | 3/30 (10%) | **0/30 (0%)** | _pending LT_ | **Small (8 GB) Distillation Target** |
| **`gemma4:e4b`** | 30 | **100.0%** | **32.0** | 8.92 | 26/30 (87%) | 11/30 (37%) | 21/30 (70%) | _pending LT_ | **Strong 16 GB Runner-Up (Best JSON & Grounding)** |
| `ministral-3:8b` | 30 | 36.7% | 17.2 | 5.26 | 28/30 (93%) | 26/30 (87%) | 30/30 (100%) | _pending LT_ | **Eliminated** |

## Qualitative Findings from Sample Inspection

1. **`qwen3.5:9b` (Selected Main Model for v0.1 Prompted Pipeline):**
   - Cleanest, most idiomatic formal German prose (0 clichés, 0 closing-comma bugs, 100% length compliance, correct DIN number/grade formatting `1,9` / `32 %`, lowercase after salutation comma).
   - Validated our pipeline architecture: hallucinated a fake company email in the header and defaulted to German on an English posting when language was not explicitly forced — both eliminated by Week-1/2 deterministic header generation + language routing.
2. **`qwen3.5:4b` (Selected 8 GB Laptop Distillation Target):**
   - **Only model fitting comfortably on 8 GB student laptops (`4.55 GB` peak memory vs `8.92 GB` for `gemma4:e4b`)** while running at `29.0 tok/s`.
   - Zero closing-comma bugs and low cliché rate (10%), but exhibited classic small-model grounding errors (confusing `expected_graduation` with `earliest_start_date`, inventing unstated skills like *"Netzwerkbetreuung"*) — confirming strong ROI for Week-9 QLoRA SFT + ORPO distillation.
3. **`gemma4:e4b` (Notable Discovery — 16 GB Fast/JSON Leader):**
   - **100.0% (30/30) Call-1 JSON first-try pass rate** and **fastest inference (`32.0 tok/s`)**, with the cleanest factual faithfulness and proper EN switching on English JDs.
   - Confirmed our Per-Layer Embeddings RAM prediction: **8.92 GB peak memory** (higher than `qwen3.5:9b`), disqualifying it for 8 GB laptops, though it remains a compelling secondary 16 GB candidate (e.g., for Call-1 JSON triage or optional 16 GB distillation).
4. **`ministral-3:8b` (Disqualified):**
   - Lowest JSON reliability (`36.7%`), highest clichés (`87%`), `100%` `Mit freundlichen Grüßen,` comma errors, and leaked markdown bolding + `[Company Address]` placeholders.

## Remaining Week-0 Sign-Off Items
- [x] **Kaggle `T4 x2` 10-step Unsloth → merge → `Q4_K_M` GGUF smoke test PASSED on `unsloth/Qwen3.5-4B`!** (2026-12-04: 21.2M LoRA params, loss `2.79 → 0.26` in 47 s, 16-bit merge in 46 s, exported `Qwen3.5-4B.Q4_K_M.gguf` cleanly into `/kaggle/working/gguf_smoke_gguf/` with prebuilt `llama.cpp`.)
- [ ] Optional: run LanguageTool Docker over `eval/bakeoff/blind_packet.json` to populate `LT Errors/100w`.
- [ ] Send native German rater outreach messages (target: 3 confirmed raters by Week 5).
