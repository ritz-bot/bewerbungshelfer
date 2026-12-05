# Bewerbungshelfer

Open-source, local-first German tech job-application assistant for international students and non-EU graduates applying to **Werkstudent**, **Praktikum**, **HiWi / Abschlussarbeit**, and entry-level tech roles (AI/ML, Software Engineering, Data Science) in Germany.

> **Current Status:** **Curated Multi-Teacher Dataset Ready for Kaggle `Qwen3.5-4B` Training** — `93/93 pytest` passing, `0 ruff` errors, 4-tab Editorial Streamlit Studio, CLI (`generate`, `check`, `parse-cv`, `grade`, `cv`), frozen copyright-clean eval set (`SHA256SUMS`), frozen `v0.1.0` canonical prompts, complete **26 KB norms + 8 gold exemplars**, **562** derived live market records (`data/raw/` purged per § 44b UrhG), **300** verified training personas, **600** copyright-clean synthetic JDs (0% eval leakage), **`$4.49`** 3-teacher Apache-2.0/MIT bulk synthesis (`2,761` OpenRouter calls) + €0 local `gemma4:e4b` cross-family curation (**`2,504` SFT** [`2,312 train / 192 val`] + **`320` balanced ORPO pairs** [`99.4%` substantive]), production Kaggle `T4 x2` QLoRA SFT + ORPO notebook (`train_qwen35_4b_kaggle.ipynb`, `MAX_SEQ_LEN=6144`), local Ollama export (`ollama_export.py`, `num_ctx=8192`), `v0.1` vs `v1.0` comparison & Ship Gate (`compare_versions.py`), plus [`DATA_CARD.md`](./DATA_CARD.md), [`MODEL_CARD.md`](./MODEL_CARD.md), and [`docs/TECH_REPORT.md`](./docs/TECH_REPORT.md). Next up: **Kaggle `T4 x2` QLoRA+ORPO run → `v0.1` vs `v1.0` frozen eval → `v1.0.0` Public Launch!**

---

## Documentation Hub

| Document | Contents |
|---|---|
| [`PLAN.md`](./PLAN.md) | Master technical specification, German norms, dataset/training strategy, evaluation gates, and `VERIFY-1..12` audit log |
| [`ROADMAP.md`](./ROADMAP.md) | Session-by-session 12-week (~137 h) solo execution guide with exit gates & fallbacks |
| [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) | System architecture: Call 0→1→2→Gate→3 flow, deterministic vs LLM split, KB routing, honest fact-checking |
| [`docs/DECISIONS.md`](./docs/DECISIONS.md) | **15 Architecture Decision Records (ADRs)** documenting *why* each design/model/legal choice beat alternatives |
| [`docs/PROGRESS_LOG.md`](./docs/PROGRESS_LOG.md) | Chronological engineering log of live bugs caught, fixes, and measurements |
| [`eval/eval_set/README.md`](./eval/eval_set/README.md) | Frozen copyright-clean held-out evaluation suite (`28 personas`, `100 JDs`, `30 traps`, `30 flawed/controls`, `SHA256SUMS`) |
| [`eval/v0.1_report.md`](./eval/v0.1_report.md) | **`v0.1.0` 3-System Eval Report**, `gemma4:e4b` cross-family fact audit & Fine-Tuning Decision Gate |
| [`eval/bakeoff/results.md`](./eval/bakeoff/results.md) | 120-generation Week-0 local model bake-off results on Apple M2 Pro (16 GB) |
| [`PRIVACY.md`](./PRIVACY.md) | Zero-telemetry local-first guarantee, BYOK disclosure, and legal/accuracy disclaimers |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Non-coder Markdown KB PR guide + Python dev workflow |
| [`docs/HF_SPACE_DEPLOY.md`](./docs/HF_SPACE_DEPLOY.md) | Free CPU Hugging Face Space setup (0-LLM tools + BYOK with zero embedded keys) |
| [`DATA_CARD.md`](./DATA_CARD.md) | Hugging Face Dataset Card (`CC-BY-4.0`): § 44b compliance, permissive teachers, distributions & anti-leakage |
| [`MODEL_CARD.md`](./MODEL_CARD.md) | Hugging Face Model Card (`Apache-2.0`): `Qwen3.5-4B` QLoRA SFT + ORPO specs, RAM footprint & local Ollama usage |
| [`docs/TECH_REPORT.md`](./docs/TECH_REPORT.md) | Automated `v0.1` vs `v1.0` benchmark comparison, ablation table & `v1.0` Ship Gate verdict |
| [`CHANGELOG.md`](./CHANGELOG.md) | Versioned project changelog |

---

## Week-0 Model Bake-Off Summary (Apple M2 Pro, 16 GB)

30 prompts per model (5 Bundesagentur DE + 5 Arbeitnow EN/DACH JDs × 3 international student personas):

| Model | Call-1 JSON 1st-Try | Avg tok/s | Peak Mem (GB) | 250–450w Fit | Cliché Hits | `MfG,` Comma Bug | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen3.5:9b`** | 73.3% | 17.0 | 7.53 | **30/30 (100%)** | **0/30 (0%)** | **0/30 (0%)** | **Main Model (16 GB / v0.1)** |
| **`qwen3.5:4b`** | 73.3% | 29.0 | **4.55** | 28/30 (93%) | 3/30 (10%) | **0/30 (0%)** | **8 GB Distillation Target (`v1.0`)** |
| **`gemma4:e4b`** | **100.0%** | **32.0** | 8.92 | 26/30 (87%) | 11/30 (37%) | 21/30 (70%) | **16 GB Runner-Up / Local Fact Judge** |
| `ministral-3:8b` | 36.7% | 17.2 | 5.26 | 28/30 (93%) | 26/30 (87%) | 30/30 (100%) | **Eliminated** |

---

## Quickstart (Web UI, CLI & Development)

```bash
uv sync --dev
.venv/bin/pytest -v
.venv/bin/ruff check src data_pipeline eval tests app training

# Launch the 4-tab local-first Streamlit Web App
.venv/bin/streamlit run app/streamlit_app.py

# Or generate a 1-page DIN 5008 Form B PDF directly via CLI (Ollama default: qwen3.5:9b)
.venv/bin/bewerbungshelfer generate \
  --jd path/to/job.txt \
  --cv path/to/cv.pdf \
  --out outputs/demo \
  --model qwen3.5:9b

# Zero-LLM utilities (no Ollama needed)
.venv/bin/bewerbungshelfer check --letter path/to/anschreiben.txt
.venv/bin/bewerbungshelfer parse-cv --cv path/to/cv.pdf --ats-only
.venv/bin/bewerbungshelfer grade --score 8.1 --max 10 --min 5
```

### Run the Week-0 Kaggle `T4 x2` Smoke Test
Upload [`training/notebooks/smoke_test_kaggle.ipynb`](./training/notebooks/smoke_test_kaggle.ipynb) to Kaggle (**Accelerator:** `GPU T4 x2`, **Internet:** `On`) and click **Run All** to verify `unsloth/Qwen3.5-4B` QLoRA → merge → `Q4_K_M` GGUF export end-to-end.

---

## Implemented Modules (Through Weeks 9–10)

- `config/rules.yaml` — Externalized § 16b (`140/280`) & § 20 (`18 mo`) AufenthG rules, DIN 5008 bounds, banned clichés, outdated-law patterns.
- `knowledge/` (`CC-BY-4.0`) — **26** YAML-tagged German norm/phrase/work-rule docs + **8** independent linter-verified gold exemplar bodies.
- `eval/eval_set/` & `eval/` — Frozen copyright-clean benchmark (`28 personas`, `100 JDs`, `30 traps`, `30 flawed/control letters`, `SHA256SUMS` locked in CI) + `auto_metrics.py`, cross-family `gemma4:e4b` `judge.py`, `calibrate.py`, and `v0.1_report.md`.
- `src/bewerbung/parsing/` — Canonical Pydantic v2 schemas (`schemas.py`) + `pymupdf` CV text/hyperlink extraction, ATS check & SHA-256 cached Call-0 parser (`cv_parser.py`).
- `src/bewerbung/llm/` — OpenAI-compatible client (`client.py`, loopback proxy-safe, `reasoning_effort="none"`, JSON retry) + stateful `<plan>/<letter>` stream parser (`structured.py`).
- `src/bewerbung/kb/router.py` — Deterministic YAML metadata router + `rank-bm25` lexical search.
- `src/bewerbung/prompts/*.jinja` — 5 **frozen `v0.1.0`** canonical task prompts (`profile_extract`, `triage`, `writer`, `repair`, `critique`).
- `src/bewerbung/utils/` — `salutation.py` (Duden/DIN 5008 `Prof.`/`Dr.` & gender-safe rules), `grade_conversion.py` (Modified Bavarian Formula with explicit `N_min`), `pdf_bundler.py` (Separate ATS ZIP vs Merged `Bewerbungsmappe.pdf`).
- `src/bewerbung/checks/` — `linter.py`, `blockers.py`, `entity_grounding.py`, `languagetool.py`.
- `src/bewerbung/render/` — Offline DIN 5008 Form B `anschreiben.typ` + single-column ATS `lebenslauf.typ`, bundled OFL Inter fonts (`fonts/`), and 1-page PDF compiler (`compiler.py`).
- `src/bewerbung/pipeline/` & `src/bewerbung/cli.py` — Full 2–3 call orchestrator (`triage`, `writer`, `repair`, `orchestrator`), Lebenslauf audit & grounded bullet tailoring (`critique.py`), and `bewerbungshelfer` CLI (`generate`, `check`, `parse-cv`, `grade`, `cv`).
- `app/streamlit_app.py` — 4-tab Editorial Streamlit Studio (Job Fit & Triage · Anschreiben Studio + Live A4 PDF · 0-LLM `Bewerbungs-Check` · Lebenslauf & ATS Studio).
- `data_pipeline/` — `ba_collector.py`, `arbeitnow_collector.py`, `tdm_compliance.py`, `purge_raw_jds.py`, `defect_injector.py`, `derive_and_purge.py`, `personas.py` (300 verified personas), `synth_jds.py` (600 copyright-clean JDs), `multi_teacher.py` (Apache-2.0/MIT 3-teacher rotator + hard USD cap), `filter_and_pairs.py` (Gate + local `gemma4:e4b` fact judge + cosine dedup `< 0.85` + `<= 30%` surface ORPO balancer + spot-check exporter), and `data_card.py` → `DATA_CARD.md`.
- `training/` & `eval/compare_versions.py` — Production Kaggle `T4 x2` QLoRA SFT + ORPO notebook (`training/notebooks/train_qwen35_4b_kaggle.ipynb`), local Ollama GGUF packager (`training/ollama_export.py`), Hugging Face `MODEL_CARD.md` generator (`training/model_card.py`), and `v0.1` vs `v1.0` Ship Gate report generator (`eval/compare_versions.py` → `docs/TECH_REPORT.md`).

---

## Attribution & Licenses

- **Code:** Apache-2.0 (`LICENSE`)
- **Knowledge Base & Exemplars (`knowledge/`):** CC-BY-4.0 (`knowledge/LICENSE`)
- Job posting metadata/testing uses the public [Arbeitnow.com](https://www.arbeitnow.com/) Job Board API and the Bundesagentur für Arbeit Jobsuche API with § 44b UrhG `robots.txt`/TDM opt-out checks. Raw third-party job descriptions are never committed or redistributed and are purged after extraction.
