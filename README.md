# Bewerbungshelfer

[![CI](https://github.com/ritz-bot/bewerbungshelfer/actions/workflows/ci.yml/badge.svg)](https://github.com/ritz-bot/bewerbungshelfer/actions/workflows/ci.yml)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20%26%20Weights-Apache--2.0-blue.svg)](./LICENSE)
[![KB & Dataset License: CC-BY-4.0](https://img.shields.io/badge/KB%20%26%20Dataset-CC--BY--4.0-green.svg)](./knowledge/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Privacy: 100% Local-First](https://img.shields.io/badge/Privacy-100%25%20Local--First-1E3A5F.svg)](./PRIVACY.md)

**Open-source, 100% local-first German tech job-application assistant** built for international students and non-EU graduates applying to **Werkstudent**, **Praktikum** (*Pflicht-* & *freiwillig*), **HiWi / Abschlussarbeit**, and **Junior SWE / AI / ML / Data Science** roles in Germany.

> **Current Status:** Full application stack, deterministic engine, 4-tab Editorial Streamlit Studio, CLI, frozen eval suite (`93/93 pytest` passing, `0 ruff` errors), and curated multi-teacher training dataset (**`2,504` SFT + `320` balanced ORPO pairs**, total synthesis cost **`$4.49`**) are complete. Next milestone: **Kaggle `T4 x2` QLoRA SFT + ORPO fine-tuning of `Qwen3.5-4B` → `v0.1` vs `v1.0` frozen eval → `v1.0.0` Public Weights & Space Launch.**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Project Objective](#2-project-objective)
3. [How We Built the Solution (Architecture & Pipeline)](#3-how-we-built-the-solution-architecture--pipeline)
4. [How to Use Bewerbungshelfer](#4-how-to-use-bewerbungshelfer)
5. [Measured Benchmarks & Curated Dataset Metrics](#5-measured-benchmarks--curated-dataset-metrics)
6. [Repository Structure & Documentation Hub](#6-repository-structure--documentation-hub)
7. [Privacy, Legal Compliance & Licenses](#7-privacy-legal-compliance--licenses)

---

## 1. Problem Statement

International students and non-EU graduates applying for technical roles in Germany face a distinct set of failure modes that generic English-centric LLM chatbots routinely make worse:

- **Invisible German Formal & Register Traps:** Generic prompts routinely violate German hiring conventions — writing *"Sehr geehrte Frau Prof. Dr. Schmidt"* instead of Duden-correct *"Sehr geehrte Frau Professor Schmidt"*, putting a comma after *"Mit freundlichen Grüßen"*, mixing `Du` and `Sie` registers, injecting US-style hype clichés (*"passionate rockstar"*, *"hiermit bewerbe ich mich"*), or overflowing onto a second PDF page outside **DIN 5008 Form B**.
- **Outdated German Work-Permit & Academic Rules:** LLMs trained on pre-2024 web text still cite the obsolete **`120 full / 240 half days`** student work limit (updated in March 2024 under **§ 16b AufenthG** to **`140 full / 280 half days`** or **`20 h/week`**), confuse *Pflichtpraktikum* (exempt from the 140-day cap) with *freiwilliges Praktikum*, misframe **§ 20 AufenthG** (18-month graduate job-seeker permit → EU Blue Card transition), or fail to catch hard blockers (e.g., mandatory C1 German, on-site location mismatch, or `< 6 months` remaining study) before an applicant wastes hours writing.
- **CV Fabrication & Hallucination Risk:** Standard chatbots frequently invent required JD tools (e.g., claiming production Kubernetes or C1 German absent from the candidate's CV) or misattribute metrics across unrelated projects.
- **Severe PII Privacy Concerns:** Job applications contain a candidate's most sensitive personal data — full CV, address, university grades, visa/residence-permit status, and career gaps. Pasting this into commercial cloud chatbots exposes private applicant data with no local-only guarantee.
- **Hardware Accessibility:** Many students own **8 GB RAM laptops** where 9B+ local models lag or swap heavily — yet untuned 4B models fail deterministic German hiring checks at high rates (`66.7%` repair rate on our frozen `v0.1` eval).

---

## 2. Project Objective

Build a **reproducible, transparent, end-to-end local-first AI engineering system** that achieves four concrete goals:

1. **Deterministic Safety Before Generation:** Enforce German hiring norms, Duden salutations, Modified Bavarian grade conversions (`N_min` explicit), hard-blocker detection, single-column ATS CV checks, entity grounding (`0` invented skills/metrics/CEFR), and strict **1-page DIN 5008 Typst PDF** compilation programmatically in Python — never trusting an LLM alone for rules code can verify with 100% precision.
2. **8 GB Laptop Local-First Viability:** Distill multi-teacher German/English application expertise from giant Apache-2.0/MIT open-weight models (`DeepSeek V3.2`, `Qwen3.5-122B`, `Mistral Large 3`) into a compact **`Qwen3.5-4B` (`Q4_K_M` GGUF)** model that runs 100% offline via Ollama with zero telemetry.
3. **Radical Grounding & Honesty:** Guarantee zero fabricated experience, surface requirement-to-evidence gaps transparently before drafting, and provide honest partial-grounding UI highlighting with explicit scope disclaimers.
4. **Legally Clean Open-Source Engineering:** Keep all code and distilled weights **`Apache-2.0`**, all German norm docs/exemplars and synthetic training datasets **`CC-BY-4.0`**, enforce German **§ 44b UrhG** TDM hygiene (zero raw third-party job descriptions stored or redistributed), and lock a **SHA-256 frozen held-out eval suite** so every claim is auditable.

---

## 3. How We Built the Solution (Architecture & Pipeline)

### System Architecture

```mermaid
flowchart TD
    CV["Candidate CV (PDF / YAML / JSON)"] --> C0["Call 0: pymupdf ATS Check + SHA-256 Cached Profile JSON"]
    JD["Target Job Description (DE / EN)"] --> PRE["0-LLM Pre-Scan: Language, Du/Sie, Photo Ban, Hard Blockers"]
    C0 --> C1["Call 1: Structured Triage & Requirement-to-Evidence Map"]
    PRE --> C1
    C1 --> KB["Deterministic KB Metadata Router (26 Norms + 8 Exemplars)"]
    KB --> C2["Call 2: Streaming Writer (Plan + Letter Body)"]
    C2 --> GATE["Deterministic Gate: Linter + Entity Grounding + 1-Page DIN 5008 Typst PDF + Optional LT"]
    GATE -- "PASS" --> OUT["1-Page DIN 5008 PDF + Live Preview + ATS Plain Text + Bewerbungsmappe ZIP/PDF"]
    GATE -- "FAIL (max 1x)" --> C3["Call 3: Surgical Repair on Exact Gate Issues"]
    C3 --> GATE
```

### Four Core Engineering Pillars

#### A. Deterministic-First German Hiring Core (`0` LLM Calls)
Everything that has an exact rule lives in tested Python code and externalized [`config/rules.yaml`](./config/rules.yaml) — working **100% offline with zero GPU**:
- **Hard-Blocker Pre-Scanner (`src/bewerbung/checks/blockers.py`):** Instant language (`de`/`en`), `Du`/`Sie` tone, `ohne Foto` AGG detection, German CEFR gaps, *Pflichtpraktikum*-only checks, location mismatch, and `< 6 mo` remaining study alerts (`F1 = 1.000` on frozen `traps_30.jsonl`).
- **Zero-Dependency German Norms Linter (`src/bewerbung/checks/linter.py`):** Catches Duden `Prof. Dr.` errors, `MfG,` commas, `Du`/`Sie` register mixing, lowercase formal pronouns (`Sie`/`Ihr`), banned DE/EN clichés, outdated `120/240` § 16b law, leaked XML/Markdown/placeholders, internal profile ID leaks (`exp_1`), and word-count bounds (`F1 = 1.000` on frozen `flawed_30.jsonl`).
- **Local Entity Grounding (`src/bewerbung/checks/entity_grounding.py`):** Verifies every technical skill, numerical metric, and CEFR language claim against the candidate's verified `CandidateProfile`, allowing honest gap framing while blocking fabricated claims.
- **Offline DIN 5008 & ATS Typst Renderer (`src/bewerbung/render/`):** Compiles `anschreiben.typ` (DIN 5008 Form B) and `lebenslauf.typ` (single-column ATS CV) in-process using bundled **OFL Inter** fonts and JSON `sys_inputs` (zero markup injection), enforcing strict 1-page layout and rendering live 150-DPI A4 PNG previews in `< 100 ms`.
- **Modified Bavarian Grade Converter & PDF Bundler (`src/bewerbung/utils/`):** Implements `1 + 3 * (N_max - N_d) / (N_max - N_min)` with explicit required `N_min`, plus dual export (**Separate ATS PDFs ZIP** for Personio/Workday vs **Merged `< 5 MB` `Bewerbungsmappe.pdf`**).

#### B. Modular German Knowledge Base (`knowledge/`, `CC-BY-4.0`)
- **26 YAML-tagged Markdown norm/phrase/work-rule documents** (covering *Werkstudent*, *Pflicht-/freiwilliges Praktikum*, *HiWi*, *Abschlussarbeit*, Junior SWE/AI, § 16b `140/280`, § 20 → EU Blue Card, ATS portals, non-CS pivots, early-semester zero-experience, salary framing, *Arbeitszeugnis*) + **8 independent linter-verified gold exemplar bodies**.
- Routed deterministically by role type, language, permit type, and tone (`src/bewerbung/kb/router.py`), keeping prompts compact and editable via plain Markdown PRs.

#### C. Legally Clean Multi-Teacher Synthetic Data & Curation Engine (`$4.49` Total)
To distill `Qwen3.5-4B` without touching proprietary models or third-party copyright text:
1. **§ 44b UrhG Statistical Market Priors (`data_pipeline/derive_and_purge.py`):** Collected 600 live postings (350 Bundesagentur für Arbeit + 250 [Arbeitnow.com](https://www.arbeitnow.com/), respecting `robots.txt` & TDM opt-outs), extracted **562 copyright-clean derived metadata records** (city, skill, tone, CEFR distributions — zero raw text), and unconditionally purged `data/raw/` in `finally:` (`0` raw files kept).
2. **100% Synthetic Personas & JDs (`data_pipeline/personas.py`, `synth_jds.py`):** Generated **300** Pydantic-validated synthetic international student/graduate personas (`@example.org`, 32 origins, 31 German university cities, verified Bavarian grades) and **600** synthetic German/English tech JDs with **600 unique fictional companies** — programmatically verified at **`0` leaks** against the frozen eval suite (`max 5-gram Jaccard = 0.0139`).
3. **Permissive-Only 3-Teacher Synthesis (`data_pipeline/multi_teacher.py`):** Rotated **`deepseek/deepseek-v3.2` (MIT)**, **`qwen/qwen3.5-122b-a10b` (Apache-2.0)**, and **`mistralai/mistral-large-2512` (Apache-2.0)** evenly across all 4 employer archetypes (`konzern`, `mittelstand`, `startup`, `research`) using the **frozen `v0.1.0` Jinja prompts** across `triage`, `writer`, `repair`, `critique`, and `cv_tailor`. Every Gate-fail → Call-3 repair automatically captured a `(chosen, rejected)` ORPO preference pair. Total live OpenRouter spend across **2,761 calls**: **`$4.49` (~€4.15)**.
4. **€0 Cross-Family Audit & Balanced Curation (`data_pipeline/filter_and_pairs.py`):** Every generated row passed Stage-1 deterministic verification (`2,641/2,641`), Stage-2 local **cross-family `gemma4:e4b` factuality auditing** (`eval/judge.py`, catching subtle cross-project attribution errors), Stage-3 offline TF-IDF cosine deduplication (`< 0.85`), Stage-4 frozen eval anti-leakage assertion, Stage-5 ORPO surface-cap balancing (`<= 30%` surface / `>= 70%` substantive), and Stage-6 persona-grouped train/val splitting (`0` persona overlap).

#### D. Kaggle QLoRA SFT + ORPO Fine-Tuning & Frozen Evaluation (`training/`, `eval/`)
- **Training (`training/notebooks/train_qwen35_4b_kaggle.ipynb`):** Free Kaggle `T4 x2` notebook (`CUDA_VISIBLE_DEVICES="0"`, `unsloth/Qwen3.5-4B`, `MAX_SEQ_LEN=6144` covering 100% of curated prompts with 0% truncation, `train_on_responses_only` assistant-masked SFT + toggleable `ORPOTrainer`, 16-bit merge → `Q4_K_M` GGUF + ChatML `Modelfile` with `num_ctx=8192`).
- **Frozen Evaluation (`eval/`):** SHA-256 locked held-out suite (`28` personas, `100` JDs, `30` traps, `30` flawed/control letters) + `eval/auto_metrics.py`, cross-family `eval/judge.py`, and automated `v0.1` vs `v1.0` Ship Gate (`eval/compare_versions.py` → [`docs/TECH_REPORT.md`](./docs/TECH_REPORT.md)).

---

## 4. How to Use Bewerbungshelfer

### Prerequisites
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- *(For 100% local LLM generation)* [**Ollama**](https://ollama.com/) with a local Qwen model:
  ```bash
  ollama pull qwen3.5:9b   # Recommended on 16 GB RAM laptops (v0.1 baseline)
  # Or for 8 GB laptops (distilled v1.0 GGUF dropping after Kaggle run):
  ollama pull qwen3.5:4b
  ```
  *(No GPU / no Ollama? All **0-LLM tools** — Bewerbungs-Check, Bavarian Grade Converter, ATS PDF Check, Lebenslauf Audit & Typst CV — work completely offline without Ollama!)*

### Installation

```bash
git clone https://github.com/ritz-bot/bewerbungshelfer.git
cd bewerbungshelfer
uv sync --dev
```

---

### Option 1: 4-Tab Streamlit Web Studio *(Recommended)*

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser:

- **Sidebar Settings:**
  - **Privacy Backend Selector:** Choose **Local Ollama (`100% Local & Private`, default)**, **External BYOK API** (OpenAI-compatible endpoint with explicit privacy notice; key stays in memory only), or **0-LLM Tools Only**.
  - **LanguageTool Toggle:** `off` (default, 0-network) / self-hosted Docker (`localhost:8010`) / opt-in public API.
  - **Modified Bavarian Grade Converter:** Built-in widget with country presets and explicit `N_min`.
- **Tab 1 — `Profile & Job Fit`:** Upload CV (`PDF`/`YAML`/`JSON`) or load a demo starter persona → see instant ATS PDF parse preview → paste target JD → get instant 0-LLM hard-blocker alerts + Call-1 Fit Report with interactive Requirement → Evidence checkboxes.
- **Tab 2 — `Anschreiben Studio`:** Watch `<plan>` and `<letter>` stream live → inspect Deterministic Gate results & XSS-safe partial-grounding highlights → edit text with **< 100 ms live side-by-side 1-page DIN 5008 A4 PDF preview** → download DIN 5008 PDF, copy ATS plain text, or run on-demand English verification translation.
- **Tab 3 — `Bewerbungs-Check` (0-LLM, Instant):** Paste any German/English cover letter for inline-highlighted norms, cliché, Duden salutation, register-mixing, and outdated `120/240` law auditing.
- **Tab 4 — `Lebenslauf & ATS Studio`:** Run deterministic German CV audit (timeline gaps `> 3 mo`, non-German home-country fields, missing GitHub links, unconverted grades), grounded bullet tailoring (`0` invented skills), live single-column ATS Typst CV preview, and **Separate ATS ZIP** vs **Merged `Bewerbungsmappe.pdf`** export.

---

### Option 2: Command-Line Interface (`bewerbungshelfer`)

```bash
# 1. Full end-to-end application: Triage -> Writer -> Gate -> Repair -> 1-Page DIN 5008 PDF
.venv/bin/bewerbungshelfer generate \
  --jd path/to/job_posting.txt \
  --cv path/to/cv.pdf \
  --out outputs/my_application \
  --model qwen3.5:9b

# 2. Instant 0-LLM German/English norms & cliché linter (no Ollama needed)
.venv/bin/bewerbungshelfer check \
  --letter path/to/anschreiben.txt \
  --language de \
  --tone sie

# 3. Zero-LLM ATS PDF extraction check (or omit --ats-only to parse into JSON profile)
.venv/bin/bewerbungshelfer parse-cv --cv path/to/cv.pdf --ats-only

# 4. Modified Bavarian Formula grade conversion (explicit N_min required)
.venv/bin/bewerbungshelfer grade --score 8.4 --max 10 --min 5

# 5. German Lebenslauf audit + single-column ATS Typst PDF export
.venv/bin/bewerbungshelfer cv \
  --cv path/to/profile.yaml \
  --out outputs/cv_ats \
  --language de
```

---

### Option 3: Developer Verification, Fine-Tuning & Evaluation

```bash
# Run full test suite (93 tests incl. frozen SHA-256 eval lock, headless Streamlit AppTest, Typst & AST checks)
.venv/bin/pytest -v

# Run Ruff linter across all packages
.venv/bin/ruff check src data_pipeline eval tests app training

# Run frozen benchmark evaluation locally against Ollama
.venv/bin/python -m eval.auto_metrics --systems pipeline_9b pipeline_4b --limit 12 --out-dir eval/runs/local_check

# Package a fine-tuned GGUF exported from Kaggle into local Ollama (`num_ctx=8192`)
.venv/bin/python -m training.ollama_export \
  --gguf path/to/bewerbungshelfer-4b-sft_orpo-Q4_K_M.gguf \
  --model-name bewerbungshelfer-4b \
  --run-create

# Compare v0.1 vs v1.0 and evaluate the automated Ship Gate -> docs/TECH_REPORT.md
.venv/bin/python -m eval.compare_versions \
  --v10-dir eval/runs/v1.0 \
  --out docs/TECH_REPORT.md
```

---

## 5. Measured Benchmarks & Curated Dataset Metrics

### A. Frozen `v0.1` 3-System Baseline (Apple M2 Pro 16 GB — [`eval/v0.1_report.md`](./eval/v0.1_report.md))

Evaluated on our SHA-256 frozen benchmark (`traps_30`, `flawed_30`, and stratified `jds_100` sample; cross-family audited by local `gemma4:e4b`):

| System | Gate Pass | 1-Page DIN 5008 PDF | Zero Clichés | Repair Rate | Avg Latency | `gemma4:e4b` Factuality | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **`zeroshot_9b`** (raw `qwen3.5:9b`, no pipeline) | **0.0%** (0/6) | 83.3% | 50.0% | — | 23.8 s | — | 5/6 Markdown leaks, `Prof. Dr.` error, 459w overflow |
| **`pipeline_9b`** (`qwen3.5:9b` + full pipeline) | **100.0%** (6/6) | **100.0%** | **100.0%** | **16.7%** | 73.0 s | **4.33 / 5.0** | Deterministic gate + KB eliminates every failure |
| **`pipeline_4b`** (untuned `qwen3.5:4b` + pipeline) | **66.7%** (4/6) | **100.0%** | **100.0%** | **66.7%** (4× 9B) | 49.4 s | — | Proves why `4B` distillation is needed for 8 GB laptops |
| **`pipeline_4b` (`v1.0` SFT+ORPO)** | *Pending Kaggle run* | — | — | — | — | — | Target: `>= 90%` Gate pass, `< 25%` repair rate |

> Deterministic benchmarks on frozen `traps_30.jsonl` and `flawed_30.jsonl`: **Precision `1.000`, Recall `1.000`, F1 `1.000`**, `3/3` clean controls passed.

### B. Curated Multi-Teacher Dataset Scorecard ([`DATA_CARD.md`](./DATA_CARD.md))

Synthesized across 600 copyright-clean synthetic JDs × 4 tasks (`2,761` OpenRouter calls, **`$4.49` total**) and curated offline via deterministic Gate + local €0 `gemma4:e4b` cross-family judge + TF-IDF cosine dedup (`< 0.85`):

| Teacher (Permissive Only) | License | Curated SFT Rows | Full 537-Letter `gemma4:e4b` Pass | Avg Fact Score | Live Spend |
|---|---|---:|---:|---:|---:|
| `deepseek/deepseek-v3.2` | MIT | 929 | **168 / 194 (86.6%)** | **4.76 / 5.0** | `$0.99` |
| `qwen/qwen3.5-122b-a10b` | Apache-2.0 | 784 | **129 / 167 (77.2%)** | **4.59 / 5.0** | `$1.63` |
| `mistralai/mistral-large-2512` | Apache-2.0 | 791 | **124 / 176 (70.5%)** | **4.45 / 5.0** | `$1.86` |
| **Total Curated** | **Permissive** | **`2,504`** (`2,312` train / `192` val) | **`421 / 537 (78.4%)`** | **`4.61 / 5.0`** | **`$4.49`** |

- **Balanced ORPO Pairs:** **`320`** valid pairs (**`99.4%` substantive** grounding/register/structure fixes, `0.6%` surface).
- **Anti-Leakage Audit:** `0` train/val persona overlap (`276` / `24`), `0` frozen eval persona/name/company leaks, max 5-gram Jaccard = **`0.0139`**.

### C. Week-0 Local Model Bake-Off (Apple M2 Pro 16 GB — [`eval/bakeoff/results.md`](./eval/bakeoff/results.md))

| Model | Call-1 JSON 1st-Try | Avg tok/s | Peak Mem (GB) | 250–450w Fit | Cliché Hits | `MfG,` Bug | Role in Project |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen3.5:9b`** | 73.3% | 17.0 | 7.53 | **30/30 (100%)** | **0/30** | **0/30** | Main Local Model (`v0.1`, 16 GB laptops) |
| **`qwen3.5:4b`** | 73.3% | 29.0 | **4.55** | 28/30 (93%) | 3/30 | **0/30** | Distillation Target (`v1.0`, 8 GB laptops) |
| **`gemma4:e4b`** | **100.0%** | **32.0** | 8.92 | 26/30 (87%) | 11/30 | 21/30 | Cross-Family Local Factuality Judge (€0) |
| `ministral-3:8b` | 36.7% | 17.2 | 5.26 | 28/30 (93%) | 26/30 | 30/30 | Eliminated |

---

## 6. Repository Structure & Documentation Hub

```text
bewerbungshelfer/
├── app/                     # 4-tab Editorial Streamlit Studio + XSS-safe UI & live PDF preview helpers
├── config/rules.yaml        # Externalized § 16b (140/280) & § 20 AufenthG rules, DIN 5008 bounds, clichés
├── src/bewerbung/
│   ├── checks/              # Deterministic linter, hard blockers, local entity grounding, LanguageTool
│   ├── kb/                  # YAML metadata router + BM25 lexical search
│   ├── llm/                 # OpenAI-compatible client (backoff, reasoning_effort="none") + stream parser
│   ├── parsing/             # Pydantic v2 schemas + pymupdf ATS CV extractor & SHA-256 cache
│   ├── pipeline/            # Triage, writer, surgical repair, orchestrator, Lebenslauf audit & bullet tailoring
│   ├── prompts/             # 5 FROZEN v0.1.0 canonical Jinja task prompts
│   ├── render/              # Offline DIN 5008 anschreiben.typ + ATS lebenslauf.typ + bundled Inter fonts
│   └── utils/               # Duden salutation, Modified Bavarian grade converter, PDF/ZIP bundler
├── knowledge/               # 26 German norm/phrase/work-rule docs + 8 gold exemplars (CC-BY-4.0)
├── data_pipeline/           # § 44b TDM collectors/purge, 300 personas, 600 JDs, multi-teacher & curation
├── training/                # Kaggle T4 x2 SFT+ORPO notebook, Ollama GGUF packager, MODEL_CARD generator
├── eval/                    # SHA-256 frozen eval set, auto_metrics, cross-family judge, v0.1 vs v1.0 compare
├── docs/                    # Architecture, 15 ADRs, Progress Log, HF Space deploy guide, Tech Report
└── tests/                   # 93 pytest tests (CI-verified on ubuntu-latest + LanguageTool Docker)
```

| Document | Contents |
|---|---|
| [`PLAN.md`](./PLAN.md) | Master technical specification, German norms, dataset/training strategy & `VERIFY-1..12` audit log |
| [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) | End-to-end architecture: Call 0→1→2→Gate→3 flow, deterministic vs LLM split, honest grounding |
| [`docs/DECISIONS.md`](./docs/DECISIONS.md) | **15 Architecture Decision Records (ADRs)** documenting technical, model, and legal tradeoffs |
| [`docs/PROGRESS_LOG.md`](./docs/PROGRESS_LOG.md) | Chronological engineering log of live bugs caught, fixes, and measurements |
| [`DATA_CARD.md`](./DATA_CARD.md) | Hugging Face Dataset Card (`CC-BY-4.0`): § 44b compliance, permissive teachers, funnel & anti-leakage |
| [`MODEL_CARD.md`](./MODEL_CARD.md) | Hugging Face Model Card (`Apache-2.0`): `Qwen3.5-4B` specs, RAM footprint & local Ollama usage |
| [`docs/TECH_REPORT.md`](./docs/TECH_REPORT.md) | Automated `v0.1` vs `v1.0` comparison, ablation table & Ship Gate verdict |
| [`eval/v0.1_report.md`](./eval/v0.1_report.md) | `v0.1.0` 3-system benchmark report & fine-tuning decision gate |
| [`docs/HF_SPACE_DEPLOY.md`](./docs/HF_SPACE_DEPLOY.md) | Free CPU Hugging Face Space setup (0-LLM tools + BYOK with zero embedded keys) |
| [`PRIVACY.md`](./PRIVACY.md) · [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Zero-telemetry local privacy guarantee, disclaimers & Markdown KB contribution guide |

---

## 7. Privacy, Legal Compliance & Licenses

- **100% Local-First Privacy ([`PRIVACY.md`](./PRIVACY.md)):** Zero analytics, zero telemetry, zero bundled cloud API keys. Your CV, grades, and letters stay on your own machine when using local Ollama or 0-LLM tools.
- **Not Legal Advice:** German work-permit checks (§ 16b `140/280` days or `20 h/week`, § 20 `18 months`) and Bavarian grade conversions are informational helpers only — always verify binding requirements with your *Ausländerbehörde*, university *Prüfungsamt*, or *uni-assist*.
- **Copyright & TDM Hygiene (§ 44b UrhG):** Market priors used public APIs from Bundesagentur für Arbeit and [Arbeitnow.com](https://www.arbeitnow.com/) respecting `robots.txt` and `TDM-Reservation` headers. All raw third-party postings were purged immediately after statistical metadata extraction (`data/raw/` is empty and never redistributed).
- **Open Licenses:**
  - **Code & Model Weights:** [`Apache-2.0`](./LICENSE)
  - **Knowledge Base, Exemplars & Synthetic Dataset:** [`CC-BY-4.0`](./knowledge/LICENSE)
