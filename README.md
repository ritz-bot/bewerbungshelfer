# Bewerbungshelfer

[![CI](https://github.com/ritz-bot/bewerbungshelfer/actions/workflows/ci.yml/badge.svg)](https://github.com/ritz-bot/bewerbungshelfer/actions/workflows/ci.yml)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20%26%20Weights-Apache--2.0-blue.svg)](./LICENSE)
[![KB & Dataset License: CC-BY-4.0](https://img.shields.io/badge/KB%20%26%20Dataset-CC--BY--4.0-green.svg)](./knowledge/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Privacy: 100% Local-First](https://img.shields.io/badge/Privacy-100%25%20Local--First-1E3A5F.svg)](./PRIVACY.md)

**Open-source, 100% local-first German tech job-application assistant** for international students and non-EU graduates applying to **Werkstudent**, **Praktikum**, **HiWi / Abschlussarbeit**, and entry-level SWE / AI / ML / Data Science roles in Germany.

---

## Problem Statement

International applicants targeting German tech roles hit recurring pitfalls that generic cloud chatbots fail to handle reliably:

- **German Hiring & Formatting Traps:** Duden title rules (`Prof.` / `Dr.`), `Du`/`Sie` register mixing, DIN 5008 1-page layout overflow, and cliché-heavy US-style cover letters.
- **Work-Permit & Academic Constraints:** Outdated pre-2024 student work-hour limits (`§ 16b AufenthG`), *Pflichtpraktikum* vs. *freiwilliges Praktikum* distinctions, `§ 20` graduate permit framing, and foreign grade conversions.
- **Hallucinations & Privacy Risk:** Cloud chatbots invent unverified skills/metrics while requiring users to upload sensitive CVs, addresses, transcripts, and visa details to external servers.

## Objective

Build a **privacy-first, verifiable local application studio** that:
1. Enforces German norms, grounding checks, and 1-page DIN 5008 PDF generation **deterministically in code** rather than relying on prompts alone.
2. Runs **100% locally** via Ollama (targeting compact 4B-class weights viable on 8 GB laptops) with optional BYOK and zero-LLM offline utilities.
3. Remains fully transparent, reproducible, and permissively licensed (`Apache-2.0` code/weights, `CC-BY-4.0` knowledge base & synthetic data).

---

## High-Level Solution

Bewerbungshelfer separates **rule verification** (deterministic Python + Typst) from **prose drafting** (bounded local LLM calls):

```mermaid
flowchart LR
    IN["CV + Job Description"] --> PRE["0-LLM Pre-Scan & Hard Blockers"]
    PRE --> TRI["Fit Triage & Evidence Map"]
    TRI --> KB["German Norms Knowledge Base"]
    KB --> GEN["Grounded Draft Generation"]
    GEN --> GATE["Deterministic Gate + Entity Check + 1-Page DIN 5008 PDF"]
    GATE -- "PASS" --> OUT["DIN 5008 Anschreiben + ATS Lebenslauf"]
    GATE -- "FAIL (1x)" --> REP["Targeted Repair"]
    REP --> GATE
```

- **Deterministic Verification Engine (0-LLM):** Instant German/English norms linter, hard-blocker pre-scanner, local entity grounding (blocks fabricated skills, metrics, and CEFR claims), Modified Bavarian grade converter, and offline single-column ATS CV + DIN 5008 PDF rendering via Typst.
- **Modular German Knowledge Base (`knowledge/`):** Curated Markdown norms covering German tech role types, register rules, and post-2024 work-permit framing.
- **Compact Model Distillation & Frozen Evaluation:** Multi-teacher permissive open-weight distillation into `Qwen3.5-4B` (QLoRA SFT + ORPO) audited against a SHA-256 frozen held-out benchmark (`eval/`).

---

## Quickstart & How to Use

### 1. Install

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/). *(Install [Ollama](https://ollama.com/) for local LLM drafting; 0-LLM tools work without Ollama.)*

```bash
git clone https://github.com/ritz-bot/bewerbungshelfer.git
cd bewerbungshelfer
uv sync --dev
```

Pull a local model for generation (optional if only using 0-LLM tools):

```bash
ollama pull qwen3.5:9b   # 16 GB laptops (v0.1 baseline)
# Distilled 4B GGUF for 8 GB laptops coming with v1.0 release
```

### 2. Launch the 4-Tab Streamlit Web Studio

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

- **Profile & Job Fit:** Upload CV (`PDF`/`YAML`/`JSON`), run ATS parse checks, and detect hard blockers + requirement gaps before drafting.
- **Anschreiben Studio:** Live draft generation, grounding highlights, interactive editing, and instant 1-page DIN 5008 A4 PDF preview.
- **Bewerbungs-Check (0-LLM):** Instant German/English norms, cliché, register, and salutation audit.
- **Lebenslauf & ATS Studio:** German CV audit, grounded bullet tailoring, single-column ATS Typst CV, and PDF/ZIP bundling.

### 3. CLI Usage

```bash
# Generate full application + 1-page DIN 5008 PDF
.venv/bin/bewerbungshelfer generate --jd job.txt --cv cv.pdf --out outputs/demo --model qwen3.5:9b

# 0-LLM cover letter norms check
.venv/bin/bewerbungshelfer check --letter anschreiben.txt --language de --tone sie

# 0-LLM ATS PDF parse check & Bavarian grade conversion
.venv/bin/bewerbungshelfer parse-cv --cv cv.pdf --ats-only
.venv/bin/bewerbungshelfer grade --score 8.4 --max 10 --min 5

# German Lebenslauf audit + ATS Typst CV export
.venv/bin/bewerbungshelfer cv --cv profile.yaml --out outputs/cv --language de
```

---

## Benchmark Snapshot

Evaluated on our frozen held-out benchmark ([`eval/v0.1_report.md`](./eval/v0.1_report.md)) with `93/93` CI tests passing:

| System | Deterministic Gate Pass | 1-Page DIN 5008 PDF | Zero Clichés | Repair Rate |
|---|---:|---:|---:|---:|
| Raw `qwen3.5:9b` (zero-shot, no pipeline) | 0.0% | 83.3% | 50.0% | — |
| `qwen3.5:9b` + Bewerbungshelfer pipeline (`v0.1`) | **100.0%** | **100.0%** | **100.0%** | 16.7% |
| Untuned `qwen3.5:4b` + pipeline (`v0.1`) | 66.7% | **100.0%** | **100.0%** | 66.7% |
| Distilled `bewerbungshelfer-4b` (`v1.0` SFT+ORPO) | *Training in progress* | — | — | — |

---

## Key Docs & Cards

- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — System overview
- [`docs/TECH_REPORT.md`](./docs/TECH_REPORT.md) — Evaluation report & `v0.1` vs `v1.0` Ship Gate
- [`DATA_CARD.md`](./DATA_CARD.md) · [`MODEL_CARD.md`](./MODEL_CARD.md) — Dataset (`CC-BY-4.0`) & Model (`Apache-2.0`) cards
- [`PRIVACY.md`](./PRIVACY.md) · [`CONTRIBUTING.md`](./CONTRIBUTING.md) — Local-first privacy guarantee & contribution guide

## Attribution & Licenses

- **Code & Weights:** [`Apache-2.0`](./LICENSE)
- **Knowledge Base & Synthetic Dataset:** [`CC-BY-4.0`](./knowledge/LICENSE)
- Market metadata checks use the public Bundesagentur für Arbeit API and [Arbeitnow.com](https://www.arbeitnow.com/) under § 44b UrhG TDM compliance; raw third-party postings are never stored or redistributed.
- *Disclaimer: Work-permit and grade-conversion outputs are informational helpers, not legal advice.*
