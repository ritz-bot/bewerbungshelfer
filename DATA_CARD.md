---
license: cc-by-4.0
language:
  - de
  - en
task_categories:
  - text-generation
tags:
  - german
  - bewerbung
  - anschreiben
  - lebenslauf
  - din-5008
  - synthetic
  - sft
  - orpo
pretty_name: Bewerbungshelfer German Tech Application Dataset
---

# Dataset Card — Bewerbungshelfer Synthetic Training Corpus

*Auto-generated from verified pipeline artifacts on `2026-12-05`.*

## 1. Dataset Summary & Intended Use

This dataset trains and aligns **Bewerbungshelfer** (`Qwen3.5-4B` local distillation), an open-source German tech job-application assistant for international students and non-EU graduates applying to **Werkstudent**, **Praktikum** (*Pflicht* & *freiwillig*), **HiWi**, **Abschlussarbeit**, and **Junior SWE / AI / ML / Data Science** roles in Germany.

- **Dataset License:** `CC-BY-4.0` (synthetic personas, synthetic JDs, and multi-teacher curated outputs).
- **Code License:** `Apache-2.0`.
- **Training Tasks Covered:** `triage` (Call 1 structured `ParsedJD` JSON), `writer` (Call 2 KB-routed `<plan>/<letter>` body), `repair` (Call 3 surgical gate repair), `critique` (German Lebenslauf/Anschreiben audit JSON), `cv_tailor` (grounded CV bullet rewriting), plus balanced **ORPO preference pairs** (`chosen` vs `rejected`).
- **Canonical Prompts:** All SFT and ORPO rows render the frozen `v0.1.0` Jinja templates in `src/bewerbung/prompts/*.jinja` verbatim so training and runtime chat formats match byte-for-byte.

## 2. Legal Compliance, Attribution & Permissive Teacher Provenance

### § 44b UrhG (German Text & Data Mining Compliance)
- Live real-world market statistics (`562` derived metadata records in `data/derived/train_jd_fields.jsonl`) were extracted from public APIs respecting `robots.txt` and `TDM-Reservation: 1` opt-out checks (`data_pipeline/tdm_compliance.py`).
- **Zero raw third-party job descriptions are retained, committed, or redistributed:** `data_pipeline/derive_and_purge.py` extracts only non-copyrightable statistical metadata (role type, language, tone, city, work mode, skill taxonomy tags, word count) and unconditionally deletes `data/raw/` inside a `finally:` block per § 44b Abs. 2 S. 2 UrhG (verified raw files currently on disk: **`0`**).
- **Mandatory Attribution:** Market distribution metadata incorporates live public postings from [Arbeitnow.com](https://www.arbeitnow.com/) Job Board API (`228` derived records) and the Bundesagentur für Arbeit Jobsuche API (`334` derived records); derived language distribution: `{'de': 405, 'en': 150, 'mixed': 7}`.

### Strictly Permissive Teacher Models (Zero Proprietary / Non-Commercial Data)
Enforced via `data_pipeline/multi_teacher.py` (`validate_teacher_license` hard-blocks OpenAI, Anthropic, Google proprietary APIs and CC-BY-NC models such as Teuken-7B):

| Teacher Model | License | Role |
|---|---|---|
| `mistralai/mistral-large-2512` | `Apache-2.0` | Multi-teacher rotation (4 archetypes) |
| `qwen/qwen3.5-122b-a10b` | `Apache-2.0` | Multi-teacher rotation (4 archetypes) |
| `deepseek/deepseek-v3.2` | `MIT` | Multi-teacher rotation (4 archetypes) |
| `gemma4:e4b` (local Ollama) | `Gemma Terms` | Audit-only cross-family fact judge |

## 3. Synthetic Source Distributions (`personas_300` & `synth_jds_600`)

### Verified Training Personas (`300` Pydantic Profiles)
- **Unique names:** `300` across `32` origin countries and `31` German university cities.
- **Foreign grade conversions:** Every non-DACH Bachelor's grade is mathematically computed via `bewerbung.utils.grade_conversion.convert_bavarian_grade()` with explicit `N_min`.

| Permit Type | Count |
|---|---:|
| `student_16b` | 195 |
| `other` | 15 |
| `graduate_20` | 60 |
| `eu_eea` | 30 |

| German CEFR Level | Count |
|---|---:|
| `A2` | 90 |
| `B1` | 75 |
| `B2` | 45 |
| `C1` | 30 |
| `native` | 15 |
| `A1` | 45 |

| Realistic Edge Case | Count |
|---|---:|
| `zero_corporate_experience` | 44 |
| `non_cs_bachelor_pivot` | 65 |
| `visa_or_admission_gap` | 56 |
| `graduating_under_6_months` | 29 |
| `small_town_relocator` | 91 |

### Copyright-Clean Synthetic JDs (`600` Postings)
- **Unique fictional companies:** `600` | **Unique personas paired:** `300` / `300` (100% coverage).
- **Photo explicitly forbidden (`ohne Foto`):** `107` postings.

| Language | Count |
|---|---:|
| `en` | 210 |
| `de` | 390 |

| Role Type | Count |
|---|---:|
| `werkstudent` | 228 |
| `praktikum_pflicht` | 66 |
| `praktikum_freiwillig` | 84 |
| `junior` | 108 |
| `hiwi` | 66 |
| `abschlussarbeit` | 48 |

| Employer Archetype | Count |
|---|---:|
| `mittelstand` | 203 |
| `konzern` | 153 |
| `startup` | 167 |
| `research` | 77 |

| Deterministic Blocker Present | Count |
|---|---:|
| `SHORT_REMAINING_STUDY` | 49 |
| `GERMAN_LEVEL_GAP` | 76 |
| `LOCATION_MISMATCH` | 73 |
| `PFLICHTPRAKTIKUM_ONLY` | 43 |

## 4. Anti-Leakage Verification Against Frozen `eval/eval_set/`

Every training artifact is verified against the SHA-256 locked evaluation suite (`eval/eval_set/SHA256SUMS` — 28 eval personas, 100 eval JDs, 30 traps):
- **Persona collisions (`profile_id`, `full_name`, `email`, `organization`, `project`):** **`0`**
- **JD company leaks:** **`0`**
- **Max word 5-gram Jaccard vs frozen eval & traps:** **`0.0219`** (strict threshold `< 0.25`)
- **Train/Val Split Isolation:** `split_train_val_by_persona()` splits strictly by `persona_id` so zero personas span train and validation sets.

## 5. Multi-Stage Filtering & Balanced ORPO Curation Pipeline

All synthesized samples pass through `data_pipeline/filter_and_pairs.py`:
1. **Deterministic Gate:** Permissive teacher license check, JSON / `<plan>+<letter>` structure check, zero linter errors (`linter.py`), zero unsupported skills/metrics/CEFR claims (`entity_grounding.py`), and optional Docker LanguageTool (`<= 1.0 err/100w`).
2. **Cross-Family Factuality Audit:** Local `gemma4:e4b` (`eval/judge.py`, €0) filters subtle cross-project blending, date shifts, and semantic hallucinations (`grounded=True` and `factuality_score >= 4`).
3. **Offline Cosine Deduplication:** Pure-Python sparse TF-IDF (unigram + bigram) cosine similarity removes near-duplicates (`>= 0.85`) within each task.
4. **ORPO Preference Balance Cap:** Enforces **`<= 30%` surface formatting pairs** and **`>= 70%` substantive pairs** (grounding/hallucination, register/language-leak, and word-count/structure fixes) exported in TRL `ORPOTrainer` format.

### Latest Curated Run Metrics (`filter_report.json`)

| Filter Funnel Stage | Count |
|---|---:|
| `raw_sft_in` | 2641 |
| `after_deterministic_gate` | 2641 |
| `dropped_deterministic_gate` | 0 |
| `after_fact_judge` | 2525 |
| `dropped_fact_judge` | 116 |
| `after_cosine_dedup` | 2504 |
| `dropped_cosine_dedup` | 21 |
| `sft_train_rows` | 2312 |
| `sft_val_rows` | 192 |
| `spot_check_rows` | 100 |

| Curated SFT by Task | Count |
|---|---:|
| `triage` | 598 |
| `writer` | 421 |
| `repair` | 320 |
| `critique` | 587 |
| `cv_tailor` | 578 |

| Curated SFT by Teacher | Count |
|---|---:|
| `qwen/qwen3.5-122b-a10b` | 784 |
| `deepseek/deepseek-v3.2` | 929 |
| `mistralai/mistral-large-2512` | 791 |

| ORPO Preference Stats | Value |
|---|---:|
| `raw_pairs_in` | 320 |
| `invalid_pairs_dropped` | 0 |
| `valid_substantive` | 318 |
| `valid_surface_before_cap` | 2 |
| `surface_trimmed_for_balance` | 0 |
| `final_orpo_pairs` | 320 |
| `surface_ratio` | 0.0063 |
| `substantive_ratio` | 0.9938 |

## 6. Known Limitations & Ethical Caveats
- **Synthetic personas & companies:** All candidates, emails (`@example.org`), and hiring employers are 100% synthetic; no real applicant PII is present.
- **Not legal advice:** German work-permit summaries reflect post-March-2024 § 16b AufenthG (`140` full / `280` half days or `20 h/week`) and § 20 AufenthG (`18 months`), externalized in `config/rules.yaml`, for informational framing only.
- **Human verification required:** Automated grounding catches unverified skills, metrics, and CEFR claims deterministically, and cross-family judging raises semantic precision, but applicants must always review every claim before submitting.
