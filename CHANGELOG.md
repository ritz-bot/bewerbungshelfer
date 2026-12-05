# Changelog

All notable changes to **Bewerbungshelfer** are documented in this file.

## [Unreleased] — 2026-12-05 (Weeks 7–10 — €0 Full Data Engine, Curation, Kaggle SFT/ORPO Training & `v1.0` Eval Harness)
- Added `training/notebooks/train_qwen35_4b_kaggle.ipynb`: production Kaggle `T4 x2` QLoRA SFT (assistant-only masked loss) + toggleable ORPO alignment + pre-merge sanity check + 16-bit merge → `Q4_K_M` GGUF + ChatML `Modelfile` + optional HF Hub upload (AST-verified in `pytest`).
- Added `training/ollama_export.py` (local GGUF SHA-256 verification + ChatML `Modelfile` + `ollama create` helper) and `training/model_card.py` → Hugging Face-ready `MODEL_CARD.md` (`Apache-2.0`).
- Added `eval/compare_versions.py` → `docs/TECH_REPORT.md` comparing `v0.1` baselines vs `v1.0` SFT-only & SFT+ORPO distilled `Qwen3.5-4B` with automated `v1.0` Ship Gate verdict.
- Added `tests/test_week9_10_training_and_compare.py` → **90 / 90 `pytest` passing**, **0 `ruff` errors** (including `training/`).
- Added `data_pipeline/filter_and_pairs.py`: multi-stage curation pipeline (permissive license + deterministic Gate + optional Docker LT + resumable local €0 `gemma4:e4b` cross-family fact judge + pure-Python TF-IDF cosine dedup `< 0.85` + 0% frozen eval leakage gate + balanced TRL `ORPOTrainer` pair builder enforcing `<= 30%` surface / `>= 70%` substantive + persona-grouped train/val split + stratified 100-row human spot-check Markdown/JSONL exporter).
- Added `data_pipeline/data_card.py` and generated Hugging Face-ready `DATA_CARD.md` (`CC-BY-4.0`) with § 44b UrhG compliance, Arbeitnow.com attribution, permissive teacher provenance, and exact artifact stats.
- Synced exact live OpenRouter pricing for `qwen/qwen3.5-122b-a10b` (`$0.26/$2.08`) and `deepseek/deepseek-v3.2` (`$0.259/$0.80`) in `data_pipeline/multi_teacher.py`.
- Added `tests/test_week8_filter_and_datacard.py` → **86 / 86 `pytest` passing**, **0 `ruff` errors**.
- Added `data_pipeline/derive_and_purge.py`: live Bundesagentur + Arbeitnow collector with 3-gram Jaccard dedup, copyright-clean metadata extraction (`data/derived/train_jd_fields.jsonl`: 562 records), and guaranteed `finally:` § 44b purge (`data/raw/` verified empty).
- Added `data_pipeline/personas.py`: generated **300** Pydantic-validated training personas (`data/synth/personas_300.jsonl` + 30-row review sheet) across 32 origins, 31 German university cities, exact permit/CEFR quotas, Modified Bavarian grades, realistic edge cases, and **0%** eval/starter leakage.
- Added `data_pipeline/synth_jds.py`: generated **600** copyright-clean synthetic JDs (`data/synth/synth_jds_600.jsonl`: 390 DE / 210 EN, 600 unique fictional companies, 300/300 personas paired) with **0%** company overlap and max 5-gram Jaccard `0.0219` vs frozen `eval_set` & `traps_30`.
- Added `data_pipeline/multi_teacher.py`: resumable Apache-2.0/MIT-only 3-teacher synthesis engine using frozen `v0.1.0` Jinja prompts verbatim (`triage`, `writer`, `repair`, `critique`, `cv_tailor`), persisted hard `--max-cost-usd` spend breaker, automatic `(chosen, rejected)` ORPO preference-pair capture, and `--local-dry-run` verified live on Ollama `qwen3.5:9b` (€0.00, 8 SFT rows + 1 ORPO pair + seamless resume).
- Added `tests/test_week7_data_pipeline.py` → **79 / 79 `pytest` passing**, **0 `ruff` errors**.

## [0.2.0] — 2026-12-05 (Week 6 — Lebenslauf Audit, ATS Typst CV, Bewerbungsmappe Bundler & Final KB)
- Added `src/bewerbung/pipeline/critique.py`: 0-LLM German Lebenslauf audit (timeline gaps >3 mo, home-country leaks, missing GitHub, unconverted grades, photo ban), frozen `critique.jinja` runner, and JD-grounded CV bullet tailoring with deterministic `entity_grounding` hallucination rejection.
- Added offline single-column ATS-safe Typst CV template (`src/bewerbung/render/templates/lebenslauf.typ`, `compile_lebenslauf_pdf`) using bundled OFL Inter font with verified top-to-bottom `pymupdf` reading order.
- Added `src/bewerbung/utils/pdf_bundler.py` supporting **Separate ATS PDFs (ZIP)** vs **Merged `Bewerbungsmappe.pdf` (< 5 MB)**.
- Integrated **Tab 4 (`Lebenslauf & ATS Studio`)** with live rendered A4 CV preview in `app/streamlit_app.py` and added `bewerbungshelfer cv` CLI subcommand.
- Completed final Knowledge Base expansion: **26 norm docs + 8 independent gold exemplars** (all passing `linter.py` with 0 errors).
- Expanded test suite (`tests/test_week6_cv_and_bundler.py`) → **70 / 70 `pytest` passing**, **0 `ruff` errors**.

## [0.1.0] — 2026-12-05 (Phase 1–3 Complete & Canonical Prompts Frozen)

### Week 5 (Phase 3 — Automated Eval Harness, Cross-Family Judge, Calibration & Prompt Freeze)
- Built resumable multi-system eval harness (`eval/auto_metrics.py`), free cross-family `gemma4:e4b` fact & double-swap pairwise A/B judge (`eval/judge.py`), and blinded human packet + pure-Python Spearman $\rho$ / weighted Cohen's $\kappa$ calibration tool (`eval/calibrate.py`).
- Ran live local stratified 3-system benchmark (`eval/v0.1_report.md`): `zeroshot_9b` **0% gate pass** vs `pipeline_9b` **100% gate pass** (`16.7%` repair) vs untuned `pipeline_4b` **66.7% gate pass** (`66.7%` repair); deterministic `traps_30` & `flawed_30` both hit **1.000 F1** (`3/3` clean controls).
- **Frozen canonical Jinja prompts** (`src/bewerbung/prompts/*.jinja`) at `v0.1.0`, locked `Qwen3.5-4B` distillation decision gate, and bumped package version to **`0.1.0`**.
- Removed duplicate XML regex from `config/rules.yaml` `placeholder_patterns` (eliminated double-reporting on `<plan>` leaks).
- Test suite expanded to **66 / 66 `pytest` passing**, **0 `ruff` errors**.

### Week 4 (Phase 2 — 3-Tab Streamlit UI, Live Streaming, GitHub CI & Privacy/HF Space Packaging)
- Added real-time token streaming (`LLMClient.complete_stream`, `stream_writer`), on-demand German→English verification translation (`translate_letter_to_english`), and shared `finalize_letter_with_gate()` helper.
- Built 3-tab Streamlit UI (`app/streamlit_app.py`, `app/ui_helpers.py`): Local Ollama vs BYOK Privacy selector, ATS CV PDF Parse Preview + plain-text fallback, Modified Bavarian Grade Calculator, Job Fit & Triage with toggleable focus checkpoints, live streamed Anschreiben Studio with red partial-grounding highlights, 1-page DIN 5008 PDF download, 0-LLM edit/re-compile, and 0-LLM `Bewerbungs-Check` linter.
- Added GitHub CI workflow (`.github/workflows/ci.yml`: `ruff`, `pytest`, + `LanguageTool` Docker smoke check), issue templates (`beta-feedback.yml`, `kb-correction.yml`), `PRIVACY.md`, `CONTRIBUTING.md`, `requirements-hf.txt`, and `docs/HF_SPACE_DEPLOY.md`.
- Redesigned Streamlit UI with `.streamlit/config.toml` German editorial theme, live Hero status bar, decluttered sidebar, 2-column Profile + Job Fit workspace, **live side-by-side 1-page DIN 5008 A4 PDF preview** (`render_pdf_preview_png`), and split-screen `Bewerbungs-Check` with inline XSS-safe issue highlighting (`highlight_linter_html`).
- Added Week-4 unit & headless Streamlit `AppTest` suite (`tests/test_week4_ui_and_stream.py`) → **62 / 62 `pytest` passing**, **0 `ruff` errors**.

### Week 3 (Phase 1c — Frozen Eval Suite, Architecture Doc & KB Expansion)
- Tagged Weeks 0–2 as **`v0.1.0-alpha`** (`cbed6e5`).
- Built and cryptographically froze the held-out copyright-clean evaluation suite under `eval/eval_set/` (`SHA256SUMS` + CI integrity test `tests/test_eval_set_integrity.py`): 28 held-out personas, 100 original JDs (65 DE / 35 EN across 100 unique fictional companies), 30 adversarial traps, and 30 flawed/control letters.
- Authored `docs/ARCHITECTURE.md` (Call 0→1→2→Gate→3 Mermaid flow, deterministic vs LLM split, Metadata KB vs Vector RAG, stateful stream parser, honest partial vs LLM judging).
- Expanded `knowledge/` to **18 norm docs + 6 independent gold exemplars** (added HiWi, Abschlussarbeit, Konzern vs Startup tone, Junior/§ 20, Relocation, German CV norms, plus `Du` startup and `§ 20` Junior exemplars).
- Fixed 2 regex bugs in `blockers.py` caught by the eval suite (`without a photo` detection and preventing `"Deutsch B2 und Englisch C1"` false-positive German gaps).
- Test suite expanded to **56 / 56 `pytest` passing**, **0 `ruff` errors**.

### Week 2 (Phase 1b — Full 2–3 Call Pipeline, DIN 5008 Typst PDF & CLI)
- Bundled official OFL Inter variable fonts (`src/bewerbung/render/fonts/`) and built offline DIN 5008 Form B Typst compiler (`anschreiben.typ`, `compiler.py`) with JSON `sys_inputs` and strict `pymupdf` `page_count == 1` check.
- Implemented CV PDF extraction + ATS reading-order sanity checker + SHA-256 cached Call-0 parser (`src/bewerbung/parsing/cv_parser.py`).
- Implemented stateful `<plan>/<letter>` streaming parser (`src/bewerbung/llm/structured.py`), local partial fact grounder with DE/EN gap-framing awareness (`src/bewerbung/checks/entity_grounding.py`), and 3-mode LanguageTool adapter (`src/bewerbung/checks/languagetool.py`).
- Implemented full 2–3 call orchestrator (`src/bewerbung/pipeline/{triage,writer,repair,orchestrator}.py`) and working CLI (`bewerbungshelfer generate | check | parse-cv | grade`).
- Live-verified end-to-end local `qwen3.5:9b` PDF generation (`Gate: PASS`, 2 calls, 1 page, 66.1 s, 0 hallucinations) and fixed 6 real-world bugs caught during live testing (loopback `HTTP_PROXY` bypass, Typst `#parbreak()`, exemplar-persona decoupling & 9B exemplar-leak guard, Call-1 non-blocker filtering, deterministic opener/percent normalization, and German gap-framing coverage).
- Expanded test suite to **51 / 51 `pytest` passing**, **0 `ruff` errors** (including real-PDF hyperlink extraction via `page.get_links()`, Call-0 `max_tokens=3000`, English `"Human Resources"` address block, word-boundary PDF filenames, and `LANGUAGE_LEAK_DE_IN_EN` guard caught during a live English internship stress-test).

### Week 1 (Phase 1a — Deterministic Core, Knowledge Base & Exemplars)
- Added externalized `config/rules.yaml` with verified § 16b (`140/280`, `20 h/week`, outdated `120/240` detector) and § 20 (`18 months`) AufenthG rules, DIN 5008 bounds, and DE/EN cliché patterns.
- Authored 12 core YAML-tagged Markdown KB documents (`knowledge/`) + CC-BY-4.0 license notice (`knowledge/LICENSE`) and 4 gold exemplar bodies (`knowledge/exemplars/`).
- Implemented deterministic metadata KB router + `rank-bm25` lexical search (`src/bewerbung/kb/router.py`).
- Wrote 5 draft canonical Jinja prompts (`src/bewerbung/prompts/`: `profile_extract`, `triage`, `writer`, `repair`, `critique`).
- Implemented deterministic German formal modules: `salutation.py` (Duden/DIN 5008 `Prof.`/`Dr.` & neutral gender rules), `grade_conversion.py` (Modified Bavarian Formula with explicit `N_min`), `linter.py` (leak guard, clichés, register, outdated law), `blockers.py` (DE/EN, `Du`/`Sie`, photo ban, hard blockers), and `data_pipeline/defect_injector.py`.
- Added 6 unit-test suites (`41/41 pytest` passing, `0 ruff` errors).

### Week 0 (Setup, Live API Collectors & Model Bake-Off)
- Initialized `uv` project (`pyproject.toml`, `.gitignore`, Apache-2.0 `LICENSE`), canonical Pydantic v2 schemas (`src/bewerbung/parsing/schemas.py`), and OpenAI-compatible client (`src/bewerbung/llm/client.py`) with `reasoning_effort="none"` thinking control.
- Built and live-verified Bundesagentur für Arbeit 2-step API collector (`ba_collector.py`) and Arbeitnow collector (`arbeitnow_collector.py`) with § 44b UrhG `robots.txt` / `TDM-Reservation` opt-out checking (`tdm_compliance.py`) and `purge_raw_jds.py`.
- Completed 120-generation 4-model local bake-off on Apple M2 Pro 16 GB (`eval/bakeoff/results.md`): selected `qwen3.5:9b` (Main) and `qwen3.5:4b` (8 GB distillation target), retained `gemma4:e4b` as cross-family local judge candidate, eliminated `ministral-3:8b`.
- Added Kaggle `T4 x2` 10-step Unsloth → GGUF smoke-test notebook (`training/notebooks/smoke_test_kaggle.ipynb`).
- Finalized architecture & engineering documentation (`PLAN.md`, `ROADMAP.md`, `docs/DECISIONS.md`, `docs/PROGRESS_LOG.md`).
