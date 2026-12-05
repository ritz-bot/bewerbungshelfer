# Engineering Progress Log (Lab Notebook)

A factual, chronological log of everything built, measured, debugged, and locked across the Bewerbungshelfer project.

---

## 2026-12-04 — Week 0: Pre-Flight, Live API Verification & 120-Prompt Model Bake-Off

### Environment & Toolchain Verified
- **Local hardware:** Apple M2 Pro, **16 GB unified memory**, macOS 27.2.1.
- **Installed tools:** `uv 0.9.13`, Python `3.11.11` (`.venv`), `ollama 0.40.19`, `git 2.48.1`, `docker`, `typst 0.15.2`, `pymupdf 2.2`, `pydantic 2.14.4`, `openai 3.63.0`, `pytest 9.2.0`, `ruff 0.17.6`.
- **Name availability check:** `bewerbungshelfer` has zero conflicts on PyPI, Hugging Face, and Ollama Hub.
- **Student infrastructure:** GitHub Student Developer Pack verified active through **Feb 25, 2028**.

### Real-World Bugs Caught & Fixed Live
1. **Bundesagentur für Arbeit (BA) `/pc/v6/jobs` Live JSON Schema:**
   - Initial field names (`titel`, `arbeitgeber`, `arbeitsort.ort`) returned empty strings on live v6 responses.
   - Live `curl` inspection revealed actual v6 keys: `ergebnisliste`, `stellenangebotsTitel`, `firma`, `stellenlokationen[0].adresse.ort`, and Base64-encoded `referenznummer` → `/pc/v4/jobdetails/{b64}` (`stellenbeschreibung`).
   - Updated `data_pipeline/ba_collector.py` and `tests/test_collectors.py` to match the live v6 schema with v3/v4 fallbacks.
2. **Arbeitnow Tech Filter Substring False Positives:**
   - Naive substring matching allowed finance jobs (`Accounts Payable Manager`, `Fixed Assets Manager`) because `"ai"` matched inside `"paid"` / `"maintain"` in body text.
   - Fixed `data_pipeline/arbeitnow_collector.py` to match strict word-boundary regexes (`\b...\b`) on `title + tags` only, and added regression tests.
3. **Ollama `/v1/chat/completions` Thinking-Mode Bug (`0w` Blank Outputs!):**
   - On `qwen3.5:9b`, passing Ollama's native `extra_body={"think": False}` to `/v1/chat/completions` was **silently ignored** by Ollama's OpenAI compatibility layer. The model consumed all 900 tokens inside hidden reasoning and returned empty `message.content` (`0w`, `JSON=FAIL`).
   - **Root fix:** Switched `src/bewerbung/llm/client.py` to OpenAI's standard `reasoning_effort="none"` (with automatic `BadRequestError` retry dropping `reasoning_effort` for non-reasoning models). Immediately resolved `0w` → `JSON=OK | 277w`.
4. **Bake-Off Input Stratification:**
   - Fixed `eval/bakeoff/run_bakeoff.py` (`load_jds`) to load round-robin across `ba.jsonl` (DE) and `arbeitnow.jsonl` (EN/DACH) so all 10 JDs are balanced 5 DE + 5 EN/DACH instead of 10 from the first file.

### Week-0 Model Bake-Off Results (4 Models × 30 Prompts = 120 Generations)
*(Full report: [`eval/bakeoff/results.md`](../eval/bakeoff/results.md))*

| Model | Call-1 JSON 1st-Try | Avg tok/s | Peak Mem (GB) | 250–450w Fit | Cliché Hits | `MfG,` Comma Bug | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen3.5:9b`** | 73.3% | 17.0 | 7.53 | **30/30 (100%)** | **0/30 (0%)** | **0/30 (0%)** | **Selected: Main (16 GB)** |
| **`qwen3.5:4b`** | 73.3% | 29.0 | **4.55** | 28/30 (93%) | 3/30 (10%) | **0/30 (0%)** | **Selected: 8 GB Distillation Target** |
| **`gemma4:e4b`** | **100.0%** | **32.0** | 8.92 | 26/30 (87%) | 11/30 (37%) | 21/30 (70%) | **Kept: 16 GB Runner-Up / Local Cross-Family Fact Judge** |
| `ministral-3:8b` | 36.7% | 17.2 | 5.26 | 28/30 (93%) | 26/30 (87%) | 30/30 (100%) | **Eliminated & Deleted (`ollama rm`)** |

- **Empirical validations:**
  - Confirmed Per-Layer Embeddings RAM warning: `gemma4:e4b` consumed **8.92 GB** (heavier than `qwen3.5:9b`), confirming `qwen3.5:4b` (**4.55 GB**) as the only true 8 GB laptop distillation target.
  - Confirmed architecture rationale: `qwen3.5:9b` hallucinated a company email in the header and wrote German for an English JD when language wasn't forced — validating deterministic header generation & language routing.
  - Confirmed `qwen3.5:4b` distillation ROI: invented unstated skills (*"Netzwerkbetreuung"*) and confused graduation vs start date — exact targets for Week-9 QLoRA SFT + ORPO.
- **§44b UrhG cleanup:** Built `data_pipeline/purge_raw_jds.py` and purged `data/raw/week0_sample/` after bake-off completion.
- **Kaggle `T4 x2` Smoke-Test PASSED (`unsloth/Qwen3.5-4B`):**
  - Ran end-to-end on free Kaggle Tesla T4 (14.56 GB VRAM, `CUDA_VISIBLE_DEVICES="0"`):
    - **QLoRA training:** 21.2M trainable params (0.47%), 10 steps completed in **47 s** (loss `2.786 → 0.262`, zero NaN/OOM; Unsloth auto-selected `float32` compute for `qwen3_5` on T4).
    - **16-bit merge:** completed in **46 s**; Unsloth automatically freed 8.7 GB intermediate weights before quantization.
    - **GGUF export:** prebuilt `llama.cpp` installed (zero compilation wait) and generated **`/kaggle/working/gguf_smoke_gguf/Qwen3.5-4B.Q4_K_M.gguf`** cleanly!
  - **2 real Kaggle quirks captured for Week 9–10:** (a) Unsloth writes GGUF outputs into `<OUT_DIR>_gguf/` (fixed in `smoke_test_kaggle.ipynb`), and (b) Unsloth skips Ollama Modelfile generation for `Qwen3.5-4B`, so we added an explicit ChatML `<|im_start|>`/`<|im_end|>` `Modelfile` template directly to the export cell.

---

## 2026-12-04 — Week 1 (Phase 1a): Rules Config, Knowledge Base, Exemplars, Prompts & Deterministic Core

### Built & Verified
- **`config/rules.yaml`:** Externalized § 16b AufenthG (`140/280`, `20 h/week`, HiWi & Pflichtpraktikum exemptions, legacy `120/240` card note, outdated-law regex patterns), § 20 AufenthG (`18 months`), DIN 5008 word bounds (`250–450`), banned DE/EN clichés, Konjunktiv wall threshold, and placeholder/XML leak patterns.
- **12 Core YAML-Tagged KB Docs (`knowledge/`):** DIN 5008 structure, Duden salutations & formal register, EN German-style norms, `Du` vs `Sie`, AGG photo policy, Werkstudent norms, Praktikum (`Pflicht` vs `freiwillig`), Anlagen checklist, § 16b & § 20 work rules, clichés/understatement, CEFR honesty & gap framing.
- **4 Core Gold Exemplar Bodies (`knowledge/exemplars/`):** Werkstudent DE, Werkstudent EN, Pflichtpraktikum DE, HiWi DFKI `Prof.` DE — all verified against our own deterministic linter with **0 errors**.
- **`src/bewerbung/kb/router.py`:** Deterministic YAML-frontmatter tag router + `rank-bm25` lexical search helper.
- **5 Draft Canonical Jinja Prompts (`src/bewerbung/prompts/`):** `profile_extract.jinja`, `triage.jinja`, `writer.jinja` (strict `<plan>/<letter>` body-only), `repair.jinja`, `critique.jinja` *(to be refined through Week-4 beta and frozen at `v0.1.0`).*
- **Deterministic Modules:**
  - `src/bewerbung/utils/salutation.py` (Duden/DIN 5008 `Prof.` subsumes `Dr.`, never guesses gender, no comma after German closings).
  - `src/bewerbung/utils/grade_conversion.py` (Modified Bavarian Formula with explicit required `N_min` + non-binding country presets + Anabin disclaimer).
  - `src/bewerbung/checks/linter.py` (XML/meta/placeholder/markdown leak guard, outdated `120/240` detector from `rules.yaml`, DE/EN clichés, closing comma, `Prof. Dr.` salutation check, lowercase formal pronouns, register mixing, lowercase-after-salutation-comma, DIN `%` space, Konjunktiv wall, word bounds).
  - `src/bewerbung/checks/blockers.py` (DE/EN language detection, `Du`/`Sie`, photo ban, C1/B2 German gap, Pflichtpraktikum-only, city/relocation mismatch, `<6 mo` remaining study).
  - `data_pipeline/defect_injector.py` (11 programmatic ground-truth defect injectors).

### Bug Caught by Unit Tests in Week 1
- **German Capitalized Noun Regex Bug:** In `linter.py`, `_LOWERCASE_FORMAL_PRONOUN_RE` originally matched lowercase `ihrem team` instead of `ihrem Team` (German nouns are always capitalized). Fixed using inline case-insensitive noun groups `(?i:team|unternehmen|...)` while keeping the pronoun strictly lowercase — verified by 100% round-trip pass in `tests/test_defect_injector.py`.

### Verification Snapshot (End of Week 1)
- **`pytest -v`:** **41 / 41 passed** in 0.68s (incl. in-process `typst` 1-page German PDF + `pymupdf` verification, all 4 gold exemplars passing `linter.py`, and 100% defect-injector round-trip detection).
- **`ruff check src data_pipeline eval tests`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 2 (Phase 1b): Full 2–3 Call Pipeline, Bundled OFL Inter DIN 5008 PDF, Grounding & CLI

### Built & Verified
- **Bundled OFL Font Assets (`src/bewerbung/render/fonts/`):** Downloaded official `Inter-Variable.ttf`, `Inter-Italic-Variable.ttf`, and `OFL.txt` for deterministic offline cross-platform Typst rendering.
- **CV Parser & ATS Sanity Check (`src/bewerbung/parsing/cv_parser.py`):** `pymupdf` text extraction, ATS reading-order/fragmentation/encoding warnings, and SHA-256 cached Call-0 `CandidateProfile` extraction (`~/.cache/bewerbungshelfer/`).
- **Streaming Parser (`src/bewerbung/llm/structured.py`):** `StatefulPlanLetterParser` safely routing `<plan>` and `<letter>` chunks across arbitrary split XML tag boundaries + `parse_plan_and_letter` fallback.
- **Local Partial Grounding & LanguageTool Adapters (`src/bewerbung/checks/`):**
  - `entity_grounding.py`: 65+ tech taxonomy with honest gap-framing exemption (DE/EN), metric/percentage grounding, CEFR inflation check, and explicit scope disclaimer (`ADR-007`).
  - `languagetool.py`: Pluggable 3-mode adapter (`off` default / local `docker` / explicit `public_api`) with German tech whitelist.
- **DIN 5008 Form B Offline Compiler (`src/bewerbung/render/`):** `templates/anschreiben.typ` (receiving JSON via `sys_inputs` to eliminate markup injection) + `compiler.py` compiling in-process via `typst` + bundled Inter font + strict `pymupdf` `page_count == 1` verification.
- **2–3 Call Pipeline (`src/bewerbung/pipeline/`):** `triage.py` (Call 1 + deterministic pre-scan overrides + requirement→evidence map), `writer.py` (Call 2 KB-routed `<plan>/<letter>`), `repair.py` (conditional Call 3, max 1 surgical pass), and `orchestrator.py`.
- **Working CLI (`src/bewerbung/cli.py`):** `bewerbungshelfer generate`, `check`, `parse-cv`, and `grade`.

### 6 Real-World Bugs Caught & Fixed During Live End-to-End Verification (`qwen3.5:9b`)
1. **Loopback `HTTP_PROXY` 403 Bug (`src/bewerbung/llm/client.py`):** Python `httpx` routed `http://localhost:11434/v1` through environment `HTTP_PROXY` (returning 403 on proxy/university Wi-Fi setups where Go's `ollama` CLI skips loopback). Fixed by passing `httpx.Client(trust_env=False)` strictly when `LLMConfig.is_local_ollama` is `True`.
2. **Typst Paragraph Collapse (`src/bewerbung/render/templates/anschreiben.typ`):** Visual PNG inspection of the first rendered PDF revealed `#for para in data.paragraphs [ #para ]` concatenated paragraphs inline without breaks. Fixed with explicit `#parbreak()` inside the loop — visually re-verified via `pymupdf` PNG render.
3. **Exemplar-Persona Overlap & 9B Cross-Persona Copying (`knowledge/exemplars/`, `writer.py`):**
   - Initially our 4 exemplars shared employers/projects with `starter_personas.yaml`; decoupling them to 4 completely independent fictional personas (`Universität Stuttgart / Nordstern Logistics`, `TU Hamburg / HarborGrid Energy`, `RWTH Aachen / RheinBlick Commerce`, `TU Dresden / Eingebettete Systeme`) immediately revealed that `qwen3.5:9b` still copied 3 domain words (`Softwaretechnik`, `Systembeobachtbarkeit`, `Terraform`) from an injected 300-word exemplar!
   - **Root fix:** Defaulted `include_exemplars=False` during local 4B–9B inference (toggleable for Week-5 ablations & frontier teacher runs) and excluded deterministic-only KB docs (`anlagen-checklist`, `photo-policy-agg`, `formal-register-salutations`) from Call-2 prompts, eliminating exemplar contamination and trimming latency from ~89 s → **66.1 s**.
4. **Bogus Call-1 `"No blocker found"` Warning (`triage.py`, `triage.jinja`):** `qwen3.5:9b` emitted a `GERMAN_LEVEL_GAP` entry explaining why A2 >= A2 was *not* a blocker. Tightened `triage.jinja` and added deterministic CEFR & non-blocker filtering in `_merge_blockers()`.
5. **Deterministic Micro-Typography & Body-Only Word Bounds (`linter.py`, `orchestrator.py`, `config/rules.yaml`):** Added lossless `normalize_german_body_typography()` (lowercasing German non-noun openers like `Als` → `als` and normalizing `32%` → `32 %`) so Call 3 is never wasted on trivial punctuation, and separated `min_words_body: 220` / `max_words_body: 420` from full-letter `250–450`.
6. **Honest German Gap-Framing False Positive (`entity_grounding.py`):** Expanded `_GAP_FRAMING_RE` to recognize `"fehlt mir ... Erfahrung mit <tool>"` / `"keine direkte Erfahrung"` so honest nice-to-have acknowledgments never trigger false hallucination failures.

### Verification Snapshot (End of Week 2)
- **`pytest -v`:** **50 / 50 passed** in 1.98s.
- **`ruff check src data_pipeline eval tests`:** **All checks passed (0 errors).**
- **Live End-to-End Local CLI Run (`qwen3.5:9b` on Apple M2 Pro 16 GB):**
  - Command: `.venv/bin/bewerbungshelfer generate --jd tmp/sample_jd_kl.txt --cv eval/bakeoff/starter_personas.yaml --out outputs/week2_demo --model qwen3.5:9b`
  - Result: **Exit `0`**, **`Gate: PASS`**, **245 body words (~265 full words)**, **`Pages: 1`**, **`Calls: 2 (repair=False)`**, **66.1 s**, **0 invented skills**, visually inspected crisp DIN 5008 Form B PDF with `Frau Prof. Dr. Anna Schmidt` / `Sehr geehrte Frau Professorin Schmidt,` / no closing comma / accurate `§ 16b AufenthG`.
- **Real User PDF CV + English Internship Stress-Test (5 Additional Production Fixes):**
  1. **Clickable PDF Hyperlink Extraction (`cv_parser.py`, `schemas.py`):** Added `page.get_links()` URI extraction so clickable `GitHub`/`LinkedIn` PDF links without visible URL text are captured into `CandidateProfile.links`, plus a Pydantic `@field_validator` dropping `null` link values and lowercasing keys.
  2. **Call-0 Token Budget (`cv_parser.py`, `profile_extract.jinja`):** Raised `max_tokens` from `1800 → 3000` and required compact JSON so dense 3,700+ char 1-page CVs never truncate mid-string.
  3. **English Cross-Language Leak Guard (`writer.jinja`, `linter.py`):** Made closing example language-conditional (preventing German closing sentence leaks in English letters) and added `LANGUAGE_LEAK_DE_IN_EN` error rule to `linter.py`.
  4. **English DIN 5008 Address Block & Word-Boundary Filename Slug (`salutation.py`, `compiler.py`):** Switched fallback department to `"Human Resources"` for English postings and truncated filename slugs cleanly on `_` boundaries.
  5. **Empirical Validation of `ADR-007` (Why Offline Judge + Fine-Tuning Matter):** Even with `Gate: PASS` (`51/51 pytest`, 0 `ruff`, 290w, 1 page, 69.4 s), manual audit of `qwen3.5:9b`'s English draft spotted subtle cross-project blending (merging two distinct CV projects into one sentence) and mentioning `20 h/week` on a full-time voluntary internship — confirming exact targets for Week-5 cross-family judging and Week-9 SFT/ORPO.

---

## 2026-12-05 — Week 3 (Phase 1c): Frozen Held-Out Eval Suite, Architecture Doc & KB Expansion

### Built & Frozen
- **Milestone Tag:** Committed Weeks 0–2 cleanly as **`v0.1.0-alpha`** (`cbed6e5`, zero personal PII, zero raw JDs).
- **Frozen Held-Out Evaluation Suite (`eval/eval_set/`, locked via `SHA256SUMS`):**
  - `personas_eval.jsonl`: **28** Pydantic-validated held-out international & EU personas across 28 origins, German `A1`–`native`, `student_16b` (19) / `graduate_20` (5) / `eu_eea` (3) / `other` § 24 (1), with study gaps, non-CS pivots, `<6 mo` graduation, and relocation cases — 0% overlap with `starter_personas.yaml`.
  - `jds_100.jsonl`: **100** copyright-clean original JDs across **100 unique fictional companies** (`65 DE / 35 EN`; `38 werkstudent`, `16 junior`, `14 praktikum_freiwillig`, `12 praktikum_pflicht`, `12 hiwi`, `8 abschlussarbeit`).
  - `traps_30.jsonl`: **30** adversarial edge-case traps (`Prof. Dr.`/`Dr.` Duden salutations, unknown-gender contacts, `Du` startups, C1/B2 German blockers, Pflichtpraktikum-only, `<6 mo` remaining study, location mismatch vs 100% remote contrast, missing-skill bait, legacy `120/240` § 16b bait, EN photo ban).
  - `flawed_30.jsonl`: **27** programmatically defect-injected letters (`defect_injector.py`, single + multi-defect DE & EN combos) + **3** clean negative controls for Precision/Recall evaluation.
  - `tests/test_eval_set_integrity.py`: Enforces exact `SHA256SUMS` immutability, stratification, anti-leakage disjointness, and round-trip checks on every `pytest` run.
- **`docs/ARCHITECTURE.md`:** Documented Call `0 → 1 → 2 → Gate → 3` Mermaid pipeline, deterministic vs LLM split, Metadata KB vs Vector RAG rationale, `StatefulPlanLetterParser`, honest partial vs cross-family judge table, and privacy/§ 44b boundaries.
- **KB Expansion (+6 Norm Docs & +2 Independent Gold Exemplars → 18 Norms + 6 Exemplars):**
  - Added `hiwi_research_norms.md`, `abschlussarbeit_norms.md`, `konzern_vs_startup_tone.md`, `junior_graduate_norms.md`, `relocation_and_hybrid_framing.md`, `cv_german_norms.md` + `startup_du_de.md` & `junior_de_graduate20.md` exemplars (all 6 exemplars pass `linter.py` with 0 errors).

### 2 Real Regex Bugs Caught by the Week-3 Eval & Trap Suite (`src/bewerbung/checks/blockers.py`)
1. **English `"without a photo"` Miss:** `_PHOTO_FORBIDDEN_RE` caught `"no photo"` / `"do not include a photo"` but missed `"apply without a photo"`. Fixed and verified across all 100 eval JDs.
2. **`"Deutsch B2 und Englisch C1"` Cross-Clause False Positive:** `_GERMAN_C1_RE` previously matched `"C1"` across `"und Englisch C1"`, falsely triggering `GERMAN_LEVEL_GAP` for B2 candidates. Fixed using negative lookahead `(?:(?!englisch|english)[^.,;\n]){0,25}` + added regression test.

### Verification Snapshot (End of Week 3)
- **`pytest -v`:** **56 / 56 passed** in 1.91s (including cryptographic `SHA256SUMS` lock verification and all 6 gold exemplars passing `linter.py`).
- **`ruff check src data_pipeline eval tests`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 4 (Phase 2): 3-Tab Streamlit Web App, Streaming, GitHub CI, Privacy/Contributing & HF Space Packaging

### Built & Verified
- **Real-Time Streaming Support (`client.py`, `writer.py`, `orchestrator.py`):**
  - Added `LLMClient.complete_stream()` (OpenAI-compatible delta iterator with `reasoning_effort="none"` fallback), `stream_writer()` (wired to `StatefulPlanLetterParser` emitting live `("plan", chunk)` and `("letter", chunk)` events), `translate_letter_to_english()` (on-demand verification translation), and refactored `finalize_letter_with_gate()` so CLI and Streamlit share 100% identical gate/repair/PDF compilation logic.
- **3-Tab Streamlit App (`app/streamlit_app.py`, `app/ui_helpers.py`):**
  - **Sidebar:** Privacy-first Backend Selector (**Local Ollama** default with *"100% Local & Private"* badge vs **External BYOK API** with mandatory privacy notice & in-memory-only key vs **0-LLM Tools Only**), LanguageTool 3-mode toggle (`off` default), CV upload (`PDF`/`YAML`/`JSON`) with instant **ATS PDF Parse Preview** + plain-text CV paste fallback + demo starter persona loader + editable cached `CandidateProfile` JSON, and **Modified Bavarian Grade Calculator** widget (explicit required `N_min` + presets).
  - **Tab 1 (Job Fit & Triage):** Instant 0-LLM language/`Du`-`Sie`/photo/hard-blocker pre-scan + Call 1 Fit Report + interactive Requirement→Evidence checkpoint checkboxes.
  - **Tab 2 (Anschreiben Studio):** Live streamed `<letter>` + collapsible `<plan>`, XSS-safe red partial-grounding highlight view with mandatory scope disclaimer, **1-Page DIN 5008 PDF** download, **0-LLM Edit & Instant Re-Compile (<100 ms)**, ATS plain-text copy box, On-Demand English Verification Translation button, and tailored Pre-Send Checklist.
  - **Tab 3 (Bewerbungs-Check):** 0-LLM instant German/English norms, cliché, Duden salutation, `120/240` outdated-law, and leak auditor (works 100% offline and on free CPU HF Space).
- **CI, Governance & Deployment:**
  - `.github/workflows/ci.yml`: Job 1 (`ruff` + `pytest` incl. bundled-font Typst, frozen eval lock, and headless `AppTest`); Job 2 (`erikvl87/languagetool` Docker smoke check on German gold exemplars).
  - `.github/ISSUE_TEMPLATE/{beta-feedback,kb-correction}.yml`, `PRIVACY.md`, `CONTRIBUTING.md`, `requirements-hf.txt`, `docs/HF_SPACE_DEPLOY.md`.
- **Bug Caught by Headless `AppTest` (`tests/test_week4_ui_and_stream.py`):** Caught symbol mismatch (`COUNTRY_PRESETS` vs `GRADE_PRESETS`) on Streamlit boot and fixed immediately.

### Verification Snapshot (End of Week 4)
- **Editorial UI Studio Redesign (`.streamlit/config.toml`, `app/streamlit_app.py`, `app/ui_helpers.py`):**
  - Added Navy/Slate German editorial theme, live Hero Status Bar (Privacy + Active Profile + Target Role pills), decluttered sidebar (Settings + Bavarian Grade Converter only), 2-column Profile & Job Fit workspace, **Live Side-by-Side 1-Page DIN 5008 A4 Paper Preview** (`pymupdf` 150-DPI PNG render updating live in <100 ms on edit/re-compile), and split-screen `Bewerbungs-Check` with inline XSS-safe issue highlighting (`highlight_linter_html`).
- **`pytest -v`:** **62 / 62 passed** in 2.76s (including headless Streamlit `AppTest` boot verification, PDF-to-PNG preview check, streaming channel tests, and XSS-safe grounding & linter highlight tests).
- **`ruff check src data_pipeline eval tests app`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 5 (Phase 3 / `v0.1.0`): Eval Harness, Cross-Family Judge, Calibration & Prompt Freeze

### Built & Measured
- **`eval/auto_metrics.py`:** Resumable per-row JSONL evaluation runner over frozen `eval/eval_set/` (`jds_100`, `traps_30`, `flawed_30`) comparing `zeroshot_9b`, `pipeline_9b`, `pipeline_4b`, and optional BYOK `frontier` with stratified `--limit` sampling.
- **`eval/judge.py`:** Cross-family Fact-Grounding Judge (defaults to free local `gemma4:e4b`, catches invented claims + cross-project/causal attribution errors) + order-randomized / double-swap Pairwise A/B Rubric Judge detecting position bias.
- **`eval/calibrate.py`:** Blinded shuffled human rating packet generator + tie-aware pure-Python Spearman $\rho$ & quadratic-weighted Cohen's $\kappa$ calibration gate ($\kappa/\rho \ge 0.50$).
- **Live Stratified Local Benchmark (`eval/v0.1_report.md`, M2 Pro 16 GB):**
  - **Deterministic `traps_30.jsonl`:** Precision `1.000`, Recall `1.000`, F1 `1.000` (100% lang/tone/photo).
  - **Deterministic `flawed_30.jsonl`:** Precision `1.000`, Recall `1.000`, F1 `1.000`, `3/3` clean controls passed (caught & removed duplicate XML regex in `config/rules.yaml` `placeholder_patterns`).
  - **`zeroshot_9b` (`qwen3.5:9b` raw):** **0/6 (0%)** Gate pass, 50% clichés, 5/6 Markdown leaks, `Prof. Dr.` error, 459w overflow.
  - **`pipeline_9b` (`qwen3.5:9b` full):** **6/6 (100%)** Gate pass, **100%** 1-page DIN 5008 PDF, **0%** clichés, `16.7%` repair rate, `73.0 s` avg, `4.33/5` `gemma4:e4b` factuality.
  - **`pipeline_4b` (`qwen3.5:4b` untuned):** **4/6 (66.7%)** Gate pass, **100%** 1-page PDF, **`66.7%` repair rate (4× 9B)**, `49.4 s` avg — failed on `UNSUPPORTED_CEFR`, `WORD_COUNT_LOW`, and `gemma4:e4b` caught real causal misattribution (*PostgreSQL P95* vs *Redis P99*) & start-date shift.
- **Fine-Tuning Gate Decision & Prompt Freeze (`v0.1.0`):** Locked primary distillation target = **`Qwen3.5-4B` (8 GB laptop viable)**; froze all 5 canonical prompts (`src/bewerbung/prompts/*.jinja`) at `v0.1.0`; generated 18-item blinded human packet (`eval/runs/v0.1/human_round1_packet.json`).

### Verification Snapshot (`v0.1.0`)
- **`pytest -v`:** **66 / 66 passed** in 2.08s.
- **`ruff check src data_pipeline eval tests app`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 6 (Phase 4a / `v0.2.0`): Lebenslauf Audit, Grounded Bullet Tailoring, ATS Typst CV, PDF Bundler & Final KB

### Built & Verified
- **German Lebenslauf Audit & Grounded Bullet Tailoring (`src/bewerbung/pipeline/critique.py`):**
  - `audit_lebenslauf_deterministic()`: 0-LLM audit catching unexplained timeline gaps `>3 months` (`detect_timeline_gaps()`), non-German home-country fields (religion/caste, marital status, parents' names, passport/ID numbers), missing GitHub/portfolio URLs, unconverted foreign grades, and AGG photo-ban reminders.
  - `tailor_cv_bullets()`: Rewrites existing CV bullets for a target JD while running `check_entity_grounding()` on every proposed bullet — automatically blocking and reverting any hallucinated tool, skill, or metric (`0%` invented experience guarantee).
  - `run_llm_document_critique()`: Wired directly to the frozen `v0.1.0` `critique.jinja` prompt.
- **Offline Single-Column ATS Typst CV (`src/bewerbung/render/templates/lebenslauf.typ`, `compiler.py`):**
  - Bundled OFL Inter typography matching `anschreiben.typ` (`#1E3A5F` Navy), JSON `sys_inputs` (zero markup injection), bilingual DE/EN section headings, verified 1-page visual PNG render and 100% clean top-to-bottom `pymupdf` ATS reading order.
- **Application PDF Bundler (`src/bewerbung/utils/pdf_bundler.py`):**
  - Dual export mode: **Separate ATS PDFs (ZIP)** (recommended for Personio/Workday/SuccessFactors) vs **Merged `Bewerbungsmappe.pdf`** (Anschreiben → Lebenslauf → attachments, deflate compressed, `< 5 MB` portal limit check).
- **Tab 4 & CLI Integration:** Added **Tab 4 (`4 · Lebenslauf & ATS Studio`)** to `app/streamlit_app.py` (with live rendered A4 Typst CV preview + instant bundler download) and `bewerbungshelfer cv` subcommand to `src/bewerbung/cli.py`.
- **Final KB Expansion (`knowledge/`):** Added 8 specialized norm/phrase/work-rule docs (ATS portals, non-CS pivot, early-semester zero-experience, salary framing, Arbeitszeugnis, EU Blue Card transition, short remaining study, GitHub evidence) + 2 independent gold exemplars (`abschlussarbeit_de_industry.md`, `junior_en_berlin_startup.md`) → **26 norm docs + 8 independent gold exemplars** (all 8 pass `linter.py` with 0 errors).

### Verification Snapshot (`v0.2.0`)
- **`pytest -v`:** **70 / 70 passed** (including 4-tab headless Streamlit `AppTest`, ATS single-column reading-order check, grounded bullet anti-hallucination guard, both bundler modes, and all 8 gold exemplars).
- **`ruff check src data_pipeline eval tests app`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 7 (Phase 4b): €0 Synthetic Data Engine, Live § 44b TDM Pull, 300 Personas, 600 Synthetic JDs & Multi-Teacher Pipeline

### Built & Verified (€0 Spend)
- **Live Real-JD Pull + Immediate § 44b Purge (`data_pipeline/derive_and_purge.py`):**
  - Pulled **600** live postings (350 Bundesagentur für Arbeit + 250 Arbeitnow, `0` source errors, respecting `robots.txt` & `TDM-Reservation` opt-outs), deduplicated via normalized `(title, company)` + 3-gram Jaccard (`>= 0.75`, dropping 38 duplicates), extracted **562 copyright-clean derived metadata records** into `data/derived/train_jd_fields.jsonl` (zero raw text snippets), and unconditionally purged `data/raw/week7_pull/` in `finally:` (`find data/raw -type f` = **`0` files**).
  - Live 2026 German market ground-truth captured: `72% DE / 27% EN / 1% mixed`, DE tone ~`67% Du / 33% Sie`, top skills `Python (217)`, `SQL (87)`, `Java (56)`, `Docker (51)`, `Kubernetes (50)`, `TypeScript (46)`, `C++ (46)`, `Linux/AWS/Azure (42 each)`, `C1 German required (138 / 25%)`.
- **300 Verified Training Personas (`data_pipeline/personas.py` → `data/synth/personas_300.jsonl` + `personas_review_30.jsonl`):**
  - 300 Pydantic-validated `CandidateProfile` objects, **300 unique names**, **32 origin countries**, **31 German university cities**, exact target quotas (`195` § 16b / `60` § 20 / `30` EU / `15` other; German CEFR `45 A1 / 90 A2 / 75 B1 / 45 B2 / 30 C1 / 15 native`), mathematically verified Modified Bavarian Formula grades, and realistic edge cases (`44` zero-corporate-exp, `65` non-CS pivots, `56` visa/admission gaps, `29` graduating `<6 mo`, `91` small-town relocators).
  - Programmatic anti-leakage assertion: **0 collisions** against frozen `eval/eval_set/personas_eval.jsonl` and `starter_personas.yaml`.
- **600 Copyright-Clean Synthetic JDs (`data_pipeline/synth_jds.py` → `data/synth/synth_jds_600.jsonl`):**
  - Grounded in derived German city weights (`390 DE / 210 EN`; `228 werkstudent`, `108 junior`, `84 praktikum_freiwillig`, `66 praktikum_pflicht`, `66 hiwi`, `48 abschlussarbeit`; `203 mittelstand`, `167 startup`, `153 konzern`, `77 research`), **600 unique fictional companies**, **300/300 personas paired (100%)**, and rich deterministic blocker variety (`76 GERMAN_LEVEL_GAP`, `73 LOCATION_MISMATCH`, `49 SHORT_REMAINING_STUDY`, `43 PFLICHTPRAKTIKUM_ONLY`, `107 photo_explicitly_forbidden`).
  - Programmatic anti-leakage assertion against all 100 frozen eval JDs + 30 traps: **`0` company leaks**, max word 5-gram Jaccard = **`0.0219`** (threshold `< 0.25`).
- **Resumable Multi-Teacher Synthesis Engine (`data_pipeline/multi_teacher.py`):**
  - Strict Apache-2.0 / MIT teacher registry (`mistralai/mistral-large-2512`, `qwen/qwen3.5-122b-a10b`, `deepseek/deepseek-v3.2`, plus local `qwen3.5:9b` for dry-runs); hard-blocks proprietary (`gpt-`, `claude-`, `gemini-`) and CC-BY-NC (`teuken`) models.
  - Rotates teachers evenly across all 4 tone archetypes using frozen `v0.1.0` Jinja prompts verbatim (`triage`, `writer`, `repair`, `critique`, `cv_tailor`), enforces a persisted hard `--max-cost-usd` safety circuit breaker, and automatically captures `(chosen, rejected)` ORPO preference pairs whenever a teacher draft fails the deterministic Gate and passes Call-3 repair.
- **3 Real Issues Caught & Fixed During Week-7 Verification:**
  1. **Realism Audit on `personas_review_30.jsonl`:** Caught European/DACH personas assigned South-Asian `B.Tech.` degrees → split into `CS_BACHELORS_SOUTH_ASIA` vs `CS_BACHELORS_GENERAL`.
  2. **Work-Mode Extraction Miss (`derive_and_purge.py`):** `infer_work_mode()` previously scanned only `description`, missing `(Hybrid)` in `location`/`title` → fixed to scan `title + location + description`.
  3. **Live Local Ollama Dry-Run (`multi_teacher.py`):** Added live per-task progress flushing and caught `critique` JSON truncation at `max_tokens=900` → bumped `critique` `max_tokens=2000` (`cv_tailor=1200`), then verified live resume end-to-end on local `qwen3.5:9b` (**€0.00**): **8 passing SFT rows across all 5 task types** (`2 triage`, `2 writer`, `1 repair`, `1 critique`, `2 cv_tailor`), **1 substantive ORPO pair captured** (`UNSUPPORTED_SKILL` caught & repaired), and **6 tasks skipped cleanly on resume**.

### Verification Snapshot (End of Week 7 — Ready for €0.35 OpenRouter Pilot)
- **`pytest -v`:** **79 / 79 passed** (including Week-7 `tests/test_week7_data_pipeline.py` covering guaranteed `finally:` § 44b purge, 300-persona quotas/anti-leakage, 600-JD stratification/5-gram anti-leakage, license guardrail, budget cap breaker, ORPO pair capture, resume, and empty `data/raw/` invariant).
- **`ruff check src data_pipeline eval tests app`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Week 8 (Phase 4c — €0 Pipeline Build): Filtering, Cross-Family Judging, Offline Dedup, Balanced ORPO Curation & `DATA_CARD.md`

### Built & Live-Verified (€0 Spend)
- **Multi-Stage Filtering, Dedup & ORPO Curation (`data_pipeline/filter_and_pairs.py`):**
  - **Stage 1 (Deterministic Gate + License):** Re-verifies permissive teacher license (`Apache-2.0`/`MIT` only), exact chat format, Pydantic JSON (`triage`/`critique`/`cv_tailor`), `<plan>+<letter>` structure, `linter.py` (`0` errors), `entity_grounding.py` (`0` unsupported claims), and optional LanguageTool (`<= 1.0 err/100w`).
  - **Stage 2 (Cross-Family Factuality Audit):** Calls local `gemma4:e4b` (`eval/judge.py`, €0) with resumable per-`sample_id` JSONL caching (`fact_judge_cache.jsonl`) to catch subtle semantic & cross-project attribution errors.
  - **Stage 3 (Offline Cosine Deduplication):** Pure-Python sparse TF-IDF (unigram + bigram) L2-normalized cosine similarity deduplicator (`< 0.85` threshold within each task), preserving highest-factuality / first-pass representatives.
  - **Stage 4 (Mandatory Frozen Eval Anti-Leakage Gate):** Programmatically asserts `0` eval persona IDs, `0` eval names, `0` eval companies, and max 5-gram Jaccard `< 0.25` against frozen `eval/eval_set/`.
  - **Stage 5 (Balanced ORPO Pair Builder):** Re-verifies every `chosen` draft against the deterministic Gate, exports TRL `ORPOTrainer` format (`prompt`, `chosen`, `rejected`), and strictly enforces **`<= 30%` surface / `>= 70%` substantive** preference balance.
  - **Stage 6 (Persona-Grouped Train/Val Split + Spot-Check Packet):** Splits `sft_train.jsonl` / `sft_val.jsonl` strictly grouped by `persona_id` (0% cross-split persona leakage) and exports stratified `spot_check.jsonl` + readable `spot_check.md`.
- **Hugging Face Dataset Card Generator (`data_pipeline/data_card.py` → `DATA_CARD.md`):**
  - Auto-generates Hugging Face YAML-tagged `DATA_CARD.md` (`license: cc-by-4.0`) from live verified artifacts with § 44b UrhG compliance, `Arbeitnow.com` + BA attribution, permissive teacher registry, exact 300-persona / 600-JD distributions, anti-leakage metrics, and one-command refresh after bulk OpenRouter synthesis.
- **OpenRouter Live Pricing Sync (`data_pipeline/multi_teacher.py`):**
  - Verified all 3 permissive OpenRouter slugs live via `/api/v1/models` and updated exact live pricing (`mistral-large-2512`: `$0.50/$1.50`, `qwen3.5-122b-a10b`: `$0.26/$2.08`, `deepseek-v3.2`: `$0.259/$0.80`).
- **Live €0 End-to-End Verification (`filter_and_pairs` + local `gemma4:e4b` on `local_dry_run`):**
  - Processed 8 SFT rows + 1 ORPO pair → `8/8` deterministic gate pass → **`gemma4:e4b` cross-family judge caught a real false project attribution** on `JD_TRAIN_002__writer` (local `qwen3.5:9b` claimed `FastAPI` inside the `LiDAR` project even though `FastAPI` was only in flat skills, not `proj_2.tech_stack`!) → `6` clean SFT rows (`3 train / 3 val`, persona-grouped), `1` valid substantive ORPO pair (`100%` substantive), `0` eval leaks (`max_5gram_jaccard = 0.0108`), and `spot_check.md` generated!

### Verification Snapshot (End of Week 8 €0 Build — Ready for Bulk Synthesis When Credits Added)
- **`pytest -v`:** **86 / 86 passed** in 4.52s (including `tests/test_week8_filter_and_datacard.py`).
- **`ruff check src data_pipeline eval tests app`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Weeks 9–10 (€0 Training, GGUF/Ollama Export, `MODEL_CARD.md` & `v0.1` vs `v1.0` Eval Report Build)

### Built & Verified (€0 Spend)
- **Production Kaggle `T4 x2` Training Notebook (`training/notebooks/train_qwen35_4b_kaggle.ipynb`):**
  - Built directly on empirically verified Week-0 Kaggle quirks (`CUDA_VISIBLE_DEVICES="0"`, `unsloth/Qwen3.5-4B`, `enable_thinking=False`, `<OUT_DIR>_gguf/` path check, `mmproj` filter, explicit Qwen3.5 ChatML `<|im_start|>`/`<|im_end|>` + empty `<think>\n\n</think>` `Modelfile`).
  - Stage 1: QLoRA SFT (`r=32`, `alpha=64`, `max_seq_len=3072`, assistant-only masked loss via `train_on_responses_only`, validation checkpoints, `training_metrics.json`).
  - Stage 2: Toggleable balanced ORPO alignment (`RUN_ORPO=True/False` for SFT-only vs SFT+ORPO ablation, `beta=0.1`, `PatchDPOTrainer()`).
  - Pre-export sanity inference check + 16-bit merge → `Q4_K_M` GGUF + SHA-256 checksum + optional Kaggle `HF_TOKEN` Hub push.
  - Every Python cell AST-validated in CI (`tests/test_week9_10_training_and_compare.py`).
- **Local Ollama Packaging & Model Card (`training/ollama_export.py`, `training/model_card.py` → `MODEL_CARD.md`):**
  - `prepare_ollama_bundle()` validates `.gguf`, writes canonical ChatML `Modelfile`, computes SHA-256 + GB size, and optionally executes `ollama create bewerbungshelfer-4b`.
  - `build_model_card_markdown()` generates Hugging Face-ready `MODEL_CARD.md` (`license: apache-2.0`, `base_model: Qwen/Qwen3.5-4B`) from real `v0.1` / `v1.0` eval summaries and `training_metrics.json`.
- **Version Comparison & Release Ship Gate (`eval/compare_versions.py` → `docs/TECH_REPORT.md`):**
  - Compares `v0.1` baselines (`zeroshot_9b`, `pipeline_9b`, untuned `pipeline_4b`) vs `v1.0` SFT-only ablation and `v1.0` SFT+ORPO distilled 4B with exact `Δ` pp tables and automated **v1.0 Ship Gate** (`Gate Pass >= 90%`, `1-Page PDF = 100%`, `0% Clichés/Leaks`, `Repair Rate < 66.7%`, `Fact Judge >= 4.20/5.0`).

### Verification Snapshot (All €0 Code Complete — Ready for OpenRouter Credits & Kaggle Run!)
- **`pytest -v`:** **90 / 90 passed** in 4.23s (including `tests/test_week9_10_training_and_compare.py`).
- **`ruff check src data_pipeline eval tests app training`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Live 50-Sample OpenRouter 3-Teacher Pilot (`$0.2047`) & Pipeline Calibration

### Measured Pilot Results (`data/synth/pilot_run/` & `curated_pilot_v2_run/`, gitignored)
- **Total Live Spend:** **`$0.2047` USD** (`111` OpenRouter API calls across 50 synthetic JDs, `triage` + `writer` + conditional `repair`):
  - `qwen/qwen3.5-122b-a10b`: `45` calls (`$0.0844`) — `19/19` triage, `16/19` writer, **`0/16` (`0%`) `PROFILE_ID_LEAK`**, **`14/16` (`87.5%`) calibrated `gemma4:e4b` PASS (`4.75/5.0`)**.
  - `mistralai/mistral-large-2512`: `41` calls (`$0.0908`) — `15/20` triage (`5` transient upstream `429` bursts), `13/15` writer, `1/13` `PROFILE_ID_LEAK`, **`8/12` (`66.7%`) calibrated `gemma4:e4b` PASS (`4.33/5.0`)**.
  - `deepseek/deepseek-v3.2`: `25` calls (`$0.0295`) — `11/11` triage, `11/11` writer, **`8/11` (`72.7%`) leaked internal `(exp_1)`/`(proj_1)` IDs** before the new linter guard, **`2/3` (`66.7%`) calibrated `gemma4:e4b` PASS (`4.33/5.0`)**.
- **Curated Pilot Funnel (`filter_and_pairs.py` + local €0 `gemma4:e4b`):**
  - `101` raw SFT → `92` after deterministic gate (`9` caught by new `PROFILE_ID_LEAK` rule) → **`85` after calibrated `gemma4:e4b` fact judge (`24/31 = 77.4%` writer pass, up from `20%` pre-calibration)** → `85` after TF-IDF cosine dedup (`0` near-dupes) → `78 train / 7 val` (persona-grouped), **`16` valid `100%`-substantive ORPO pairs**, **`0` eval leaks** (`max_5gram_jaccard = 0.0135`).
- **5 Pilot-Driven Surgical Fixes Shipped Before Bulk Run:**
  1. `src/bewerbung/checks/linter.py`: Added `PROFILE_ID_LEAK` error catching leaked `(exp_1)`/`(proj_2)`/`(edu_1)` IDs live on Call 2 so Call 3 repairs them cleanly (and yields ORPO pairs!).
  2. `src/bewerbung/llm/client.py`: Added 3-attempt exponential backoff (`2s → 5s → 10s`) on HTTP `429` (`RateLimitError`) and `5xx` `APIStatusError`.
  3. `src/bewerbung/checks/entity_grounding.py`: Expanded `_GAP_FRAMING_RE` for honest DE/EN gap acknowledgments (`"listed as a plus"`, `"quickly learning"`, `"noch nicht eingesetzt"`).
  4. `eval/judge.py`: Calibrated `judge_fact_grounding()` prompt & `_clean_judge_items()` filter to stop false-flagging target-company mentions and meta-negations (`"No direct attribution errors found"`).
  5. `data_pipeline/synth_jds.py` + `data/synth/synth_jds_600.jsonl`: Deduplicated `must_skills`/`nice_skills` (`dict.fromkeys`) eliminating duplicate skill strings (`"Kotlin or Kotlin"`).
- **Projected Full Bulk Synthesis Cost (600 JDs × 4 Tasks):** **`~$4.00–$5.50` total** (~3× cheaper than original `$15` estimate).

### Verification Snapshot (Pilot Complete — Ready for Full 600-JD Bulk Run)
- **`pytest -v`:** **93 / 93 passed** in 4.67s (added regression tests for `PROFILE_ID_LEAK`, `_clean_judge_items`, and honest gap framing).
- **`ruff check src data_pipeline eval tests app training`:** **All checks passed (0 errors).**

---

## 2026-12-05 — Full 600-JD Multi-Teacher Bulk Synthesis (`$4.49`) & €0 Local `gemma4:e4b` Curation Complete

### Measured Bulk Synthesis Results (`data/synth/bulk_run/`, gitignored)
- **Total Live Spend:** **`$4.4888` USD (~€4.15)** across **`2,761` OpenRouter API calls** (`99.35%` success rate, only 18 transient errors; `--workers 8` finished in ~72 min):
  - `deepseek/deepseek-v3.2`: `983` calls (**`$0.9947`**)
  - `qwen/qwen3.5-122b-a10b`: `900` calls (**`$1.6325`**)
  - `mistralai/mistral-large-2512`: `878` calls (**`$1.8616`**)
- **Raw Yield:** **`2,641` SFT rows** (`598` triage, `537` writer [`217` 1st-try + `320` repaired], `320` repair, `587` critique, `599` cv_tailor) + **`320` raw ORPO pairs**.

### Measured Curated Training Dataset (`data/synth/curated_bulk_run/`, €0 Local `gemma4:e4b`)
- **Multi-Stage Funnel (`filter_report.json`, refreshed in `DATA_CARD.md`):**
  - `2,641` raw SFT → **`2,641 / 2,641` (`100%`) Deterministic Gate PASS** (`0` dropped!) → **`2,525` after local `gemma4:e4b` cross-family fact judge (`421 / 537 = 78.4%` writer pass; `116` semantic drops)** → **`2,504` after TF-IDF cosine dedup (`< 0.85`, `21` near-dupes removed)**.
  - **Per-Teacher Fact Judge Scorecard (537 letters):** `deepseek-v3.2` **`168/194 (86.6%, 4.76/5)`**, `qwen3.5-122b-a10b` **`129/167 (77.2%, 4.59/5)`**, `mistral-large-2512` **`124/176 (70.5%, 4.45/5)`**.
  - **Persona-Grouped Split (`0` persona overlap):** **`2,312` `sft_train.jsonl`** (`276` personas) / **`192` `sft_val.jsonl`** (`24` personas) + **`100`-row `spot_check.md`**.
  - **Balanced ORPO Pairs (`orpo_pairs.jsonl`):** **`320` valid pairs** — **`318` substantive (`99.38%`)** / `2` surface (`0.63%`, strictly `<= 30%`).
  - **Frozen Eval Anti-Leakage Check:** `0` persona ID leaks, `0` name leaks, `0` company leaks, max 5-gram Jaccard = **`0.0139`** (`< 0.25`).
- **Critical Pre-Kaggle Token-Length Audit Catch:**
  - Measured actual curated prompt+response lengths per task: `cv_tailor` max ~1,060t, `triage` max ~1,913t, `repair` max ~2,341t, `critique` max ~2,408t, **`writer` median ~5,083t / max ~5,588t**.
  - Bumped `MAX_SEQ_LEN = 3072 → 6144` (and `ORPOConfig` `max_prompt_length=5044, max_completion_length=1100` + pre-ORPO `gc.collect()`/`cuda.empty_cache()`) in `training/notebooks/train_qwen35_4b_kaggle.ipynb`, AND bumped default Ollama `PARAMETER num_ctx 4096 → 8192` in both `train_qwen35_4b_kaggle.ipynb` and `training/ollama_export.py` so **0% of writer/ORPO assistant responses are truncated** during training or runtime inference!

### Verification Snapshot (Ready for Kaggle `T4 x2` QLoRA SFT + ORPO!)
- **`pytest -v`:** **93 / 93 passed** (including AST validation of updated Kaggle notebook & `DATA_CARD.md` checks).
- **`ruff check src data_pipeline eval tests app training`:** **All checks passed (0 errors).**
