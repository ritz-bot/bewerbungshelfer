# Bewerbungshelfer: Detailed Week-by-Week Execution Roadmap

**Companion execution guide to [PLAN.md](./PLAN.md)** (100% synced & hardened after full external review, 2026-12-04)

- **Verified Machine:** **Apple M2 Pro, 16 GB unified memory** (`uv`, `python3`, `ollama`, `git`, `docker` installed) — comfortably runs both 8–9B and 4B models locally via Ollama Metal.
- **Cadence:** Solo CS Master's student, part-time **~10–12 h/week** (~3–4 focused sessions/week, 2.5–3.5 h each). **No week exceeds 12 h.**
- **Total timeline:** **12 weeks + 3-day Week 0** (~137 hours total) to `v1.0.0`.
- **Milestones:** `v0.1.0` public working demo at **Week 5** (~64 h) → `v0.2.0` CV/ATS expansion at **Week 6** → `v1.0.0` distilled 4B local LLM + open dataset at **Week 12**.
- **Budget:** **€0** for `v0.1.0` & `v0.2.0`; **~€20–€25** one-time OpenRouter baseline for `v1.0.0` (~€15–€20 teacher synthesis + ~€3–€5 cross-family fact judge on 3,500 samples + ~€2 frontier eval; potentially **€0–€10** if Azure for Students credits allow 3rd-party open-weight serverless endpoints).
- **Rule of execution:** Every week has a binary **Exit Gate** and a **Fallback / Scope-Protection Rule**. Do not start next week's code until the current week's gate passes (or the fallback is explicitly triggered).

---

## Master Schedule Overview

| Week | Phase | Theme | Effort | Git Tag / Deliverable | Key Gate |
|---|---|---|---:|---|---|
| **Week 0** | Setup | Accounts/tools verify, repo skeleton, live BA/Arbeitnow + §44b opt-out check, 30-prompt bake-off (LT + manual), Kaggle `T4 x2` GGUF smoke test, rater outreach | ~7 h | `eval/bakeoff/results.md` | 1 Main (8–9B) + 1 Small (4B) pass JSON + Kaggle LoRA→GGUF→Ollama smoke test |
| **Week 1** | Phase 1a | `config/rules.yaml`, **12 core KB docs** + **4 gold exemplars**, draft Jinja prompts, deterministic core + **`defect_injector.py`** | ~11 h | `src/bewerbung/{kb,prompts,utils,checks}` | 100% unit test pass on salutation, Bavarian grade, linter, blockers, defect injector, KB router |
| **Week 2** | Phase 1b | 2–3 call pipeline, `<plan>/<letter>` stream parser, partial grounding, vendored Typst + **bundled OFL font** + 1-page check, CLI | ~11 h | `v0.1.0-alpha` (CLI) | CLI generates verified 1-page DIN 5008 PDF + Fit Report in <60s via Ollama |
| **Week 3** | Phase 1c | **25–30 held-out eval personas**, **100 rewritten eval JDs** (40 hand + 60 LLM-drafted/edited), 30 traps, 30 flawed letters → **FREEZE eval set**; `ARCHITECTURE.md` + 6–8 KB docs | ~11 h | `eval/eval_set/` (Frozen) | Complete copyright-clean eval set frozen before v0.1 eval & synthesis; `ARCHITECTURE.md` done |
| **Week 4** | Phase 2 | Streamlit 3-tab UI (+ 2 zero-LLM sidebar widgets), GitHub CI, `PRIVACY.md`, `CONTRIBUTING.md`, HF Space, 10–15 classmate beta | ~12 h | `v0.1.0-beta` + HF Space | Non-technical classmate gets a verified 1-page PDF in <5 min without help |
| **Week 5** | Phase 3 | Automated eval harness, calibrated judge, Human Round 1, fine-tuning gate, **FREEZE prompts at `v0.1.0`**, OpenRouter/Azure ToS check, EN README, public launch | ~12 h | **`v0.1.0`** (Public) | Calibrated eval report, prompts frozen, provider ToS verified, `v0.1.0` public |
| **Week 6** | Phase 4a | Dedicated `v0.2.0` CV/ATS week: Lebenslauf LLM audit, grounded bullet tailoring, `lebenslauf.typ`, `pdf_bundler.py`, Tab 4, remaining KB/exemplars | ~10 h | **`v0.2.0`** | Tab 4 live with green CI, ATS-verified single-column CV PDF + merger working |
| **Week 7** | Phase 4b | Pull ~600 real JDs (§44b opt-out check) → extract derived fields → **`purge_raw_jds.py` immediately**; 300 personas (excluding eval), 600 synth JDs, 50-sample pilot | ~11 h | `data_pipeline/` pilot | Raw JDs purged; 30 hand-checked personas; 50-sample multi-teacher pilot passes ≥80% gate |
| **Week 8** | Phase 4c | Bulk synthesis (~3.5K raw), strict filtering (incl. 3.5K fact judge), 1K balanced preference pairs (≤30% surface), **100 stratified rows spot check**, `DATA_CARD.md` | ~12 h | `DATA_CARD.md` (draft) | ≥2,000 clean SFT + ~1,000 pairs, 0 eval overlap, <15% human spot defect |
| **Week 9** | Phase 4d | Kaggle `T4 x2` QLoRA SFT + ORPO on 4B (+ conditional 9B), full ablation matrix | ~10 h | `eval/ablations.md` | Call-1 JSON ≥98% (zero format bleeding); 4B SFT/ORPO beats prompted 4B clearly |
| **Week 10** | Phase 4e | LoRA merge, GGUF `Q4_K_M`/`Q5_K_M` export, quant-drop & RAM audit, Ollama Modelfile, `MODEL_CARD.md` | ~10 h | `v1.0.0-rc1` | GGUF runs smoothly locally with no quality cliff vs pre-quant eval |
| **Week 11** | Phase 5a | Human Eval Round 2 (3 raters × 35–40 blinded), failure clustering, max 1 targeted fix + retrain pass | ~10 h | `eval/v1.0_report.md` | All v1.0 automated + human release gates verified |
| **Week 12** | Phase 5b | Open-source launch (`v1.0.0`), HF Models/Datasets/Ollama Hub, **60s GIF + DE README + `CHANGELOG.md` + `docs/TECH_REPORT.md`**, community launch | ~10 h | **`v1.0.0`** (Public) | All artifacts live, 3-line quickstart verified on clean environment |
| **Weeks 13+** | Phase 6 | *(Optional, post-v1.0 only)* FastAPI wrapper, DE interview coach, local voice (`faster-whisper` + Piper) | — | `v1.1.0` | Strictly deferred until `v1.0.0` passes every gate |

---

## Week 0 (Days 1–3, ~7 h): Accounts/Tools Verify, Repo Skeleton, API Checks, Bake-Off & Rater Outreach

**Goal:** Eliminate every technical unknown before Week 1: confirm accounts/tools, live-test BA & Arbeitnow APIs (with §44b opt-out check), check exact HF `LICENSE` files, pick 1 Main + 1 Small model via 30-prompt bake-off (using LanguageTool + manual scoring — zero Week-1 linter dependency), prove Kaggle `T4 x2` LoRA→GGUF→Ollama works end-to-end, and line up human raters.

### Session 0.1 — Hardware/Accounts Pre-Flight & Repo Skeleton (~2 h)
- [ ] **Pre-flight checklist (all verified before coding):**
  - Local machine verified: **Apple M2 Pro, 16 GB RAM** (`uv`, `python3`, `ollama`, `git`, `docker` installed).
  - Run `ollama --version` and update Ollama if needed to ensure support for `qwen3.5`, `gemma4`, and `ministral-3` (all confirmed in Ollama Library).
  - Confirm **Kaggle account is phone-verified** (required to unlock 30 GPU-h/week `T4 x2` quota).
  - Confirm **Hugging Face account + write access token** is ready.
  - Package name `bewerbungshelfer` checked free on PyPI, HF, and Ollama (re-verify right before publishing).
- [ ] Initialize repo with `uv init`, `pyproject.toml` (Python 3.11+, `pydantic>=2`, `openai`, `pymupdf`, `typst`, `jinja2`, `pyyaml`, `httpx`, `rank-bm25`, `streamlit`; dev: `pytest`, `ruff`). Verify `uv run python -c "import typst; print('ok')"` works on macOS.
- [ ] Create directory layout matching [PLAN.md §9](./PLAN.md#L390-L418).
- [ ] Configure `.gitignore` to **strictly ignore** `data/raw/`, `.env`, `*.gguf`, and local scratch PDFs.
- [ ] Implement `src/bewerbung/llm/client.py` (OpenAI-compatible client supporting Ollama `http://localhost:11434/v1`, OpenRouter, vLLM, HF Inference, with `enable_thinking=False` toggle for Qwen3.5).
- [ ] Implement core Pydantic v2 models in `src/bewerbung/parsing/schemas.py`: `CandidateProfile`, `ParsedJD`, `HardBlocker`, `FitReport`, `LetterPlan`, `GateResult`.

### Session 0.2 — Live API Verification (§44b Opt-Out Check) & Mini Job Pull (~1.5 h)
- [ ] **Live `curl` sanity test (BA Jobsuche API):** verify `GET /pc/v6/jobs` (`X-API-Key: jobboerse-jobsuche`) → extract `referenznummer` → Base64-encode → verify `GET /pc/v4/jobdetails/{b64}` returns `stellenbeschreibung` / `stellenangebotsBeschreibung`. Document working payload in `data_pipeline/README.md`.
- [ ] **§44b Machine-Readable Opt-Out Check:** inspect `robots.txt` and HTTP TDM response headers (`TDM-Reservation`) for BA API & Arbeitnow API; build a reusable `check_tdm_optout()` helper into both collectors.
- [ ] **Live test (Arbeitnow API):** verify `GET https://www.arbeitnow.com/api/job-board-api` JSON schema; add required `Arbeitnow.com` attribution linkback note to `README.md`.
- [ ] Write minimal `data_pipeline/ba_collector.py` and `data_pipeline/arbeitnow_collector.py` (`len(description) >= 500` filter + opt-out check). Pull **40 sample JDs** (Werkstudent, Praktikum, HiWi/Thesis, Junior; DE & EN) into gitignored `data/raw/week0_sample/`.
- [ ] Select 10 diverse JDs + write 3 quick synthetic personas → **30 bake-off prompts**.

### Session 0.3 — License Audit, 30-Prompt Bake-Off & Kaggle GGUF Smoke Test (~3 h)
- [ ] Manually inspect the exact HF `LICENSE` file for each candidate before pulling:
  - Main (8–9B): `Qwen/Qwen3.5-9B`, `mistralai/Ministral-3-8B-Instruct-2512`
  - Small (≈4B): `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`
  - *(Skip `openGPT-X/Teuken-7B-instruct-v0.6` — CC-BY-NC-4.0.)*
- [ ] Write `eval/bakeoff/run_bakeoff.py` and run all 30 prompts across the 4 models via local Ollama (M2 Pro 16 GB). Measure:
  1. Call-1 JSON first-try Pydantic pass rate (%)
  2. Generation speed (`tokens/sec`) on M2 Pro
  3. **Peak RAM / VRAM (GB)** (compare `Gemma-4-E4B` ~8B total params vs `Qwen3.5-4B` for 8 GB student laptop viability)
  4. **LanguageTool (`de-DE`, Docker or public API) errors per 100 words** *(custom linter is built in Week 1, not required here)*
  5. Blind 1–5 naturalness score (outputs shuffled, model names hidden)
- [ ] **Mandatory Fine-Tune → GGUF Smoke Test (Kaggle `T4 x2`):**
  - Run a 10-step dummy QLoRA in Unsloth on top Main & Small candidates → merge → export `Q4_K_M` GGUF → run in local Ollama.
  - **Hard rule:** Disqualify any candidate whose text-only LoRA→GGUF export breaks.
- [ ] Save results in `eval/bakeoff/results.md`, lock **1 Main model** + **1 Small model**, and purge `data/raw/week0_sample/` once done.

### Session 0.4 — Lead-Time Rater Outreach (~0.5 h)
- [ ] Message **5–6 potential native/C1+ German raters** (RPTU Career Service, German CS classmates, language tandem partners) so at least **3 confirm** for **Week 5** (~1.5–2 h blind rating of 35 letters, credited in README).

### Week 0 Exit Gate & Fallback
- **Exit Gate:** Accounts/tools verified (`ollama`, `typst`, Kaggle GPU, HF token); BA + Arbeitnow scripts pull real JDs ≥500 chars with opt-out check; `eval/bakeoff/results.md` committed; chosen Main & Small models pass JSON + Kaggle Unsloth→GGUF→Ollama smoke test; rater outreach sent.
- **Fallback:** If `Ministral-3-8B` or `Gemma-4-E4B` hits Unsloth/GGUF friction, immediately standardize on `Qwen/Qwen3.5-9B` + `Qwen/Qwen3.5-4B` (or `Qwen3-8B`/`Qwen3-4B` if Gated DeltaNet hits a `llama.cpp` bug) rather than spending >2 h debugging frameworks.

---

## Week 1 (Phase 1a, ~11 h): Core KB (12 Docs + 4 Exemplars), Draft Prompts & Deterministic Core + Defect Injector

**Goal:** Build a lean, rock-solid deterministic core (including `defect_injector.py` right alongside `linter.py`) and the 12 highest-impact KB docs + 4 core exemplars — keeping scope strictly ≤11 h.

### Session 1.1 — Configurable Legal Rules & 12 Core KB Docs (~4 h)
- [ ] Create `config/rules.yaml` storing all time-sensitive legal numbers & rule lists with `source_url` and `last_verified` dates:
  - `§16b AufenthG`: 140 full (>4 h) / 280 half (≤4 h) days/yr, 20 h/week lecture rule, HiWi & Pflichtpraktikum exemptions, note overriding older 120/240 plastic cards, `outdated_patterns`.
  - `§20 AufenthG`: 18 months post-graduation, unrestricted work while searching.
  - Banned clichés, anglicism patterns, DIN 5008 word-count bounds (250–450 words).
- [ ] Author **12 high-impact core Markdown KB docs** in `knowledge/` with YAML frontmatter (`id`, `roles`, `languages`, `applicant_types`, `tone`, `last_verified`, `sources`):
  - Core Anschreiben structure & DIN 5008, DE formal register & salutations, EN-posting German-style conventions, Du vs Sie, clichés/anglicisms, photo policy (AGG), Werkstudent norms, Praktikum (Pflicht vs freiwillig), §16b student permit rules, §20 graduate permit rules, Anlagen checklist, CEFR honesty & gap framing.
  - *(Remaining 15–20 specialized KB docs — HiWi/DFKI/Fraunhofer, Konzern vs Startup nuances, CV details — are added incrementally in Weeks 3 & 6.)*
- [ ] Implement `src/bewerbung/kb/router.py` (~60 lines deterministic YAML tag matcher + optional `rank-bm25`).

### Session 1.2 — 4 Core Gold Exemplars & Draft Jinja Prompts (~2.5 h)
- [ ] Write **4 core gold exemplar letters** (`knowledge/exemplars/`):
  1. Werkstudent DE (Mittelstand/Konzern)
  2. Werkstudent / Intern EN (startup/international tech, German structure)
  3. Praktikum DE (Pflichtpraktikum)
  4. Entry-level / HiWi DE (`Prof.` salutation or §20 graduate reassurance)
  - *(Share early with 1 German native classmate for quick review; remaining 4–6 exemplars added in Weeks 3 & 6.)*
- [ ] Write **draft Jinja prompt templates** in `src/bewerbung/prompts/`:
  - `profile_extract.jinja` (Call 0: CV text → `CandidateProfile` JSON)
  - `triage.jinja` (Call 1: strict small JSON, `ParsedJD` + `HardBlocker[]` + `FitReport`)
  - `writer.jinja` (Call 2: strict `<plan>...</plan><letter>...</letter>` format)
  - `repair.jinja` (Call 3: minimal targeted edit given exact gate error list)
  - `critique.jinja` (for Bewerbungs-Check & v0.2)
  - *(Note: Prompts iterate freely during Weeks 2–4 testing/beta and are **frozen at the `v0.1.0` tag in Week 5** before synthetic data generation.)*

### Session 1.3 — Deterministic Modules, Defect Injector & Unit Tests (~4.5 h)
- [ ] Implement `src/bewerbung/utils/salutation.py` (Duden/DIN 5008: address block `Frau Prof. Dr. Anna Schmidt`; salutation spells out `Professor`/`Professorin` & drops `Dr.`; `Dr.` alone stays `Dr.`; never infers gender from first name).
- [ ] Implement `src/bewerbung/utils/grade_conversion.py` (Modified Bavarian formula with required user-supplied `N_min`, non-binding country presets, Anabin/uni-assist note).
- [ ] Implement `src/bewerbung/checks/linter.py` (`<plan>/<letter>` XML tag & English meta-text leak guard, `Sie/Ihnen/Ihr/Ihre` caps, lowercase after salutation comma, closing without comma, DIN date/number formats, clichés/anglicisms, word count 250–450, outdated `120/240` detector reading `config/rules.yaml`).
- [ ] Implement `src/bewerbung/checks/blockers.py` (DE/EN detect, Du/Sie detect, hard-blocker regex scan: C1/verhandlungssicher, Pflichtpraktikum-only, onsite city mismatch, remaining study time <6 mo).
- [ ] Implement `data_pipeline/defect_injector.py` right beside `linter.py` (mirrors linter rules to programmatically inject known ground-truth defects into letters & CVs — needed for Week 3 flawed eval cases and Week 7–8 synthesis).
- [ ] Write full `pytest` suite (`tests/test_salutation.py`, `test_grade_conversion.py`, `test_linter.py`, `test_blockers.py`, `test_defect_injector.py`, `test_kb_router.py`).

### Week 1 Exit Gate & Fallback
- **Exit Gate:** `pytest` passes 100% (covering `Prof. Dr.`, unknown gender, `120/240`, XML tag leaks, defect injector round-trip detection, and `werkstudent × non_eu_student` KB routing); 12 core KB docs + 4 exemplars committed.
- **Fallback:** If native review of the 4 exemplars isn't back yet, commit drafts with `# TODO: native review` and collect feedback during Week 4 beta.

---

## Week 2 (Phase 1b, ~11 h): 2–3 Call Pipeline, Bundled-Font Typst PDF, Partial Grounding & CLI

**Goal:** Build the end-to-end local CLI pipeline producing a guaranteed 1-page DIN 5008 PDF (with a bundled OFL font so macOS and Linux HF Space render identically) in <60 s via Ollama.

### Session 2.1 — CV Parser, Structured LLM Helpers & Stateful Stream Parser (~3.5 h)
- [ ] Implement `src/bewerbung/parsing/cv_parser.py`:
  - `pymupdf` text extraction + **ATS Reading-Order Sanity Check** (flags multi-column scrambling, image-only PDFs <100 chars, broken ligatures).
  - Call 0 (`profile_extract.jinja`, thinking OFF) → validate into `CandidateProfile` JSON + local cache (`~/.cache/bewerbungshelfer/profile.json`).
- [ ] Implement `src/bewerbung/llm/structured.py`:
  - Thinking-token stripper (`<think>...</think>` safety net).
  - Pydantic JSON parser with **1 automatic repair retry** on schema failure.
  - **Stateful `<plan>...</plan><letter>...</letter>` stream parser** emitting typed events (`("plan", chunk)` vs `("letter", chunk)`).

### Session 2.2 — Pipeline Orchestrator, Partial Grounding & LanguageTool Adapter (~4 h)
- [ ] Implement `src/bewerbung/pipeline/triage.py` (Call 1: JD parse + hard-blocker triage + deterministic keyword pre-match vs `profile.json`).
- [ ] Implement `src/bewerbung/pipeline/writer.py` (Call 2: KB-routed context + deterministic salutation/header + streamed `<plan>` + `<letter>`).
- [ ] Implement `src/bewerbung/checks/entity_grounding.py` (local partial grounding: extracts tech skills/tools, numbers/metrics, employers, degrees, CEFR levels → checks against `profile.json` and returns highlight spans).
- [ ] Implement `src/bewerbung/checks/languagetool.py` (3-mode adapter: `off` default, `docker` at `localhost:8010`, opt-in `public_api` with privacy warning + tech-term whitelist).
- [ ] Implement `src/bewerbung/pipeline/repair.py` (Call 3: triggered **only** when deterministic gate fails; 1 targeted repair pass given exact error list).

### Session 2.3 — Vendored Offline Typst + Bundled OFL Font + CLI (`v0.1.0-alpha`) (~3.5 h)
- [ ] Bundle an OFL font (e.g., `Inter` or `Source Sans 3`) inside `src/bewerbung/render/fonts/` **now** so macOS dev and Linux HF Space produce identical line wraps and page counts.
- [ ] Create offline vendored DIN 5008 template `src/bewerbung/render/templates/anschreiben.typ` (no runtime internet package fetch; A4 folding marks, DIN-lang address window, Ort/Datum, Betreff, Anrede, body, closing, Anlagen).
- [ ] Implement `src/bewerbung/render/compiler.py`: compile via `typst` Python package (<100 ms) using bundled font path + programmatically assert `len(pymupdf.open(pdf)) == 1` (if `> 1`, gate returns `"OVERFLOW"` so Call 3 tightens text) + auto-name `Anschreiben_<RoleSlug>_<Vorname>_<Nachname>.pdf`.
- [ ] Wire `src/bewerbung/cli.py` (`bewerbung generate`, `bewerbung check`, `bewerbung parse-cv`) and test end-to-end on 10 sample JDs. Tag `v0.1.0-alpha`.

### Week 2 Exit Gate & Fallback
- **Exit Gate:** `bewerbung generate --jd ... --cv ...` outputs a verified **1-page** DIN 5008 PDF + Fit Report + Grounding Audit in **< 60 s** via Ollama across 10 test cases; bundled-font Typst test passes in `pytest`.
- **Fallback:** If Call 3 repair occasionally fails to shrink a 2-page overflow to 1 page, add a strict word-target parameter (`max_words=360`) on the repair retry prompt.

---

## Week 3 (Phase 1c, ~11 h): Copyright-Clean Eval Set Freeze, Architecture Doc & KB Expansion

**Goal:** Build and **permanently freeze** the complete, copyright-clean held-out evaluation suite (personas + 100 rewritten JDs + 30 traps + 30 flawed letters) *before* v0.1 evaluation or Week-7 synthesis — plus document the system architecture and expand the KB.

### Session 3.1 — 25–30 Held-Out Eval Personas + 40 Hand-Rewritten Eval JDs (~4.5 h)
- [ ] Hand-write **25–30 diverse held-out eval personas** (`eval/eval_set/personas_eval.jsonl` — varied origins, A1–C1 German, study gaps, non-CS pivots, graduating soon, Kaiserslautern → Munich/Berlin relocation cases). These IDs/profiles are **permanently excluded** from Week-7 training persona generation.
- [ ] Inspect real career-page postings (DFKI, Fraunhofer, SAP, Bosch, Siemens, Mittelstand, startups) as structural inspiration and **hand-rewrite 40 core eval JDs** in your own words (stratified DE/EN × Werkstudent/Praktikum/HiWi/Junior).

### Session 3.2 — Remaining 60 Eval JDs + 30 Traps + 30 Flawed Letters → FREEZE (~4 h)
- [ ] Draft the remaining **60 rewritten eval JDs** with LLM assistance from structured outlines, then **hand-edit every single one** (~3 min each, ~3 h total) for German realism and zero verbatim copying → **100 complete copyright-clean eval JDs** (`eval/eval_set/jds_100.jsonl`), paired deterministically with the 25–30 eval personas.
- [ ] Author **30 trap cases** (`eval/eval_set/traps_30.jsonl`: `Prof. Dr.`, unknown-gender contact, Du startup, A1 vs C1-only, Pflichtpraktikum-only, remaining study time <6 mo, missing key skill, outdated `120/240` trap, EN posting).
- [ ] Generate **30 programmatically flawed letters** (`eval/eval_set/flawed_30.jsonl`) with known ground-truth defect lists using Week-1's `defect_injector.py`.
- [ ] **FREEZE `eval/eval_set/`** in git (checksum lock file `eval/eval_set/SHA256SUMS`). Never train on or tune prompts against individual eval rows.

### Session 3.3 — `docs/ARCHITECTURE.md` & KB Expansion (~2.5 h)
- [ ] Write `docs/ARCHITECTURE.md` (Call 0→1→2→Gate→3 diagram, Metadata KB vs Vector RAG rationale, `<plan>/<letter>` stream parser, honest partial vs LLM fact-checking table).
- [ ] Add **6–8 additional KB docs & 2–3 gold exemplars** (HiWi/DFKI/Fraunhofer norms, Startup vs Konzern tone guides, Junior/§20 templates).

### Week 3 Exit Gate & Fallback
- **Exit Gate:** `eval/eval_set/` contains 25–30 eval personas, 100 rewritten copyright-clean JDs, 30 traps, 30 flawed letters with `SHA256SUMS` frozen; `docs/ARCHITECTURE.md` committed.
- **Fallback:** If editing all 60 LLM-assisted JDs runs long, lock 70 eval JDs by end of Week 3 and finish the final 30 before Session 5.1 (still strictly before Week-5 eval & Week-7 synthesis).

---

## Week 4 (Phase 2, ~12 h): v0.1 Streamlit Demo, CI, HF Space & Private Beta

**Goal:** Ship a clean, private-first 3-tab Streamlit UI (+ 2 zero-LLM sidebar widgets), green GitHub CI, live HF Space, and validate real-world UX with 10–15 international classmates.

### Session 4.1 — Streamlit UI (3 Tabs + 2 Zero-LLM Sidebar Widgets) (~5 h)
- [ ] Build `app/streamlit_app.py`:
  - **Sidebar:** CV upload → instant **ATS PDF Parse Preview** + cached editable `profile.json` + **Bavarian Grade Calculator** widget (explicit `N_min`) + Backend Selector (**Local Ollama** default with "100% Local & Private" badge vs **External BYOK Endpoint** with mandatory privacy banner: *"Your CV & JD will be sent to this external provider"*).
  - **Tab 1 — Job Fit & Triage:** JD paste → language/tone detect, **Hard-Blocker Alerts**, requirement→evidence pre-match table, user checkpoint checkboxes to toggle points before generating.
  - **Tab 2 — Anschreiben Studio:** streams `<letter>` live, tucks `<plan>` into collapsible expander, highlights unsupported claims in red labeled **"Partial Local Fact Check — verify every claim before sending"**, offers 1-page DIN 5008 PDF download, Plain-Text ATS Portal Copy, Pre-Send Checklist, and On-Demand English Translation button.
  - **Tab 3 — Bewerbungs-Check (0-LLM Instant Linter):** paste any draft → instant rule, `Sie`-caps, salutation, cliché, outdated `120/240`, and word-count audit.

### Session 4.2 — GitHub CI, Privacy/Contributing Docs & HF Space (~3.5 h)
- [ ] Add `.github/workflows/ci.yml`: Job 1 (`ruff` + `pytest` incl. bundled-font Typst 1-page test); Job 2 (LanguageTool Docker service running smoke checks on 20 sample outputs).
- [ ] Write `PRIVACY.md` (zero telemetry, local-first guarantee, BYOK disclosure), `CONTRIBUTING.md` (how German speakers can PR `knowledge/*.md` without Python), and GitHub Issue templates (`beta-feedback.yml`, `kb-correction.yml`).
- [ ] Deploy **HF Space** (free CPU Basic): instant 0-LLM tools (`Bewerbungs-Check`, ATS Parse Preview, Bavarian Calculator, Typst PDF) + BYOK AI generation with explicit privacy notice (**never** embed your own paid API key).

### Session 4.3 — Private Beta with 10–15 International Classmates (~3.5 h)
- [ ] Share HF Space + 3-line local Ollama setup in RPTU Kaiserslautern / international CS student groups.
- [ ] Collect feedback from 10–15 beta testers (watch 2–3 use it live); fix P0 UX, parsing, and prompt issues; tag `v0.1.0-beta`.

### Week 4 Exit Gate & Fallback
- **Exit Gate:** Non-technical classmate generates a verified 1-page PDF (or audits a draft) in **< 5 minutes** without hand-holding; CI green; HF Space live.
- **Fallback:** If beta testers hit slow CV-parsing or JSON failures on specific real PDFs, add defensive `pymupdf` cleanup + plain-text CV paste fallback box in the sidebar.

---

## Week 5 (Phase 3, ~12 h): Eval Harness, Human Round 1, Prompt Freeze, ToS Check & Public `v0.1.0`

**Goal:** Run rigorous automated + blind human evaluation of `v0.1.0`, calibrate the LLM judge, **freeze canonical Jinja prompts**, verify synthetic-data provider ToS/Azure credits, and launch **`v0.1.0`** publicly!

### Session 5.1 — Automated Eval Harness & 4-System Run (~4.5 h)
- [ ] Implement `eval/auto_metrics.py` (runs full metrics on frozen 100 JD×persona + 30 trap + 30 flawed cases: Call-1 JSON first-try pass, linter + leak guard, 1-page PDF, LanguageTool Docker errors/100w, cliché rate, hard-blocker recall, critique P/R).
- [ ] Implement `eval/judge.py` (cross-family Fact-Grounding Judge + order-randomized pairwise A/B rubric judge).
- [ ] Run automated eval across 4 systems (run local Ollama batches overnight if needed on M2 Pro):
  1. Zero-shot Main (8–9B)
  2. Prompted Pipeline + Main (8–9B)
  3. Prompted Pipeline + Small (4B)
  4. Frontier Baseline (GPT / Claude / Gemini — ~€2 total)

### Session 5.2 — Human Eval Round 1 & Judge Calibration (~4 h)
- [ ] Send blinded, shuffled rating packet (**35–40 letters per rater**) to your **3 native/C1+ raters** (Prompted 9B, Prompted 4B, Frontier baseline, + 3–5 human reference letters).
- [ ] Implement `eval/calibrate.py`: compute inter-rater agreement + LLM-judge vs human Spearman $\rho$ / Cohen's $\kappa$ per dimension (trust judge only on dimensions where $\kappa/\rho \ge 0.5$).

### Session 5.3 — Fine-Tuning Gate, Prompt Freeze, Provider ToS Check & Public `v0.1.0` (~3.5 h)
- [ ] Write `eval/v0.1_report.md` + explicit **Fine-Tuning Decision Gate**:
  - Primary target: distill into **4B laptop model**; fine-tune 8–9B *only if* Prompted 9B scored `< 4.0/5` on Register/Sprachrichtigkeit or `> 0.2` cliché rate.
- [ ] **FREEZE canonical Jinja prompts (`src/bewerbung/prompts/*.jinja`) at the `v0.1.0` tag** — these exact prompts will now be used verbatim in Week 7–8 synthesis, Week 9 SFT, and runtime inference.
- [ ] **Pre-Synthesis Provider Audit (required before Week 7):**
  - Check **OpenRouter + upstream inference provider ToS** for `Mistral Large 3`, `Qwen3.5-122B/397B`, and `DeepSeek-V3.2` to verify zero added output-training restrictions.
  - Test **Azure for Students ($100 credits)** on Azure AI Foundry to see if 3rd-party open-weight serverless models run without a credit card; if blocked, confirm OpenRouter (~€20–€25 baseline) for Weeks 7–8.
- [ ] Publish clean **English `README.md`** (3 quickstarts, bake-off + v0.1 eval tables, `Arbeitnow.com` attribution linkback; German README & 60s GIF move to Week 12 `v1.0.0`) and tag **`v0.1.0`** publicly!

### Week 5 Exit Gate & Fallback
- **Exit Gate:** `v0.1.0` publicly released with automated + Round-1 human eval report, prompts frozen, and synthesis provider ToS/credits settled.
- **Fallback:** If only 2 of 3 raters finish by end of Week 5, publish `v0.1.0` noting `n=2 raters (preliminary)` and merge rater #3 in Week 6.

---

## Week 6 (Phase 4a, ~10 h): Dedicated `v0.2.0` CV/ATS Features & Final KB Completion

**Goal:** Build and ship the full `v0.2.0` Lebenslauf & ATS feature set cleanly in its own dedicated week (keeping synthesis work completely separate so neither slips!).

### Session 6.1 — Lebenslauf Audit, Grounded Bullet Tailoring & ATS Typst CV (~5 h)
- [ ] Implement `src/bewerbung/pipeline/critique.py`: German-norms Lebenslauf audit (flags gaps >3 mo, missing CEFR levels, home-country items like religion/parents' names/IDs/marital status, missing GitHub/portfolio) + JD-grounded CV bullet rewrites (strictly 0 invented experience).
- [ ] Create offline single-column Typst CV template `src/bewerbung/render/templates/lebenslauf.typ` using the **bundled OFL font**; write `pytest` verifying clean `pymupdf` reading order (100% ATS-safe) and clean 1–2 page layout.
- [ ] Implement `src/bewerbung/utils/pdf_bundler.py` (export mode toggle: **Separate ATS PDFs** vs **Merged `Bewerbungsmappe.pdf` < 5 MB** with clean naming).

### Session 6.2 — Tab 4 Integration, Remaining KB Docs & `v0.2.0` Release (~5 h)
- [ ] Add Tab 4 (**Lebenslauf & ATS Check**) to `app/streamlit_app.py` + update HF Space.
- [ ] Add remaining 7–15 specialized KB docs & 2–3 gold exemplars (finishing the target 25–35 KB docs + 8–10 exemplars total).
- [ ] Run full CI (`ruff`, `pytest`, LT smoke) and tag **`v0.2.0`**.

### Week 6 Exit Gate & Fallback
- **Exit Gate:** `v0.2.0` tagged with green CI; Tab 4 delivers ATS-verified CV audit, grounded bullet tailoring, Typst CV PDF, and optional `Bewerbungsmappe.pdf` merge.
- **Fallback:** If Typst CV edge cases (long multi-page experience lists) eat time, ship CV audit + bullet tailoring + PDF merger in `v0.2.0` and keep `lebenslauf.typ` as a minimal 1-page student template.

---

## Week 7 (Phase 4b, ~11 h): Real JD Pull + §44b Purge, Personas, Synthetic JDs & 50-Sample Pilot

**Goal:** Collect real JDs for training inspiration and purge raw texts *immediately* under §44b, generate 300 training personas (excluding eval personas) + 600 synthetic JDs, and validate the multi-teacher pipeline on a cheap 50-sample pilot before bulk spend.

### Session 7.1 — 600-JD Pull, Derived Extraction & Immediate §44b Purge (~3 h)
- [ ] Run `ba_collector.py` + `arbeitnow_collector.py` (with `check_tdm_optout()` enabled) → collect ~600 real German/English tech JDs, deduplicate (MinHash), extract derived structured fields (`data/derived/train_jd_fields.jsonl` + source URLs).
- [ ] Immediately run `data_pipeline/purge_raw_jds.py` to delete all raw third-party JD texts right after derived-field extraction (§44b Abs. 2 S. 2 UrhG compliance — minimizes raw retention window to minutes!).

### Session 7.2 — 300 Training Personas & 600 Synthetic JDs (~4 h)
- [ ] Build `data_pipeline/personas.py` → generate **300 YAML training personas** (`data/synth/personas_300.jsonl`) reflecting real international student distributions (skewed A1–B1 + B2–C1; study gaps, non-CS pivot, graduating soon, relocation cases), **programmatically excluding all 25–30 Week-3 eval personas**.
- [ ] **Hand-review 30 random training personas** for realism; patch generator if repetitive.
- [ ] Build `data_pipeline/synth_jds.py` → generate **~600 copyright-clean synthetic JDs** from the derived fields (stratified across role × domain × DE/EN × Konzern/Mittelstand/Startup/Research). Verify 0 overlap with frozen `eval/eval_set/jds_100.jsonl`.

### Session 7.3 — Multi-Teacher Pipeline & 50-Sample Pilot (~4 h)
- [ ] Build `data_pipeline/multi_teacher.py`:
  - Rotates **3 Apache-2.0 / MIT teachers** (`Mistral Large 3`, `Qwen3.5-122B-A10B` / `397B-A17B`, `DeepSeek-V3.2`) across 4 tone archetypes (`Konzern-formal`, `Mittelstand-direct`, `Startup-Du`, `Research-academic`).
  - Uses the **frozen `v0.1.0` Jinja prompts** verbatim!
  - Saves both passing outputs AND gate-failed raw outputs + repairs (so nothing is discarded).
- [ ] Run a **50-sample pilot** (~€0.35) → manually inspect German naturalness, `<plan>/<letter>` compliance, and zero hallucinations before Week 8 bulk run.

### Week 7 Exit Gate & Fallback
- **Exit Gate:** `data/raw/` is empty/purged; 300 training personas (30 hand-checked, 0 eval overlap) + 600 synthetic JDs generated; 50-sample multi-teacher pilot achieves ≥80% gate pass rate.
- **Fallback:** If one teacher API has rate-limit or quality quirks, rotate the best 2 permissive teachers (`Mistral Large 3` + `DeepSeek-V3.2`).

---

## Week 8 (Phase 4c, ~12 h): Bulk Synthesis, Filtering, Preference Pairs, 100-Row Audit & Data Card

**Goal:** Generate, strictly filter, and audit the complete open-source training dataset (`~2,000+ SFT` + `~1,000 balanced preference pairs`) within the ~€20–€25 budget and zero eval contamination.

### Session 8.1 — Bulk Multi-Teacher Synthesis (~3.5 h)
- [ ] Run `data_pipeline/multi_teacher.py` (async with resume/checkpointing) to generate **~3,500 raw examples**:
  - Call-1 JD parse + triage JSON (~700 raw → target ~500 clean)
  - Call-2 Plan + Anschreiben DE/EN (~1,600 raw → target ~900 clean: 650 DE / 250 EN)
  - Critique with injected defects via Week-1 `defect_injector.py` (~500 raw → target ~300 clean)
  - CV audit + grounded bullet tailoring (~700 raw → target ~300 clean)
- [ ] Track exact token spend (~€15–€20 teacher generation on OpenRouter, or Azure credits).

### Session 8.2 — Strict Filtering, 3.5K Fact Judge & Preference Pair Harvesting (~4.5 h)
- [ ] Build & run `data_pipeline/filter_and_pairs.py`:
  1. Deterministic linter + leak guard = **0 violations**.
  2. LanguageTool (`de-DE`, Docker, tech whitelist) = **≤ 1.0 real error / 100 words**.
  3. Cross-family Fact-Grounding Judge on all candidates (~€3–€5 budgeted API cost) = **0 invented facts**.
  4. Offline embedding cosine similarity **`< 0.85`** against already-accepted letters (offline script only; never bundled in app).
  5. **Eval leakage check:** assert max cosine & n-gram distance against frozen `eval/eval_set/` = 0 leakage.
- [ ] Harvest **~1,000 `(chosen, rejected)` preference pairs** from gate failures vs passing repairs:
  - Enforce **≤ 30% surface-only pairs** (`sie`→`Sie` only) and **≥ 70% substantive pairs** (grounding, specificity, naturalness).

### Session 8.3 — 100-Row Stratified Spot Check, Anti-Forgetting Mix & Data Card (~4 h)
- [ ] Conduct human spot check on **100 stratified rows** (~5% of clean SFT, capped for realistic solo effort; review DE letters with a native/C1+ speaker).
  - **Hard rule:** If `> 15%` of any task slice is bad, fix the teacher prompt and regenerate that slice instead of hand-patching.
- [ ] Mix in **10–15% permissive general German instruction data** (verified Apache-2.0 / CC-BY) to prevent forgetting.
- [ ] Write `DATA_CARD.md` (schemas, provenance, teacher licenses, Arbeitnow attribution, §44b compliance, filter stats, spot-check numbers, 0 eval-leakage proof) and push private draft to HF Datasets.

### Week 8 Exit Gate & Fallback
- **Exit Gate:** `~2,000+` clean SFT + `~1,000` balanced preference pairs pass all 5 filters, `< 15%` defect rate on 100-row audit, 0 eval leakage, `DATA_CARD.md` complete.
- **Fallback:** If gate failures produce fewer than 700 non-surface preference pairs, generate 300 deliberate `"generic/cliché vs grounded"` negatives with a weak zero-shot prompt so ORPO has strong non-surface contrast.

---

## Week 9 (Phase 4d, ~10 h): Kaggle `T4 x2` QLoRA SFT + ORPO Distillation & Ablations

**Goal:** Train the distilled **4B local laptop LLM** (plus optional 8–9B only if Week-5 gate required it) on free Kaggle `T4 x2` GPUs and prove gains across the full ablation matrix with zero format bleeding.

### Session 9.1 — Training Scripts & Kaggle Notebook (~3 h)
- [ ] Write `training/sft_unsloth.py` (4-bit QLoRA, `r=16, alpha=32, dropout=0.05`, all linear layers, completion-only loss, direct non-thinking outputs, `lr=2e-4`, cosine, 2 epochs, `max_seq_len=3072`, checkpoint every 0.5 epoch).
- [ ] Write `training/orpo_unsloth.py` (1-epoch ORPO/DPO on balanced preference pairs, `lr=5e-5`, `beta=0.1`).
- [ ] Wrap cleanly in `training/notebooks/train_kaggle.ipynb` (pushes checkpoints to private HF repo so 12 h Kaggle cutoff never loses progress).

### Session 9.2 — Run SFT + ORPO Distillation (~3.5 h active + ~3–4 h Kaggle GPU)
- [ ] Run **Stage 1 QLoRA SFT** on chosen **4B model** (~1.5–3 h on Kaggle `T4 x2`). Inspect loss curves & 10 qualitative samples across all 4 tasks.
- [ ] Run **Stage 2 ORPO/DPO** on top of SFT (~1 h on Kaggle `T4 x2`).
- [ ] *(Conditional — only if Week-5 gate triggered it)* Run QLoRA SFT on the **8–9B model**.

### Session 9.3 — Full Automated Ablation Suite (~3.5 h)
- [ ] Run `eval/auto_metrics.py` + calibrated `eval/judge.py` on frozen eval set across:
  - `Zero-shot 4B` | `Prompted Pipeline 4B` | `4B SFT` | `4B SFT+ORPO` | `Prompted Pipeline 9B` | `Frontier Baseline`
- [ ] **Check hard regression gates:**
  - **Call-1 JSON first-try pass rate ≥ 98%** (confirms zero multi-task format bleeding!)
  - Zero hallucinations ≥ 98%, linter + leak guard 100%, 1-page PDF 100%, LanguageTool ≤ 1.0/100w, clichés ≤ 0.15.
  - General German forgetting check (15 general German instruction prompts).
- [ ] Save complete table to `eval/ablations.md`.

### Week 9 Exit Gate & Fallback
- **Exit Gate:** `4B SFT` or `4B SFT+ORPO` clearly outperforms `Prompted 4B`, hits `≥ 98%` Call-1 JSON pass rate, and passes all automated targets.
- **Fallback:** If Stage-2 ORPO hurts JSON or naturalness vs Stage-1 SFT, ship Stage-1 SFT and report the honest ablation transparently in `eval/ablations.md`.

---

## Week 10 (Phase 4e, ~10 h): Merge, GGUF Quantization, RAM Audit, Ollama Packaging & Model Card

**Goal:** Package the winning checkpoint into fast, verified GGUFs, confirm zero quantization cliff & laptop RAM compliance, integrate as app default, and write `MODEL_CARD.md`.

### Session 10.1 — Merge & GGUF Export (`Q4_K_M`, `Q5_K_M`) (~3.5 h)
- [ ] Write `training/export_gguf.py`: merge LoRA into base (16-bit) → export `Q4_K_M` & `Q5_K_M` GGUFs.
- [ ] Confirm text-only execution runs cleanly in `llama.cpp` / Ollama without needing `mmproj`.
- [ ] Author Ollama `Modelfile` (exact tokenizer chat template matching Unsloth SFT, stop tokens, `temperature 0.3` prose / `0.0` Call-1 JSON, non-thinking defaults).

### Session 10.2 — Quantization Drop & Laptop Memory Audit (~3.5 h)
- [ ] Re-run `eval/auto_metrics.py` locally against **`Q4_K_M`** and **`Q5_K_M`** in Ollama on M2 Pro:
  - Confirm Call-1 JSON ≥ 98%, linter 100%, LT ≤ 1.0/100w.
  - Measure `tokens/sec` and **peak RAM (GB)** (verify full application <45 s and comfortable fit on 8 GB student laptops).
- [ ] Select default quant (`Q4_K_M` for 8 GB laptops, `Q5_K_M` optional precision tag).

### Session 10.3 — App Integration & `MODEL_CARD.md` (~3 h)
- [ ] Wire `bewerbungshelfer-4b` as default local Ollama model in `src/bewerbung/llm/client.py` and `app/streamlit_app.py` (with clear `"Run: ollama pull ..."` hint if missing).
- [ ] Write `MODEL_CARD.md` (base model + Apache-2.0 license, data & hyperparameters, Kaggle `T4 x2` compute, quant sizes & peak RAM, ablation table, explicit limitations & non-uses).
- [ ] Clean-venv smoke test (`uv venv` → `pip install -e .` → `bewerbungshelfer ui`) and tag `v1.0.0-rc1`.

### Week 10 Exit Gate & Fallback
- **Exit Gate:** Quantized GGUF passes automated eval with no quality cliff, runs <45 s locally in Ollama, works end-to-end in Streamlit; `MODEL_CARD.md` complete.
- **Fallback:** If `Q4_K_M` hurts German grammar/JSON on the 4B model, default to `Q5_K_M` and document exact RAM requirements in `MODEL_CARD.md`.

---

## Week 11 (Phase 5a, ~10 h): Human Eval Round 2, Error Analysis & Single Retrain Pass

**Goal:** Validate the quantized local 4B LLM with blind native-speaker evaluation against Prompted 9B and Frontier, diagnose failure clusters, and execute at most one disciplined fix pass.

### Session 11.1 — Human Eval Round 2 (~3 h setup + rater turnaround)
- [ ] Distribute blinded Round-2 packet (**35–40 letters per rater** across 3 native/C1+ raters: Local Ollama **`4B GGUF`**, **Prompted 9B**, and **Frontier Baseline** — same rubric as Round 1).
- [ ] Aggregate scores (`eval/human_eval/round2_results.csv`) and compute win/tie/loss vs Frontier + delta vs Prompted 9B.

### Session 11.2 — Structured Error Analysis (~3 h)
- [ ] Inspect every letter scoring `< 4.0` or failing any automated/trap gate; bucket failures into:
  - Prompt / KB / Linter bug (fix deterministically first — fastest win)
  - Data gap (e.g., EN-posting tone, HiWi `Prof.` letters, gap framing — patch with 150–250 clean rows)

### Session 11.3 — Single Targeted Retrain & Final Eval Report (~4 h)
- [ ] Apply deterministic/KB fixes; if any v1.0 release gate is missed, run **at most ONE** targeted data-patch + retrain + GGUF export pass and re-verify.
- [ ] Write `eval/v1.0_report.md` comparing Round-1 (`v0.1.0`) vs Round-2 (`v1.0.0`).

### Week 11 Exit Gate & Fallback
- **Exit Gate:** All **v1.0 Release Gates** ([PLAN.md §7.4](./PLAN.md#L315-L321)) pass:
  - ≥ 98% zero invented facts & ≥ 98% Call-1 JSON pass
  - 100% linter, leak guard & 1-page PDF pass; ≤ 1.0 LT error/100w
  - Human avg ≥ 4.0/5 on Sprachrichtigkeit, Register, Struktur; ≥ 70% "send / minor edits"
  - ≥ 40% win-or-tie vs Frontier; distilled 4B within ≤ 0.3 pts of 9B (else label clearly as `"lite"`).
- **Fallback:** If 4B remains `0.4–0.5` pts behind 9B after 1 pass, **do not loop** — release honestly as `bewerbungshelfer-4b-lite` alongside Prompted 9B as `recommended`, reporting exact numbers.

---

## Week 12 (Phase 5b, ~10 h): Public Open-Source Release (`v1.0.0`), Bilingual Docs & Launch

**Goal:** Publish every open-source asset cleanly (code, KB, dataset, weights, GGUF, Space), finish the bilingual README + 60s GIF + tech report, and launch to international student & ML communities.

### Session 12.1 — Final Audit & Public Hub Releases (~4 h)
- [ ] Final license & privacy audit: confirm `data/raw/` absent from git history, zero personal CV data anywhere, Apache-2.0 (`LICENSE`), CC-BY-4.0 (`knowledge/` & dataset), `Arbeitnow.com` attribution, `PRIVACY.md`, `MODEL_CARD.md`, `DATA_CARD.md`.
- [ ] Publish public assets:
  - **GitHub:** tag **`v1.0.0`** with release notes.
  - **Hugging Face Datasets:** publish personas, synthetic JDs, SFT + preference dataset, and rewritten 100-case eval set (`CC-BY-4.0`).
  - **Hugging Face Models:** publish LoRA adapter, merged weights, and `Q4_K_M`/`Q5_K_M` GGUFs (`Apache-2.0`).
  - **Ollama Hub:** publish `ollama run <you>/bewerbungshelfer-4b` and verify pull + run on clean machine.
  - **HF Space:** update to `v1.0.0` (+ optional free GitHub Student Pack `.me`/`.tech` domain).

### Session 12.2 — Bilingual README, 60s GIF, Tech Report & Community Launch (~6 h)
- [ ] Record **60-second demo GIF** (Triage → Anschreiben Studio → 1-page DIN 5008 PDF + red fact highlight).
- [ ] Finalize bilingual **EN + DE `README.md`** (3 quickstarts, bake-off, ablation & Round-2 human eval tables, non-coder KB contribution guide).
- [ ] Finalize `CHANGELOG.md` (`v0.1.0` → `v0.2.0` → `v1.0.0`) and publish `docs/TECH_REPORT.md` (HF Blog / LinkedIn / personal blog): *"Distilling an Offline 4B German Job-Application Assistant with Deterministic Verification & Harvested Preference Pairs"*.
- [ ] Launch in target communities: RPTU Kaiserslautern ISGS / student groups, DAAD/international student communities, `r/cscareerquestionsEU`, `r/germany`, `r/LocalLLaMA`.

### Week 12 Exit Gate
- **Exit Gate:** Fresh user completes README 3-line quickstart end-to-end (HF Space CPU tools or `ollama pull` + `pip install`) with zero broken links; all 8 release docs complete; all `v1.0.0` assets live.

---

## Progressive Documentation Schedule (Build Week-by-Week, Never Dump at Week 12)

| Document | Target Week | Purpose & Required Contents |
|---|---|---|
| `docs/DECISIONS.md` | Week 0 (Done) | 14 finalized Architecture Decision Records (ADRs) explaining every model, pipeline, RAG, legal, rendering, and scope trade-off vs alternatives. |
| `eval/bakeoff/results.md` | Week 0 | 30-prompt model comparison (JSON pass, tok/s, peak RAM, LT errors, naturalness, GGUF smoke test) + HF license audit. |
| `docs/ARCHITECTURE.md` | Week 3 | Pipeline diagram (Call 0→1→2→Gate→3), Metadata KB vs Vector RAG rationale, `<plan>/<letter>` parser, partial vs LLM fact-check limits. |
| `PRIVACY.md` & `CONTRIBUTING.md` | Week 4 | Local-first zero-telemetry guarantee, BYOK warning, non-coder guide for editing `knowledge/*.md` German norms via PR. |
| `README.md` | Week 5 (EN for `v0.1`), Week 12 (EN+DE + 60s GIF for `v1.0`) | Problem, 3 quickstarts, Bake-Off + Ablation + Human Eval tables, `Arbeitnow.com` attribution. |
| `eval/v0.1_report.md` & `eval/v1.0_report.md` | Week 5 & Week 11 | Blind 3-rater human eval scores, judge calibration ($\kappa/\rho \ge 0.5$), trap-case recall, Round-1 vs Round-2 progression & error analysis. |
| `DATA_CARD.md` *(HF Standard)* | Week 8 | Schemas, 300 personas, 600 synthetic JDs, 100 rewritten eval JDs, 3 permissive teachers & ToS check, §44b `purge_raw_jds.py`, filter pass rates, preference balance, 100-row human audit, 0 eval-leakage proof. |
| `MODEL_CARD.md` *(HF Standard)* | Week 10 | Base model + Apache-2.0 license, SFT + ORPO recipe, Kaggle `T4 x2` compute, `Q4_K_M`/`Q5_K_M` size & Peak RAM, ablation table, explicit limitations & non-uses. |
| `docs/TECH_REPORT.md` & `CHANGELOG.md` | Week 12 | Numbers-first engineering writeup for HF Blog / LinkedIn / `r/LocalLLaMA` + clean semantic version history (`v0.1.0` → `v0.2.0` → `v1.0.0`). |

---

## Post-v1.0 Backlog (Weeks 13+, Strictly Locked Until `v1.0.0` Ships)

1. **FastAPI REST Wrapper (`app/api.py`)** — `/triage`, `/generate`, `/check-letter`, `/check-cv`.
2. **German Interview Practice Coach** — JD-grounded 6–8 question role-play (mixed DE/EN) with CEFR-aware grammar & content feedback.
3. **Offline Local Voice Mode** — `faster-whisper` (STT) + `Piper` (MIT German TTS voices) running 100% locally.
4. **Opt-in Anonymous Outcome Survey** — *"Did this application get an interview?"* (internal error-analysis signal only, never marketed as a guaranteed success rate).
