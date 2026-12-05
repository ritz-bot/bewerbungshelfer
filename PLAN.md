# Bewerbungshelfer: Open-Source German Tech Application Assistant

**Final Verified Implementation Plan** (merged v1 + v2 + review & live verification fixes, 2026-12-04)

- **Target users:** international students and non-EU graduates in Germany applying for Werkstudent, Praktikum, HiWi/Abschlussarbeit and entry-level tech roles (AI/ML, SWE, Data Science).
- **Constraints:** solo part-time Master's student (~10–12 h/week), **Apple M2 Pro (16 GB unified memory)** + free Kaggle `T4 x2` GPU, public v0.1 in ~5 weeks, full v1.0 in ~12 weeks (~137 h total); open-source code, data and weights.
- **Estimated budget (with GitHub Student Developer Pack, active through Feb 2028):** **€0** for v0.1; **~€20–€25** one-time baseline for full v1.0 via OpenRouter (includes ~€15–€20 teacher synthesis + **~€3–€5 cross-family fact judge on 3,500 samples** + ~€2 frontier eval; potentially **€0–€10** if Azure for Students supports third-party open-weight serverless models without credit-card billing), plus free Kaggle `T4 x2` GPUs, free student domain, and €0/month hosting.

> **Verification status:** All 12 factual items (`VERIFY-1` … `VERIFY-12`) were audited against current sources on 2026-12-04; see Section 13 for the verification log and caveats.

---

## 0. Key Decisions (TL;DR)

| Area | Decision | Reason |
|---|---|---|
| **Core workflow** | (1) Job triage for hard blockers → (2) grounded Anschreiben → (3) deterministic German-norms + fact gate. CV/ATS audit comes in v0.2. | Many applications fail before the letter is read (hidden C1 requirement, Pflichtpraktikum-only, location). A great letter for the wrong job is useless. |
| **Pipeline** | **2 LLM calls normally, 3 at most** per application. CV is parsed once, verified by the user, and cached as `profile.json`. | 7–8 chained calls are too slow with Ollama on a laptop, and errors compound from one call to the next. |
| **Call split** | Call 1 = JD parse + triage (small JSON). Call 2 = plan + letter. Call 3 = repair, only if the gate fails. | Putting all extraction and planning into one big JSON call hurts 4B-model quality. Two focused calls are a better trade-off. |
| **Knowledge** | ~40 curated markdown docs with YAML tags, selected **deterministically by metadata**. `rank-bm25` only for free-text questions. No vector DB in v1. | Small corpus, so tags are reproducible and testable. Saves a ~2 GB embedding model and Chroma dependencies. |
| **Models** | Main (8–9B) and small (≈4B), both with permissive licenses, chosen by a **1-day bake-off** that includes a fine-tune→GGUF smoke test. | Candidate models are changing fast; measure instead of trusting claims. |
| **Fine-tuning** | **Gated.** Ship the prompted pipeline first (v0.1). Then **distill into a 4B laptop model** (QLoRA SFT, then optional ORPO/DPO on preference pairs harvested from gate failures). Fine-tune 8–9B only if prompting misses the gate. **No DAPT.** | The value of fine-tuning is "near-8B quality offline on an 8 GB laptop". Fine-tuning 8B when prompting already works is low ROI. |
| **Data** | Real JDs (Bundesagentur für Arbeit API, Arbeitnow API) kept private; **synthetic personas only**; **multi-teacher generation with permissively licensed open-weight models**; strict filtering. | GDPR-safe, legally redistributable, avoids one-teacher style collapse. |
| **Output** | Typst DIN 5008 PDF (1 page, verified) + plain-text copy for ATS portals + English side-by-side translation on demand. | Matches how people actually apply (Personio/Workday text boxes vs email). |
| **Deployment** | Local-first: `pip`/`uvx` + Ollama. HF Space runs the deterministic tools on CPU; AI generation there only with an explicit privacy warning. | 8B GGUF on a free 2-vCPU Space is too slow; CV privacy matters. |

---

## 1. The Real Problem: Why Non-EU Applicants Get Ghosted

1. **Applying to jobs with hidden disqualifiers**
   - "Verhandlungssicheres Deutsch / C1" buried in the JD.
   - Pflichtpraktikum-only listings when the student's Prüfungsordnung has no mandatory internship.
   - Onsite/hybrid in another city with no word on relocation or commuting.
   - Remaining study time too short for the role (e.g. graduating in 3 months for a 12-month Werkstudent role).
2. **CV fails before a human reads it**
   - Multi-column Canva/LaTeX CVs that ATS parsers scramble.
   - Missing JD terminology, no CEFR levels, unexplained gaps, unconverted foreign grades.
3. **HR uncertainty about non-EU work rules.** Many recruiters assume visa sponsorship is needed. One accurate sentence about the student's work permission removes that doubt (see 4.2).
4. **Generic, AI-sounding German:** translated hype, lowercase "sie", wrong salutations, clichés, invented skills, two pages.
5. **Language mismatch:** a C1-polished German letter from an A2 speaker leads to an awkward screening call.

---

## 2. Base Model Selection

### 2.1 Candidates (all must be Apache-2.0 / MIT for a clean weights release)

| Tier | Model (exact HF ID) | License | Why considered | Watch-outs |
|---|---|---|---|---|
| Main 8–9B | **`Qwen/Qwen3.5-9B`** | Apache-2.0 | Strong instruction following + JSON, multilingual | Natively multimodal with hybrid attention (3:1 Gated DeltaNet + attention); requires latest `transformers`/`llama.cpp`. Disable thinking mode (`enable_thinking=False`) for JSON calls. |
| Main 8–9B | **`mistralai/Ministral-3-8B-Instruct-2512`** | Apache-2.0 | Strong European/German register fluency | Hybrid VLM (8.4B text + 0.4B frozen Pixtral ViT); requires `FastVisionModel` in Unsloth and latest `llama.cpp` for GGUF export. |
| Small ≈4B | **`Qwen/Qwen3.5-4B`** | Apache-2.0 | Strong structure for size; **true ~2.7 GB Q4 laptop footprint** | Same hybrid-attention tooling requirement as 9B. Best pure-RAM target for 8 GB laptops. |
| Small ≈4B | **`google/gemma-4-E4B-it`** | Apache-2.0 | On-device multimodal, strong multilingual (~4.5B effective active params) | **RAM caveat:** ~8B *total* params due to Per-Layer Embeddings — Q4 GGUF + KV cache can exceed comfortable RAM on 8 GB laptops. Measure peak RAM in bake-off! |
| Baseline only | `utter-project/EuroLLM-9B-Instruct` | Apache-2.0 | Good EU-language fluency | Weaker instruction following. |
| **Skip** | `openGPT-X/Teuken-7B-instruct-v0.6` | **CC-BY-NC-4.0** | German-centric | Non-commercial license (`v0.6`); only older `v0.4-commercial` is Apache-2.0. Skip to keep licensing clean. |

### 2.2 Week-0 Bake-off (1 day, before pipeline code)

- **Hardware & setup verified:** Apple M2 Pro (16 GB RAM) runs both 8–9B and 4B locally via Ollama (`qwen3.5`, `gemma4`, `ministral-3` all in Ollama library; `uv`, `ollama`, `docker` installed). Verify Kaggle phone verification, HF token, `typst` Python package, and `ollama --version` in Session 0.1.
- **Inputs:** 10 real JDs (DE + EN; Werkstudent, Praktikum, HiWi, Junior) × 3 personas = 30 prompts. Same prompts for every model, run via Ollama.
- **Measure:**
  - JSON schema pass rate on first try (Pydantic).
  - Tokens/sec **and peak RAM/VRAM (GB)** on your laptop (critical for 8 GB laptop viability).
  - LanguageTool (Docker or public API) errors per 100 words *(custom linter is built in Week 1, not required in Week 0)*.
  - Blind 1–5 naturalness score (shuffled outputs, model names hidden).
  - **Fine-tune smoke test:** Unsloth load → 10-step dummy LoRA → merge → GGUF → runs in Ollama. **A model that fails this is disqualified as a distillation target.**
- **Output:** `eval/bakeoff/results.md`. Choose 1 main + 1 small model.

---

## 3. System Architecture

### 3.1 Pipeline

```text
[Once per user]
CV PDF ──► PyMuPDF text extraction + reading-order sanity check (ATS preview shown in v0.1 sidebar!)
       ──► LLM Call 0 (cached) ──► profile.json ──► USER REVIEWS & EDITS in UI
                                                     (+ Bavarian Grade Calculator widget in sidebar)
                                                     (single source of truth for all facts)

[Per job]
JD text + profile.json
  │
  ├─► Deterministic pre-step (no LLM)
  │     • language detect (DE/EN), Du/Sie detect
  │     • keyword hard-blocker scan (C1/verhandlungssicher, Pflichtpraktikum, onsite city)
  │
  ├─► LLM Call 1 — JD parse + triage (small JSON, thinking OFF, schema-validated)
  │     {company, contact_person{name,title,gender_if_stated}, role_type, must_have[],
  │      nice_to_have[], hours, start_date, location, work_mode, language,
  │      hard_blockers[], fit_summary}
  │
  ├─► Deterministic step
  │     • KB router: select norm docs + 2 exemplars by (role_type × language × tone × applicant_type)
  │     • salutation + address block built in CODE (never by the LLM)
  │     • requirement → candidate-evidence pre-match (keyword overlap vs profile.json)
  │
  ├─► USER CHECKPOINT: fit report, hard blockers, evidence map
  │     (user can drop points, add context, or decide not to apply)
  │
  ├─► LLM Call 2 — plan + letter (streamed via stateful tag parser)
  │     output = <plan>3 selling points w/ profile IDs + gap strategy</plan><letter>body</letter>
  │     (UI routes <plan> to collapsible expander; streams only <letter> into main preview)
  │
  ├─► Deterministic gate (< 1 s)
  │     1. Delimiter & leak guard (0 XML tags / 0 English planning meta-text in letter body)
  │     2. German formal linter (Sie-caps, lowercase after salutation comma, closing w/o comma,
  │        clichés, anglicisms, number/date formats)
  │     3. Outdated-rule detector (e.g. pre-2024 student work-day limits from config/rules.yaml)
  │     4. Entity grounding (skills, numbers, employers, degrees, CEFR vs profile.json)
  │     5. Typst render + page count == 1
  │     6. LanguageTool (optional: off / public API / local Docker)
  │
  ├─► LLM Call 3 — targeted repair, ONLY if the gate fails (given the exact error list)
  │
  └─► Output: DIN 5008 PDF, plain-text portal copy, pre-send checklist,
              unsupported claims highlighted, English translation (extra call, on click only)
```

### 3.2 Two-Layer Fact Checking (be honest about limits)

| Layer | Where | Catches | Misses |
|---|---|---|---|
| Local entity grounding | In app, every run | Invented tools/skills, numbers, employers, degrees, language levels | Paraphrased claims ("led a team", "improved performance") |
| Cross-family LLM fact judge | CI + eval (optionally an in-app button) | Paraphrased and implicit claims | Costs an extra call |

In the UI, call the local check a **"partial check"**, not a guarantee.

### 3.3 Who Does What

| Deterministic code | Markdown KB (`knowledge/`) | LLM |
|---|---|---|
| Salutation + address block (title rules, no gender guessing) | Norms per role (Werkstudent, Praktikum, HiWi/Thesis, Junior) | JD parsing + triage |
| Modified Bavarian grade conversion (user-provided `N_min`) | Student work-permit rules with source URL + `last_verified` | Requirement → evidence synthesis, honest gap framing |
| Linter, outdated-rule detector, entity grounding | 8–12 native-reviewed gold exemplars | Natural formal German (or German-style English) prose |
| PDF render, 1-page check, file naming, PDF merge | Phrase bank + anti-patterns, company-type tone guides | Critique (v0.2), interview role-play (post-v1) |
| Language / Du-Sie / keyword blocker detection | Anlagen checklist | — |

### 3.4 KB Format

```yaml
---
id: werkstudent-non-eu-norms
roles: [werkstudent]
languages: [de, en]
applicant_types: [non_eu_student]
last_verified: 2026-12-04
sources:
  - https://www.make-it-in-germany.com/   # exact page per doc
---
```

The router (~60 lines) returns every doc whose tags match. Unit tests assert that, for example, the `werkstudent × non_eu_student` combination always includes the work-rules doc.

---

## 4. German Rules (implemented as linter rules + unit tests)

### 4.1 Language and Format

- **Address block:** titles abbreviated: "Frau Prof. Dr. Anna Schmidt", "Herrn Dr. Max Müller".
- **Salutation** (Duden / DIN 5008 verified):
  - Prof. (with or without Dr.): "Sehr geehrte Frau Professorin Schmidt," / "Sehr geehrter Herr Professor Müller,". **Never drop Prof.** (`Prof.` subsumes `Dr.` and is written out in full).
  - Dr. only: "Sehr geehrte Frau Dr. Schmidt,".
  - Gender unknown or not stated: "Guten Tag Alex Schmidt," or "Sehr geehrte Damen und Herren,". **Gender is never inferred from a first name.**
- **After the salutation comma**, the body starts lowercase (unless it begins with a noun or "Sie").
- **Closing:** "Mit freundlichen Grüßen" with no comma.
- **Capitalization:** Sie/Ihnen/Ihr/Ihre capitalized when addressing the reader.
- **Du-postings:** mirror the Du only if the JD clearly uses Du ("Hallo …", "Viele Grüße").
- **Formats:** "30 %", "1.000", "01.03.2027" or "1. März 2027".
- **Job title:** copy the posting's gender-neutral title ("(m/w/d)").
- **Banned or flagged phrases:** "Hiermit bewerbe ich mich", "mit großem Interesse habe ich…", "leidenschaftlich/passioniert", "perfekter Kandidat", unsupported "teamfähig, belastbar, flexibel", long chains of "würde/könnte". Prefer understatement + evidence.
- **Length:** 250–450 words, exactly 1 page.

### 4.2 Student Work Rules (KB content; always with source, date and a "not legal advice, check with your Ausländerbehörde" note)

- **§16b AufenthG (student residence permit):**
  - 140 full (>4 h) / 280 half (≤4 h) days per calendar year, or up to 20 h/week during the lecture period.
  - Student assistant (HiWi) jobs and mandatory internships (*Pflichtpraktika*) do not count toward the limit.
  - KB note: even if an older physical residence card still prints "120/240", the statutory 140/280 limit applies automatically.
  - The linter flags the old "120/240 days" values, with rule values stored in `config/rules.yaml` (not hardcoded), because law changes.
- **§20 AufenthG (job-seeker permit after graduation):** up to 18 months (non-extendable), with unrestricted full- or part-time employment allowed while searching; switches inside Germany to §18g Blue Card / §18b Skilled Worker. Use as a one-line reassurance template for graduates.

### 4.3 Application Content

- **Language:** apply in the language of the posting. EN posting → EN letter with German structure.
- **Werkstudent letter must state:** enrollment (university, program, semester), hours/week, start date, expected graduation.
- **Praktikum letter must state:** Pflichtpraktikum vs freiwilliges Praktikum.
- **Salary expectation:** only if asked; give a range from public data.
- **Grades:** modified Bavarian formula, `N_DE = 1 + 3·(N_max − N_d)/(N_max − N_min)`, clamped to [1.0, 4.0]. **`N_min` comes from the user's transcript**; country presets are only suggestions. Add an anabin/uni-assist note.
- **CEFR honesty:** ask for the user's German level and never claim a higher one. Offer an English application if the JD allows it.
- **File formats:**
  - Separate text-based PDFs for ATS portals (`Anschreiben_Vorname_Nachname.pdf`).
  - Optional merged `Bewerbungsmappe.pdf` (< 5 MB) for email applications.
  - Plain-text copy for portal text boxes.

### 4.4 Photo

- Not legally required (AGG). Becoming less common in international tech, startups and public institutions; still common in traditional Mittelstand.
- If the JD says "ohne Foto" or "anonymisierte Bewerbung": warn clearly, no photo.
- Otherwise explain the trade-off neutrally and let the user decide. If used: professional headshot on the CV only, never on the Anschreiben.
- **The tool never generates or edits photos.**

### 4.5 Lebenslauf Norms (KB now, audit tab in v0.2)

- Tabular, reverse chronological, "MM/YYYY – MM/YYYY", 1–2 pages, single column (ATS).
- Explain gaps over 3 months neutrally. CEFR language levels.
- Optional personal data: date of birth, nationality. A work-permit line often helps non-EU applicants.
- Flag home-country CV items: religion, parents' names, ID numbers, marital status.
- GitHub/LinkedIn/portfolio links clearly visible.

---

## 5. Data Strategy

### 5.1 Job Postings

1. **Bundesagentur für Arbeit Jobsuche API (2-step flow, verified):**
   - Search: `GET https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v6/jobs` with header `X-API-Key: jobboerse-jobsuche` (returns metadata + `referenznummer`, not full description).
   - Full details: Base64-encode `referenznummer` → `GET .../pc/v4/jobdetails/{b64}` (read `stellenbeschreibung` or fallback `stellenangebotsBeschreibung`). Sanity-check with 1 `curl` in Week 0; keep only descriptions ≥ 500 chars; deduplicate (MinHash).
2. **Arbeitnow public job-board API:** free, no-key JSON endpoint (`https://www.arbeitnow.com/api/job-board-api`), many EN/DE tech roles. **Terms requirement:** include an attribution linkback to `Arbeitnow.com` in `README.md` and `DATA_CARD.md` (and keep usage non-commercial/moderate).
3. **Held-out eval set (100 JDs — copyright-clean & reusable):** inspect 60–100 real postings from company and research-institute career pages (DFKI, Fraunhofer, SAP, Bosch, Siemens, Mittelstand, startups) as structural inspiration, then **rewrite them in your own words into 100 original, realistic test-fixture JDs** (never used for training). This resolves any §44b retention conflict and lets you publish the eval set openly on HF Datasets for reproducibility.
4. **Never scrape** LinkedIn, StepStone, Indeed or XING.
5. **Copyright & TDM hygiene (§44b / §60d UrhG):**
   - Respect machine-readable opt-outs (`robots.txt` / TDM headers) under §44b UrhG.
   - **Deletion obligation (§44b Abs. 2 S. 2 UrhG):** raw third-party posting texts collected for training synthesis are NOT stored long-term; run an automated `purge_raw_jds.py` step immediately after extracting derived structured fields / generating synthetic JDs. (Only rewritten/synthetic eval fixtures and derived structured fields + source URLs are kept and released.)

### 5.2 Personas (no real CVs, GDPR-clean)

- **25–30 held-out eval personas** hand-written in **Week 3** (`eval/eval_set/personas_eval.jsonl`), frozen alongside the 100 eval JDs.
- **~300 training personas** generated in **Week 7** (`data/synth/personas_300.jsonl`), programmatically excluding all eval persona IDs/combinations.
- **Origins:** India, Pakistan, Nigeria, Iran, Egypt, Turkey, China, Bangladesh, Vietnam, Brazil and others.
- **German level:** mostly A1–B1, with a B2–C1 slice.
- **Built-in friction:** study gaps, non-CS bachelor's, low or mid grades, no German work experience, 5+ years of prior experience, graduating soon, Kaiserslautern resident applying in Munich/Berlin.
- Review 30 training personas by hand for realism.

### 5.3 Teachers (data generation)

- Rotate **3 open-weight teachers with permissive licenses:** `Mistral Large 3` (Apache-2.0), `Qwen3.5-122B-A10B` / `Qwen3.5-397B-A17B` (Apache-2.0), and `DeepSeek-V3.2` (MIT). Use clean pass-through providers: **OpenRouter (~€20–€25 guaranteed baseline, including ~€3–€5 for the 3,500-sample cross-family fact judge)**; test **Azure AI Foundry** (via GitHub Student Pack $100 credits) and verify OpenRouter/upstream provider ToS ("no output-training restriction") in **Week 5** before synthesis begins.
- **Do not use GPT/Claude outputs as training data.** Their terms restrict training competing models. They are fine as eval baselines.
- Vary 4 tone archetypes: Konzern-formal, Mittelstand-direct, Startup-Du, Research-academic.

### 5.4 Dataset Mix (v1)

| Task | Count | Notes |
|---|---|---|
| JD parse + triage (JSON) | ~500 | Matches Call 1 |
| Plan + Anschreiben (DE ~650 / EN ~250) | ~900 | Matches Call 2 |
| Critique with injected defects | ~300 | Defects known, so auto-gradable |
| CV bullet tailoring / Lebenslauf audit | ~300 | For v0.2 features |
| Preference pairs (chosen, rejected) | ~1,000 | Gate-failed output vs. its passing repair |
| **Held-out eval** | 100 rewritten JD × 25–30 eval personas + 30 trap + 30 flawed | Frozen in **Week 3** (before v0.1 eval & synthesis) |

Preference-pair caveat: if every pair differs only in surface errors (e.g. "sie" vs "Sie"), the model learns to satisfy the linter, not to write better. Include pairs that differ in grounding, specificity and naturalness too, and cap surface-only pairs at about 30%.

### 5.5 Filters (an example must pass all)

1. Linter: 0 violations.
2. LanguageTool: ≤ 1.0 real errors per 100 words (with a tech-term whitelist).
3. Cross-family fact judge: 0 invented claims (~€3–€5 API budget included in v1.0 baseline).
4. Diversity: embedding cosine < 0.85 against already-accepted letters (offline step only; the app ships without the embedding model).
5. Human spot check of **100 stratified rows** (~5% of clean SFT, capped for realistic solo effort) by a native/C1+ speaker. If more than 15% are bad, fix the prompt and regenerate the batch.

---

## 6. Fine-Tuning (Gated)

**Gate:** start only after the v0.1 evaluation (**Week 5**) shows a measurable gap. Main target is the **4B distillation**; fine-tune 8–9B only if prompted 8–9B scores below 4.0/5 on register or above 0.2 on cliché rate.

**Stage 1: QLoRA SFT** (Unsloth + TRL)
- 4-bit, r=16, alpha=32, dropout 0.05, completion-only loss, lr 2e-4, cosine schedule, 2 epochs, max_seq_len 3072.
- Train without thinking traces (direct outputs).
- **Multi-task format isolation:** iterate prompts freely during Weeks 1–4 beta, then **freeze canonical, distinct system prompts (`src/bewerbung/prompts/*.jinja`) at the `v0.1.0` tag (end of Week 5)** and reuse them *verbatim* in Week 7–8 synthesis, SFT training, and runtime inference so `Call 1 JSON` and `Call 2 <plan>/<letter>` formats never bleed into each other.
- Mix in 10–15% general German instruction data with a permissive license to prevent forgetting.
- About 1.5–3 h on a free Kaggle **Dual T4 (`T4 x2`, 32 GB total VRAM; 30 GPU-h/week, 12 h session max — P100 retired)**.

**Stage 2 (optional): ORPO/DPO**, 1 epoch on the preference pairs.

**Ablation table for the README:**

| Zero-shot 4B | Prompted pipeline 4B | 4B SFT | 4B SFT+ORPO | Prompted pipeline 9B | Frontier baseline |
|---|---|---|---|---|---|

**Export:** merge → GGUF Q4_K_M / Q5_K_M → Ollama Modelfile.

---

## 7. Evaluation and Release Gate

### 7.1 Eval Set (frozen in Week 3)
- 100 rewritten copyright-clean JDs × 25–30 hand-written held-out eval personas (stratified across DE/EN, role, company type).
- **30 trap cases:** Prof. Dr. salutation, unknown-gender contact, Du startup, A1 applicant for a C1-only job, Pflichtpraktikum-only, remaining study time too short, missing key skill (must be framed honestly), outdated work-rule trap, EN posting.
- 30 programmatically flawed applications (generated via Week-1 `defect_injector.py`).

### 7.2 Automated Metrics (CI)

| Metric | Target v1.0 |
|---|---|
| Call-1 JSON first-try schema pass rate (post-SFT regression gate) | ≥ 98% |
| Letters with 0 invented facts (fact judge) | ≥ 98% |
| Hard-blocker recall on trap cases | ≥ 90% |
| Linter + delimiter/leak guard pass | 100% |
| Exactly 1 page | 100% |
| LanguageTool errors / 100 words | ≤ 1.0 |
| Cliché hits / letter | ≤ 0.15 |
| Critique precision / recall on injected defects | ≥ 0.85 / ≥ 0.75 |

### 7.3 Human Eval
- **Raters:** 3 native/C1+ speakers × 30–40 letters per round (~1.5–2 h each). Recruit in Week 0: university career service, German classmates, tandem partners.
- **Rubric (1–5):**
  - Sprachrichtigkeit
  - Register & Ton
  - Struktur
  - Stellenbezug
  - Belege
  - Natürlichkeit
  - Faktentreue (binary; any invented fact fails the letter)
  - "Würden Sie das so abschicken?"
- **LLM judge:** pairwise with randomized A/B order. Trust it only on dimensions where agreement with humans is κ or ρ ≥ 0.5.

### 7.4 Release Gate v1.0
- All automated targets above met.
- Human average ≥ 4.0 on Sprachrichtigkeit, Register and Struktur.
- ≥ 70% "send as is / minor edits".
- ≥ 40% win-or-tie against the frontier baseline.
- Distilled 4B within 0.3 points of 9B (otherwise label it "lite").

---

## 8. Roadmap (~10–12 h/week; full session-level checklist in [ROADMAP.md](./ROADMAP.md))

### Week 0 (3 days, ~7 h)
- [ ] Verify accounts & tools: M2 Pro 16 GB verified; Kaggle phone verification, HF token, `ollama --version`, `typst` Python package, name `bewerbungshelfer` available.
- [ ] Repo skeleton (`uv`, `pyproject.toml`), OpenAI-compatible client, Pydantic schemas.
- [ ] Live `curl` test of BA 2-step API (`/pc/v6/jobs` → Base64 `/pc/v4/jobdetails/{b64}`) + Arbeitnow + `robots.txt`/TDM opt-out check; pull 40 JDs.
- [ ] Bake-off (JSON pass, tok/s, peak RAM, LanguageTool + manual naturalness) + Kaggle `T4 x2` GGUF smoke test → choose models.
- [ ] Message career service and classmates to recruit raters.

### Phase 1: Core Engine & Frozen Eval Set (Weeks 1–3, ~33 h)
- [ ] **Week 1 (~11 h):** `config/rules.yaml`, **12 core KB docs** + **4 gold exemplars**, draft Jinja prompts, deterministic modules + tests (`salutation.py`, `grade_conversion.py`, `linter.py`, `blockers.py`, **`defect_injector.py`**).
- [ ] **Week 2 (~11 h):** Pipeline Call 0 (cached + ATS preview) → Call 1 → Call 2 (stateful `<plan>/<letter>` stream parser) → gate → Call 3; vendored Typst template + **bundled OFL font** + 1-page check; CLI (`v0.1.0-alpha`).
- [ ] **Week 3 (~11 h):** 25–30 held-out eval personas + 100 rewritten copyright-clean eval JDs (40 hand-written + 60 LLM-drafted & human-edited) + 30 trap cases + 30 flawed letters → **freeze `eval/eval_set/`**; write `docs/ARCHITECTURE.md` + 6–8 additional KB docs/exemplars.
- **Exit:** CLI makes a verified 1-page PDF + fit report in under ~60 s via Ollama; eval set frozen and copyright-clean.

### Phase 2: v0.1 Demo & Beta (Week 4, ~12 h)
- [ ] Streamlit with **3 tabs** (+ profile sidebar showing free **ATS PDF Parse Preview** & **Bavarian Grade Calculator**):
  1. Job Fit & Triage
  2. Anschreiben Studio (PDF, plain text, translation on click, unsupported claims highlighted)
  3. Bewerbungs-Check (instant linter, no LLM)
- [ ] GitHub CI (`ruff`, `pytest`, LT Docker smoke), `PRIVACY.md`, `CONTRIBUTING.md`, HF Space (CPU tools + BYOK with explicit privacy notice).
- [ ] Private beta with 10–15 international classmates (`v0.1.0-beta`).
- **Exit:** a non-technical classmate gets a PDF in under 5 minutes without help.

### Phase 3: Eval, Prompt Freeze & Public `v0.1.0` (Week 5, ~12 h)
- [ ] Eval harness + calibrated LLM judge + 4-system run + Human Round 1.
- [ ] Fine-tuning decision gate + **freeze canonical prompts (`src/bewerbung/prompts/*.jinja`) at `v0.1.0`**.
- [ ] Verify OpenRouter/upstream provider ToS ("no output-training restriction") + test Azure for Students serverless availability.
- [ ] **Public `v0.1.0` release** (English README; DE README & 60s GIF deferred to `v1.0.0`).

### Phase 4: v0.2 CV Tab, Data Pipeline & 4B Distillation (Weeks 6–10, ~53 h)
- [ ] **Week 6 (~10 h):** `v0.2.0` Tab 4 (full Lebenslauf LLM audit, grounded CV bullet tailoring, `lebenslauf.typ`, `pdf_bundler.py`) + remaining KB/exemplars.
- [ ] **Week 7 (~11 h):** Pull ~600 real JDs (with §44b opt-out check) → extract derived fields → **`purge_raw_jds.py` immediately**; generate 300 personas (excluding eval personas) + 600 synth JDs; run 50-sample multi-teacher pilot.
- [ ] **Week 8 (~12 h):** Bulk multi-teacher synthesis (~3.5K raw), strict filtering (incl. cross-family fact judge), ~1,000 balanced preference pairs (≤30% surface), **100 stratified rows human spot check**, `DATA_CARD.md`.
- [ ] **Week 9 (~10 h):** Kaggle `T4 x2` QLoRA SFT + ORPO on 4B (+ conditional 9B), full ablation matrix (Call-1 JSON ≥98%).
- [ ] **Week 10 (~10 h):** LoRA merge, GGUF `Q4_K_M`/`Q5_K_M` export, quant-drop & RAM audit, Ollama Modelfile, `MODEL_CARD.md`, `v1.0.0-rc1`.

### Phase 5: Final Eval & Public `v1.0.0` (Weeks 11–12, ~20 h)
- [ ] **Week 11 (~10 h):** Human Round 2, failure clustering, max 1 targeted retrain pass, `eval/v1.0_report.md`.
- [ ] **Week 12 (~10 h):** Release gate audit → **`v1.0.0`** (GitHub, HF Models/Datasets, Ollama Hub, bilingual EN+DE README, 60s GIF, `CHANGELOG.md`, `docs/TECH_REPORT.md`).

### Post-v1.0 (optional, Weeks 13+)
- FastAPI, German interview role-play, local voice (faster-whisper + Piper).

| Milestone | Effort | Calendar |
|---|---|---|
| Week 0: Setup & Bake-Off | ~7 h | 3 days |
| Phase 1 (Weeks 1–3): Core Engine & Eval Freeze | ~33 h | 3 weeks |
| Phase 2 (Week 4): v0.1 Demo & Beta | ~12 h | 1 week |
| Phase 3 (Week 5): Eval & **`v0.1.0`** Public | ~12 h | 1 week |
| Phase 4 (Weeks 6–10): `v0.2.0` + Data + 4B Distillation | ~53 h | 5 weeks |
| Phase 5 (Weeks 11–12): Human Round 2 & **`v1.0.0`** Public | ~20 h | 2 weeks |
| **Total (Realistic Solo Pace)** | **~137 h** | **~12 weeks + 3 days** |

---

## 9. Repository Structure

```text
bewerbungshelfer/
├── README.md  LICENSE  CHANGELOG.md  MODEL_CARD.md  DATA_CARD.md  PRIVACY.md  CONTRIBUTING.md
├── docs/           DECISIONS.md  PROGRESS_LOG.md  ARCHITECTURE.md  TECH_REPORT.md
├── pyproject.toml
├── config/rules.yaml              # law/number values (work-day limits etc.) with sources
├── src/bewerbung/
│   ├── llm/        client.py  structured.py (schema validation, thinking-token stripping, <plan>/<letter> stream parser)
│   ├── prompts/    profile_extract.jinja  triage.jinja  writer.jinja  repair.jinja  critique.jinja  # frozen at v0.1.0 (SFT + runtime)
│   ├── parsing/    cv_parser.py  schemas.py
│   ├── kb/         router.py
│   ├── pipeline/   triage.py  writer.py  repair.py  critique.py
│   ├── checks/     linter.py  blockers.py  entity_grounding.py  languagetool.py
│   ├── utils/      salutation.py  grade_conversion.py  pdf_bundler.py
│   ├── render/     compiler.py  fonts/ (bundled OFL font)  templates/anschreiben.typ  templates/lebenslauf.typ
│   └── cli.py
├── knowledge/      norms/  work_rules/  phrases/  exemplars/  hiwi_thesis/
├── data_pipeline/  ba_collector.py  arbeitnow_collector.py  purge_raw_jds.py  personas.py  synth_jds.py
│                   multi_teacher.py  defect_injector.py  filter_and_pairs.py
├── training/       sft_unsloth.py  orpo_unsloth.py  export_gguf.py  notebooks/
├── eval/           rubric.md  auto_metrics.py  trap_cases.py  judge.py  calibrate.py  bakeoff/  human_eval/
├── app/            streamlit_app.py
├── tests/
└── .github/workflows/ci.yml
```

---

## 10. Release and Adoption

| Asset | Where | License |
|---|---|---|
| Code, linter, templates | GitHub | Apache-2.0 |
| KB + gold exemplars | GitHub `knowledge/` | CC-BY-4.0 |
| Synthetic dataset + eval set | HF Datasets | CC-BY-4.0 (teacher licenses permitting) |
| LoRA + merged + GGUF (4B, optional 9B) | HF Models + Ollama | Base model license (Apache-2.0) |
| Demo | HF Space | — |

**README quickstarts:**
1. **Browser:** HF Space for the deterministic tools.
2. **Private/offline:** `ollama pull …` + `pip install bewerbungshelfer && bewerbungshelfer ui`.
3. **Contribute norms without coding:** edit markdown in `knowledge/`.

**Channels:** university international office, DAAD/student groups, r/cscareerquestionsEU, r/germany, r/LocalLLaMA (for the distillation writeup).

**Budget & Student Pack Leverage (Active through Feb 2028):**
- **v0.1:** €0 (GitHub Pro/CI, Ollama local on M2 Pro 16 GB, HF Space CPU, BA + Arbeitnow APIs).
- **v1.0:** **~€20–€25** one-time baseline via OpenRouter (~€15–€20 teacher synthesis + ~€3–€5 3.5K-sample cross-family fact judge + ~€2 frontier eval; potentially **€0–€10** if Azure for Students $100 credits permit 3rd-party Mistral/DeepSeek serverless endpoints — test in Week 5) + **Kaggle `T4 x2`** (30 GPU-h/week free) for QLoRA/ORPO + **free 1-year domain** (Namecheap `.me` / `.TECH`) + **€0/month hosting** (HF Space + BYOK, never expose your own paid API key publicly).

**Tone:** report numbers, not superlatives. The bake-off and ablation tables are the credibility.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Slow local inference / 8 GB RAM swap | 2–3 calls, cached profile, thinking off, measure peak RAM in bake-off (`Qwen3.5-4B` vs `Gemma-4-E4B`) |
| Call-2 `<plan>` leaks into PDF | Stateful XML stream parser + deterministic gate blocking tags/meta-text before Typst render |
| Multi-task 4B LoRA format bleeding | Freeze distinct canonical prompts (`src/bewerbung/prompts/*.jinja`) + ≥98% Call-1 JSON post-SFT regression gate |
| Hallucinated facts | User-verified profile, two-layer fact check, 98% gate, grounding preference pairs |
| Outdated legal info | Values in `config/rules.yaml` with sources + dates, disclaimer, outdated-value detector |
| Model architecture breaks fine-tune/GGUF | Week-0 smoke test on every candidate |
| License / TDM compliance | Apache/MIT bases and teachers only; Arbeitnow linkback; `purge_raw_jds.py` per §44b Abs. 2 S. 2 UrhG |
| Privacy on hosted demo | Local-first; explicit notice before any CV goes to an external endpoint |
| Scope creep / burnout | v0.1 = 3 tabs (+ 2 zero-LLM sidebar widgets); full CV tab in v0.2; FastAPI/voice after v1.0 |
| Small-model quality on JSON | Separate small Call 1; schema validation + one retry |

---

## 12. Evolution Log

- **From v1 + Gemini v2 (merged):** triage-first workflow, user-verified cached profile, metadata-routed KB (no vector DB), ATS + plain-text output, Prof. salutation correction, Teuken license warning, 4B distillation goal, harvested preference pairs, multi-teacher data.
- **Refined in review pass 1:** Call 1 split from Call 2 for 4B reliability; GGUF smoke test applied to all candidates; v0.1 scoped to 3 tabs; local grounding honestly labeled "partial"; legal values moved to `config/rules.yaml`; surface-only preference pairs capped at 30%.
- **Final verification & hardening pass (2026-12-04):** all 12 `VERIFY` items checked against live sources; added §44b raw-JD purge step, Arbeitnow attribution note, Kaggle `T4 x2` update, `Gemma-4-E4B` RAM caveat, Call-2 `<plan>/<letter>` stream parser + leak guard, canonical SFT system prompt isolation + JSON regression gate, v0.1 sidebar ATS preview & Bavarian calculator, and realistic ~€20–€25 OpenRouter / Student Pack budget plan (12-week ~137 h solo schedule).

---

## 13. Verification Audit Log (Verified 2026-12-04)

> **Week-0 Rule:** Treat every external dependency as "trust but verify" — confirm the exact HF `LICENSE` file before downloading each bake-off model, and run a live `curl` sanity test against the BA API before writing the collector.

| ID | Status | Verified Result & Action Taken | Primary Source / Live Check |
|---|---|---|---|
| VERIFY-1 | **CONFIRMED** | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `mistralai/Ministral-3-8B-Instruct-2512` are Apache-2.0. Re-check each model card `LICENSE` at Week-0 bake-off. | `huggingface.co/Qwen/Qwen3.5-9B`, `huggingface.co/Qwen/Qwen3.5-4B`, `huggingface.co/mistralai/Ministral-3-8B-Instruct-2512` |
| VERIFY-2 | **CONFIRMED** | Qwen3.5 (3:1 Gated DeltaNet + early-fusion vision) and Ministral 3 (Pixtral ViT) are natively multimodal; both have Unsloth & `llama.cpp` support with latest builds. Week-0 smoke test kept mandatory. | HF model cards + `unsloth.ai` + `github.com/ggml-org/llama.cpp` |
| VERIFY-3 | **CONFIRMED** | `google/gemma-4-E4B-it` is Apache-2.0 (~4.5B active / ~8B total params via PLE). Added peak-RAM bake-off check for 8 GB laptops. | `huggingface.co/google/gemma-4-E4B-it` |
| VERIFY-4 | **CONFIRMED** | `openGPT-X/Teuken-7B-instruct-v0.6` is CC-BY-NC-4.0 (only older `v0.4-commercial` is Apache-2.0). Marked as **Skip**. | `huggingface.co/openGPT-X/Teuken-7B-instruct-v0.6` |
| VERIFY-5 | **CONFIRMED** | Duden / DIN 5008: address block uses `Prof. Dr.`; salutation spells out `Professor` / `Professorin` and drops `Dr.`. | `duden.de` (DIN 5008 / Briefanrede guides) |
| VERIFY-6 | **CONFIRMED** | §16b AufenthG: 140 full (>4 h) / 280 half (≤4 h) days/yr or 20 h/week; HiWi & Pflichtpraktikum excluded; applies even if older cards print 120/240. | `gesetze-im-internet.de/aufenthg_2004/__16b.html`, `make-it-in-germany.com` |
| VERIFY-7 | **CONFIRMED** | §20 AufenthG: up to 18 months (non-extendable), unrestricted work while searching, switches inside Germany to §18g/§18b. | `gesetze-im-internet.de/aufenthg_2004/__20.html`, `make-it-in-germany.com` |
| VERIFY-8 | **CONFIRMED** | BA API: `/pc/v6/jobs` (`X-API-Key: jobboerse-jobsuche`) → Base64 `referenznummer` → `/pc/v4/jobdetails/{b64}` (`stellenbeschreibung` / `stellenangebotsBeschreibung`). Live `curl` test in Week 0. | `jobsuche.api.bund.dev`, `github.com/bundesAPI/jobsuche-api` |
| VERIFY-9 | **CONFIRMED (CAVEAT)** | `https://www.arbeitnow.com/api/job-board-api` is free & public; terms require linkback attribution to `Arbeitnow.com`. Added to plan. | `arbeitnow.com/api/job-board-api` |
| VERIFY-10 | **FIXED** | §44b UrhG requires respecting machine-readable opt-outs AND deleting raw copies once TDM ends (§44b Abs. 2 S. 2). Raw training JDs purged via `purge_raw_jds.py`; 100 eval JDs rewritten as original test fixtures so they remain reusable & publicly releasable. | `gesetze-im-internet.de/urhg/__44b.html`, `gesetze-im-internet.de/urhg/__60d.html` |
| VERIFY-11 | **CONFIRMED** | `Mistral Large 3` (Apache-2.0), `Qwen3.5-122B/397B` (Apache-2.0), `DeepSeek-V3.2` (MIT). Budget set to ~€20–€25 OpenRouter baseline (incl. ~€3–€5 fact judge); provider ToS & Azure credits verified in Week 5. | HF model cards (`mistralai`, `Qwen`, `deepseek-ai`) |
| VERIFY-12 | **UPDATED** | Kaggle retired P100; free tier is **Dual T4 (`T4 x2`, 32 GB VRAM)**, 30 GPU-h/week, 12 h max session. | `kaggle.com/docs/efficient-gpu-usage` |
