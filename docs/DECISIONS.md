# Architecture & Engineering Decision Records (ADRs)

**Project:** Bewerbungshelfer — Open-Source German Tech Job-Application Assistant  
**Status:** Finalized for Week 0–12 Execution (`v0.1.0` → `v1.0.0`, locked 2026-12-04)  
**Purpose:** Document *why* every major model, architecture, data, legal, tooling, and scope decision was chosen over competing alternatives — along with explicit trade-offs and revisit triggers.

---

## Quick Decision Index

| ID | Topic | Final Decision | Rejected Alternatives |
|---|---|---|---|
| [ADR-001](#adr-001-hybrid-pipeline--gated-4b-distillation) | Modeling Paradigm | Hybrid: deterministic pipeline + metadata KB first, then **gated 4B QLoRA SFT + ORPO distillation** | Prompt-only forever; Fine-tune-only; Domain-Adaptive Pretraining (DAPT) |
| [ADR-002](#adr-002-base-model-selection-apache-20-shortlist--week-0-bake-off) | Base Models | **Locked via Week-0 Bake-Off:** `qwen3.5:9b` (Main 16 GB), `qwen3.5:4b` (8 GB Distillation Target, 4.55 GB), `gemma4:e4b` (kept as 16 GB runner-up / local cross-family fact judge, 100% JSON); `ministral-3:8b` **eliminated & deleted** | Llama / Gemma-3 custom licenses; `Teuken-7B v0.6` (CC-BY-NC); `ministral-3:8b` (36.7% JSON, 87% clichés) |
| [ADR-003](#adr-003-23-focused-llm-calls-vs-1-shot-or-78-chained-calls) | Pipeline Topology | Cached user-verified Call 0 → Call 1 small JSON triage → Call 2 streamed `<plan>/<letter>` → deterministic gate → conditional Call 3 repair | Single-shot prompt; 7–8 sequential LLM calls; single giant fused JSON call |
| [ADR-004](#adr-004-deterministic-metadata-routed-kb--bm25-vs-vector-rag) | Knowledge Retrieval | ~35 YAML-tagged Markdown docs routed deterministically + `rank-bm25` | Chroma/FAISS + `bge-m3` (2.2 GB); LangChain / LlamaIndex RAG frameworks |
| [ADR-005](#adr-005-triage-first-workflow--v01-scope-discipline) | Product Workflow & Scoping | Triage-first workflow; v0.1 = 3 tabs + 2 zero-LLM sidebar widgets; full CV LLM tab in dedicated Week-6 `v0.2.0` | Anschreiben-only tool; building all 4+ tabs + FastAPI + voice in v0.1 |
| [ADR-006](#adr-006-deterministic-code-over-llm-prompts-for-german-norms--law) | Rules & Legal Facts | Code for salutations (Duden `Prof.` rule), Bavarian grade (`N_min`), XML leak guard, & `config/rules.yaml` (§16b `140/280`, §20) | Asking the LLM to format salutations, calculate grades, or remember immigration law |
| [ADR-007](#adr-007-honest-two-layer-fact-grounding) | Hallucination Control | Local entity/metric check honestly labeled **"Partial Check"** in UI + cross-family LLM fact judge in CI/eval (≥98% gate) | Running a second 8B LLM live on user laptops; claiming local regex is a full fact-checker |
| [ADR-008](#adr-008-multi-teacher-permissive-synthesis--balanced-preference-pairs) | Training Data & Alignment | 100% synthetic personas + 3 permissive teachers (`Mistral Large 3`, `Qwen3.5` MoE, `DeepSeek-V3.2`) + harvested ORPO/DPO pairs (≤30% surface-only) | Collecting real user CVs; GPT/Claude teacher distillation; single-teacher SFT; discarding failed generations |
| [ADR-009](#adr-009-job-posting-sources--44b-urhg-tdm-compliance) | Job Data & Copyright | BA 2-step API + Arbeitnow API (with linkback) + `robots.txt`/TDM opt-out check + immediate `purge_raw_jds.py` + **100 rewritten original eval JDs** | Scraping LinkedIn/StepStone/Indeed/XING; stockpiling raw scraped JDs indefinitely |
| [ADR-010](#adr-010-canonical-prompt-freeze-at-v010-week-5) | Multi-Task Prompt Isolation | Iterate prompts during Weeks 1–4 beta, then **freeze canonical Jinja prompts at `v0.1.0` (Week 5)** + ≥98% Call-1 JSON post-SFT gate | Freezing untested prompts in Week 1; using inconsistent prompts between SFT & inference |
| [ADR-011](#adr-011-in-process-typst--bundled-ofl-font--dual-pdf-export) | Document Rendering | In-process `typst` Python bindings + vendored offline DIN 5008 templates + **bundled OFL font (Week 2)** + `pymupdf` 1-page gate + separate/merged PDF & plain-text copy | LaTeX/TeXLive; HTML/WeasyPrint; ReportLab; single merged PDF only |
| [ADR-012](#adr-012-zero-dep-python-linter--pluggable-languagetool) | Grammar & Norm Checking | Always-on zero-dep Python German linter; LanguageTool pluggable (`off` default / Docker in CI & eval / opt-in API) | Mandatory self-hosted LanguageTool Docker JVM container for every local user |
| [ADR-013](#adr-013-local-first-ollama--cpu-byok-hf-space) | Hosting, Privacy & Cost | Local Ollama default (100% private, €0/mo) + Free HF Space (0-LLM CPU tools + BYOK with explicit privacy notice) | Running 8B GGUF on free 2-vCPU HF Space; embedding personal paid API key publicly; renting paid GPU servers |
| [ADR-014](#adr-014-python-stack-uv-openai-compatible-client-streamlit-deferred-extras) | Tech Stack & Schedule | `uv`, Pydantic v2, single OpenAI-compatible client, Streamlit, Kaggle `T4 x2`, honest 12-week (~137 h) solo cadence; FastAPI & voice post-v1.0 | Global pip/Poetry; provider-locked SDKs; optimistic 10-week overloaded schedule |
| [ADR-015](#adr-015-ollama-v1-thinking-control--kaggle-single-t4-pinning) | Runtime & Training Quirks | Use OpenAI-standard `reasoning_effort="none"` on `/v1/chat/completions` (never native `think: false`) and pin `CUDA_VISIBLE_DEVICES="0"` on Kaggle `T4 x2` | Passing `extra_body={"think": False}` to `/v1/` (silently ignored → `0w` outputs); letting `SFTTrainer` wrap 4-bit Unsloth in `DataParallel` |

---

## Detailed Decision Records

### ADR-001: Hybrid Pipeline + Gated 4B Distillation

- **Context:** We want a free, open-source assistant that produces genuinely natural German tech applications (zero hallucinations, DIN 5008, formal register) while running offline on consumer laptops and trainable on free Kaggle GPUs by a solo Master's student.
- **Options Considered:**
  1. **Prompting / RAG only (no fine-tuning):** Fast to ship, zero GPU training, but 4B local models still sound translated/cliché-heavy and struggle to match 9B/frontier register.
  2. **Fine-tuning only (no KB / deterministic pipeline):** Baking German visa rules, work-hour limits, and DIN 5008 formatting into weights goes stale immediately, cannot cite official sources, and cannot guarantee 1-page output.
  3. **Domain-Adaptive Pretraining (DAPT):** Continued pretraining on German corpora before SFT. Requires 100M–1B+ tokens and multi-GPU compute far beyond free Kaggle `T4 x2` quotas, for minimal gain because modern multilingual base models already know German grammar.
  4. **Hybrid: Pipeline + Metadata KB first (`v0.1`), then Gated 4B QLoRA SFT + ORPO (`v1.0`).**
- **Decision:** **Option 4.** Ship the prompted + deterministic pipeline first (`v0.1.0`, Week 5). Gate fine-tuning on real human/automated evaluation results, focusing distillation on a **4B local laptop model** (and fine-tuning the 8–9B model *only* if prompted 8–9B misses `<4.0/5` register or `>0.2` cliché gates). **No DAPT.**
- **Why:** Generic AI letters fail primarily because they don't map specific JD requirements to concrete candidate evidence — pipeline structure fixes that first. Once `v0.1` proves utility, distilling verified multi-teacher outputs into a fast 4B model creates the killer open-source deliverable: *"near-9B German application quality offline on an 8 GB student laptop."*
- **Trade-offs / Revisit:** Adds ~4 weeks of data + training work after `v0.1`. If prompted 4B unexpectedly passes every v1.0 release gate in Week 5, we can skip SFT or narrow it solely to cliché/format alignment.

---

### ADR-002: Base Model Selection (Apache-2.0 Shortlist + Week-0 Bake-Off)

- **Context:** We plan to release merged weights, LoRA adapters, and GGUFs freely for both non-commercial and commercial use without restrictive redistribution clauses.
- **Options Considered:**
  1. **Llama 3.x / Gemma 3:** Strong general capability, but custom community licenses add attribution, use-policy, or redistribution strings.
  2. **`openGPT-X/Teuken-7B-instruct-v0.6`:** German-focused, but `v0.6` is licensed under **CC-BY-NC-4.0 (Non-Commercial)** (only older `v0.4-commercial` is Apache-2.0) — license contamination risk.
  3. **`EuroLLM-9B-Instruct`:** Apache-2.0 with strong EU language fluency, but weaker structured JSON and strict instruction adherence.
  4. **Apache-2.0 Modern Shortlist (`Qwen/Qwen3.5-9B`, `mistralai/Ministral-3-8B-Instruct-2512`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`) selected via an empirical Week-0 bake-off.**
- **Decision:** **Option 4 — Empirical Week-0 Bake-Off Completed (120 generations on Apple M2 Pro 16 GB; full table in [`eval/bakeoff/results.md`](../eval/bakeoff/results.md)):**
  - **Main Model (16 GB / v0.1):** **`qwen3.5:9b`** — 0/30 clichés, 0/30 `MfG,` comma errors, 30/30 exact 250–450w length, 7.53 GB peak RAM, 17.0 tok/s.
  - **8 GB Laptop Distillation Target (`v1.0`):** **`qwen3.5:4b`** — **only model under 5 GB (`4.55 GB` peak RAM)**, 29.0 tok/s, 0/30 `MfG,` errors, 3/30 clichés, same Qwen3.5 family/chat template as Main.
  - **Secondary / Local Cross-Family Fact Judge:** **`gemma4:e4b`** — hit **100.0% (30/30) Call-1 JSON** and **32.0 tok/s** with cleanest factual grounding, but confirmed our PLE RAM warning at **8.92 GB** (too heavy for 8 GB laptops) plus 37% clichés / 70% `MfG,` comma bug. Kept locally as a zero-cost cross-family fact-grounding judge candidate.
  - **Eliminated & Deleted:** **`ministral-3:8b`** — 36.7% JSON, 87% clichés, 100% `MfG,` comma bug, leaked markdown/placeholders; deleted via `ollama rm`.
  - **Skipped:** `openGPT-X/Teuken-7B-instruct-v0.6` (CC-BY-NC-4.0 non-commercial license).
- **Why:**
  - All 4 shortlisted models are **Apache-2.0** and officially available in the Ollama library (`qwen3.5`, `ministral-3`, `gemma4`).
  - **Architecture caution caught upfront:** Both `Qwen3.5` (3:1 Gated DeltaNet + early-fusion vision) and `Ministral-3` (Pixtral ViT) are natively multimodal, and `Gemma-4-E4B` has ~4.5B effective active params but **~8B total params** via Per-Layer Embeddings (higher RAM footprint than a true 4B dense model).
  - Therefore, the Week-0 bake-off measures **Call-1 JSON first-try rate, tok/s, Peak RAM (GB), LanguageTool errors, blind naturalness**, AND runs a **mandatory Kaggle `T4 x2` 10-step Unsloth → merge → GGUF → Ollama smoke test** to disqualify any model with broken fine-tuning/export tooling before we spend 40 hours on data.
- **Trade-offs / Revisit:** Requires ~7 h upfront in Week 0. If Gated DeltaNet or VLM layers break GGUF export during Week-0 smoke testing, fallback cleanly to pure-text Apache-2.0 `Qwen3-8B` / `Qwen3-4B`.

---

### ADR-003: 2–3 Focused LLM Calls vs. 1-Shot or 7–8 Chained Calls

- **Context:** The primary deployment target is local Ollama on student laptops (8–16 GB RAM).
- **Options Considered:**
  1. **Single-shot prompt (`JD + CV → Letter`):** Fast (1 call), but produces generic letters, mixes up JSON triage with prose, skips hard-blocker warnings, and frequently hallucinates skills.
  2. **7–8 chained LLM calls (`CV Parse → JD Parse → Match → Plan → Write → LLM Fact Judge → Revise → Translate`):** On local 4B–8B Ollama models, 7–8 sequential calls take **4–6 minutes per letter** and suffer severe error compounding across steps.
  3. **Fused giant Call 1 (`JD Parse + Triage + Evidence Map + Plan + CV Bullets` in one huge JSON):** Overloads 4B models, degrading JSON schema compliance and reasoning depth.
  4. **2–3 focused calls with cached verified profile:**
     - **Call 0 (once per user, cached & user-edited in UI):** `CV → profile.json`
     - **Call 1 (small JSON, thinking OFF):** `JD Parse + Hard-Blocker Triage`
     - **Call 2 (streamed `<plan>...</plan><letter>...</letter>`):** `Plan + Anschreiben`
     - **Deterministic Gate (<1 s, 0 LLM calls)** → **Call 3 (conditional repair, ONLY if gate fails)**
     - **English translation:** on-demand button click only (never blocks generation).
- **Decision:** **Option 4.**
- **Why:** Cuts local laptop latency from ~5 minutes down to **~30–60 seconds**, eliminates CV-parsing hallucinations at the root (because the user verifies `profile.json` once), keeps Call 1's JSON small enough for 4B models to hit ≥98% first-try validity, and guarantees the repair call runs only when needed.
- **Trade-offs / Revisit:** Combining `<plan>` + `<letter>` in Call 2 creates a tag-leak risk on small models — mitigated directly by a **stateful XML stream parser** (routes `<plan>` to a collapsible UI expander) + a deterministic gate blocking any leftover XML/English meta-text before PDF compilation.

---

### ADR-004: Deterministic Metadata-Routed KB + BM25 vs. Vector RAG

- **Context:** Our German application knowledge base consists of ~25–35 concise, structured Markdown documents (DIN 5008, §16b/§20 work rules, role norms, salutations, phrase bank, exemplars).
- **Options Considered:**
  1. **Vector RAG (`bge-m3` ~2.2 GB embeddings + Chroma/FAISS + LangChain/LlamaIndex):** Industry default buzzword stack, but adds >2.2 GB model downloads, heavy C++/PyTorch deps, framework debugging overhead, and **stochastic retrieval misses** (e.g., cosine search accidentally dropping the §16b work-hour doc or retrieving a `Praktikum` rule for a `Werkstudent` posting).
  2. **Hardcoding all norms in one massive system prompt:** Bloats context window with irrelevant rules (hurts 4B models) and makes non-coder community updates impossible.
  3. **Deterministic YAML-frontmatter Metadata Router (`~60 lines`) + pure-Python `rank-bm25`:** Every KB doc carries explicit tags (`roles`, `languages`, `applicant_types`, `tone`, `last_verified`, `sources`). The router returns 100% of matching docs deterministically.
- **Decision:** **Option 3.**
- **Why:** For <100 curated policy/norm documents, deterministic tag routing beats vector search on **recall (100% unit-testable), install size (<1 MB vs >2.2 GB), latency (0 ms), and reproducibility**. German speakers and HR volunteers can fix norms via simple Markdown PRs without touching Python.
- **Trade-offs / Revisit:** Only add dense embeddings / vector search if a future version (`v2+`) ingests hundreds of unstructured company profiles or Q&A transcripts.

---

### ADR-005: Triage-First Workflow & v0.1 Scope Discipline

- **Context:** International students send 100–300 applications with near-zero responses. Solo part-time bandwidth is strictly ~10–12 h/week (~137 h total over 12 weeks).
- **Options Considered:**
  1. **Anschreiben-only generator:** Misses the biggest real-world rejection drivers — applying blindly to jobs with hidden C1 German requirements, `Pflichtpraktikum`-only rules, or city/relocation mismatches, plus ATS-unreadable CVs.
  2. **Build everything in v0.1 (Triage + Anschreiben + Full CV Audit/Tailoring + FastAPI + Interview Coach + Voice):** Classic solo-project burnout trap (~220+ h before a single real user tests anything).
  3. **Triage-first v0.1 (3 tabs + 2 zero-LLM sidebar widgets) → dedicated `v0.2.0` CV/ATS week (Week 6) → `v1.0.0` distilled 4B model (Week 12) → FastAPI & Voice strictly Post-v1.0.**
- **Decision:** **Option 3.**
- **Why:**
  - Running **Hard-Blocker Triage** before generation stops students from wasting time on guaranteed auto-rejects.
  - Including **ATS PDF Parse Preview** (`pymupdf` check already run in Call 0) and the **Bavarian Grade Calculator** (20 lines pure Python) in the v0.1 sidebar gives huge instant value at ~45 min cost and 0 LLM calls.
  - Deferring full LLM CV bullet tailoring + `lebenslauf.typ` to a dedicated Week 6 (`v0.2.0`) keeps Weeks 1–5 focused so real classmates test `v0.1.0` by Week 4–5.
- **Trade-offs / Revisit:** v0.1 users won't have automated CV bullet rewriting for 1 extra week (Week 5 → Week 6), which is a small, clean trade-off for shipping on schedule.

---

### ADR-006: Deterministic Code Over LLM Prompts for German Norms & Law

- **Context:** LLMs systematically make repeatable formal-German and legal errors (lowercase `sie`, dropping `Prof.` in `Prof. Dr.` salutations, guessing gender from international names, hallucinating pre-2024 `120/240` student work days, miscalculating the modified Bavarian grade formula when `N_min` varies across countries).
- **Options Considered:**
  1. **Prompt engineering only:** Fragile, especially on 4B models; even frontier models occasionally slip on `Prof. Dr.` or outdated 2023 immigration stats.
  2. **Hardcoding legal numbers inside Python code:** Reliable today, but forces code releases whenever German law changes.
  3. **Deterministic Python modules + externalized `config/rules.yaml` (with official source URLs & `last_verified` dates).**
- **Decision:** **Option 3.**
- **Why:** *Rule of thumb: if deterministic code can guarantee 100%, never ask an LLM to guess.*
  - `salutation.py` guarantees Duden/DIN 5008 (`Frau Prof. Dr. Schmidt` in address block; `Sehr geehrte Frau Professorin Schmidt,` in salutation; never guesses gender from first names).
  - `grade_conversion.py` requires explicit user-provided `N_min` (with country presets + Anabin disclaimer) so Indian/Pakistani/Chinese passing thresholds never silently skew German grades by 0.4 points.
  - `config/rules.yaml` stores §16b (`140/280` + 20 h + HiWi/Pflichtpraktikum exemptions + outdated `120/240` ban) & §20 (`18 months`) cleanly separated from code, always accompanied by *"Not legal advice — verify with your Ausländerbehörde"*.
- **Trade-offs / Revisit:** Requires maintaining `config/rules.yaml` periodically (mitigated by `last_verified` dates and community PR templates).

---

### ADR-007: Honest Two-Layer Fact Grounding

- **Context:** A single hallucinated skill or fake metric in a cover letter can destroy a candidate's credibility in a German technical interview.
- **Options Considered:**
  1. **Run a second cross-family LLM fact-checker live inside the local app:** Impossible UX on 8–16 GB laptops (users won't download two 5 GB models or double inference latency).
  2. **Local regex/entity check marketed as "100% hallucination-free":** Dishonest — entity matching catches invented tools (`Kubernetes`), numbers (`35%`), employers, degrees, and CEFR levels, but misses paraphrased claims (*"led a 5-person engineering team"*).
  3. **Two-Layer Grounding:** Fast local entity/claim check in the UI honestly labeled **"Partial Local Fact Check — verify before sending"** + cross-family LLM fact-grounding judge in offline CI/eval (`≥98%` zero-hallucination release gate).
- **Decision:** **Option 3.**
- **Why:** Keeps local inference fast and single-model while still catching the most dangerous tech-skill/metric hallucinations live in red highlights, AND holds `v1.0` training & release gates to a strict cross-family semantic factuality audit.
- **Trade-offs / Revisit:** Adds ~€3–€5 to the offline Week-8 filtering budget (~3,500 judge calls) — explicitly budgeted into our ~€20–€25 OpenRouter baseline.

---

### ADR-008: Multi-Teacher Permissive Synthesis & Balanced Preference Pairs

- **Context:** Training a genuinely open-source German application LLM requires ~2,000+ high-quality instruction examples and ~1,000 preference pairs with zero GDPR or copyright/ToS contamination.
- **Options Considered:**
  1. **Collect real student CVs and cover letters:** Severe GDPR personal-data liability; even "anonymized" CVs are easily re-identifiable from university + graduation year + employer combinations.
  2. **Distill from GPT-4o / Claude:** Violates OpenAI/Anthropic Terms of Service restricting use of outputs to train competing models — would prevent cleanly releasing weights & dataset.
  3. **Single open-weight teacher SFT (discarding failed generations):** Produces a subtle "single-teacher accent" (mode collapse) and wastes ~1,500 gate-failed raw outputs.
  4. **100% synthetic personas + 3 permissive open-weight teachers (`Mistral Large 3` Apache-2.0, `Qwen3.5-122B/397B` Apache-2.0, `DeepSeek-V3.2` MIT) rotated across 4 tone archetypes + harvesting gate-failed vs passing outputs as balanced `(chosen, rejected)` ORPO/DPO pairs.**
- **Decision:** **Option 4** (with GPT/Claude used strictly as evaluation upper-bound baselines, and API provider ToS verified in Week 5).
- **Why:**
  - 100% GDPR-clean and legally redistributable under CC-BY-4.0 / Apache-2.0.
  - Multi-teacher + 4 tone archetypes + offline semantic cosine filter (`<0.85`) prevent template collapse.
  - Harvesting gate failures gives ~1,000 preference pairs **for free**, and **capping surface-only pairs (`sie`→`Sie`) at ≤30%** ensures ORPO/DPO actually teaches grounding, specificity, and natural German prose (≥70% substantive pairs) rather than merely overfitting to linter regexes.
- **Trade-offs / Revisit:** Costs ~€20–€25 on OpenRouter (~€15–€20 synthesis + ~€3–€5 fact judge + ~€2 frontier eval; potentially €0–€10 if Azure for Students permits 3rd-party serverless models). If ORPO hurts JSON formatting in Week-9 ablations, ship Stage-1 SFT and report both honestly.

---

### ADR-009: Job Posting Sources & §44b UrhG TDM Compliance

- **Context:** Realistic German/English tech job postings are needed to inspire synthetic training JDs and construct a realistic evaluation suite, without violating platform ToS or German copyright law.
- **Options Considered:**
  1. **Scraping LinkedIn, StepStone, Indeed, or XING:** Explicitly prohibited by ToS and actively enforced legally/technically.
  2. **Storing raw third-party job postings privately indefinitely (including as the held-out eval set):** Conflicts with **§44b Abs. 2 S. 2 UrhG**, which requires deleting raw TDM copies once analysis is complete, and prevents open-sourcing the eval benchmark.
  3. **Public APIs + §44b Opt-Out + Immediate Purge + Rewritten Original Eval Fixtures:**
     - Collect training inspiration via **Bundesagentur für Arbeit 2-step API** (`/pc/v6/jobs` → Base64 `/pc/v4/jobdetails/{b64}`) and **Arbeitnow Public API** (with required `Arbeitnow.com` linkback attribution), both guarded by `check_tdm_optout()` (`robots.txt` + `TDM-Reservation` header).
     - Pull the 600 training JDs in **Week 7** (right when synthesis starts), extract derived structured fields, and immediately run `purge_raw_jds.py` so raw third-party text lives on disk for minutes, not months.
     - Build the **100 held-out eval JDs** in **Week 3** by rewriting real postings into **original, copyright-clean test fixtures** (40 hand-written + 60 LLM-drafted & human-edited), paired with 25–30 hand-written eval personas.
- **Decision:** **Option 3.**
- **Why:** Fully respects §44b UrhG opt-out & deletion duties, eliminates raw-data retention vs eval-reusability conflict, and allows publishing the entire 100-case eval benchmark openly on Hugging Face Datasets for reproducible research.
- **Trade-offs / Revisit:** Rewriting 100 eval JDs takes ~7–8 h in Week 3 — explicitly budgeted into a dedicated Eval Freeze week so nothing slips.

---

### ADR-010: Canonical Prompt Freeze at `v0.1.0` (Week 5)

- **Context:** Fine-tuning a single `r=16` 4B LoRA across 4 distinct tasks (Call-1 strict JSON, Call-2 `<plan>/<letter>` prose, Critique JSON, CV audit) risks **multi-task format bleeding** (JSON keys leaking into letters or prose leaking into Call 1).
- **Options Considered:**
  1. **Ad-hoc prompts per script:** Causes train/inference mismatch and format bleeding on 4B models.
  2. **Freeze prompts in Week 1 before the pipeline runs:** Guarantees locking in untested prompt bugs before Week-2 integration and Week-4 classmate beta feedback.
  3. **Iterate draft Jinja prompts (`src/bewerbung/prompts/*.jinja`) during Weeks 1–4, then freeze them at the `v0.1.0` tag (end of Week 5)** — right before Week-7 synthesis — and add **≥98% Call-1 JSON first-try pass rate** as a hard post-SFT regression gate.
- **Decision:** **Option 3.**
- **Why:** Gives 4 full weeks of real-world prompt refinement (including 10–15 beta testers and Round-1 human eval), while guaranteeing 100% verbatim prompt consistency across synthesis, SFT, ORPO, and runtime inference.
- **Trade-offs / Revisit:** Any major prompt redesign after `v1.0` requires re-running a quick SFT pass on the updated format.

---

### ADR-011: In-Process `typst` + Bundled OFL Font + Dual PDF Export

- **Context:** Proper DIN 5008 visual layout (margins, folding marks, DIN-lang address window, strict 1-page limit) accounts for a massive share of the *"this looks genuinely German"* impression — while modern German ATS portals (Personio, SAP SuccessFactors, Workday) require clean text-based PDFs and often separate uploads or plain-text boxes.
- **Options Considered:**
  1. **LaTeX / TeXLive:** Gold-standard typography, but requires a 2–4 GB TeXLive install — terrible onboarding friction for non-technical students.
  2. **HTML/CSS + WeasyPrint / wkhtmltopdf:** Native Cairo/Pango/GTK library dependency headaches on macOS/Windows and brittle DIN 5008 pagination.
  3. **ReportLab:** Low-level imperative coordinates, hard to maintain clean templates.
  4. **In-process `typst` Python package (`pip install typst`) + vendored offline `.typ` templates + bundled OFL font (from Week 2) + `pymupdf` `len(doc) == 1` check.**
- **Decision:** **Option 4**, offering **3 output modes**: separate ATS-safe PDFs (default), optional merged `Bewerbungsmappe.pdf (<5 MB)` for email applications, and plain-text copy for online portal boxes.
- **Why:** Compiles A4 DIN 5008 PDFs in **<100 ms** in pure Python with zero external binaries or internet calls; bundling an OFL font (`Inter` / `Source Sans 3`) in Week 2 guarantees macOS dev machines and Linux HF Spaces produce byte-consistent 1-page pagination; `pymupdf` programmatically enforces the 1-page limit rather than guessing from word count alone.
- **Trade-offs / Revisit:** Typst templates are vendored offline, so upstream `@preview/briefs` updates aren't pulled automatically (desirable for offline stability and reproducible PDFs).

---

### ADR-012: Zero-Dep Python Linter + Pluggable LanguageTool

- **Context:** German grammar & formal-register checking is essential both for end-user quality (`Bewerbungs-Check`) and for filtering 3,500 synthetic training outputs.
- **Options Considered:**
  1. **Mandatory self-hosted LanguageTool Docker container for every user:** Requires Docker + 1.5–4 GB RAM JVM + 30–60 s boot time — kills adoption for non-technical students and competes with Ollama on 8–16 GB laptops.
  2. **Always call LanguageTool public API:** Sends private CVs/cover letters to a 3rd-party server (violates local-first privacy) and hits 20 req/min rate limits.
  3. **Always-on zero-dep Python German Linter (`linter.py`) + Pluggable LanguageTool (`off` default for local users / Docker in GitHub CI & offline eval / opt-in public API with explicit privacy notice).**
- **Decision:** **Option 3.**
- **Why:** Catches the highest-severity German application mistakes (`Sie/Ihnen`, `Prof.` salutation, clichés, anglicisms, `120/240` outdated law, DIN dates/numbers, XML leaks, 1-page overflow) in **<50 ms with 0 RAM overhead and 100% privacy**, while still using full self-hosted LanguageTool Docker in CI, offline evaluation, and Week-8 dataset filtering (`≤1.0 error/100w`).
- **Trade-offs / Revisit:** Local users with LanguageTool `off` don't get deep German case/declension checking (e.g., Dativ/Akkusativ) unless they toggle Docker or opt-in LT API — clearly documented in UI.

---

### ADR-013: Local-First Ollama + CPU/BYOK HF Space

- **Context:** CVs contain sensitive personal data (name, address, grades, nationality, residence permit). Meanwhile, the project must stay **€0/month** to host after release.
- **Options Considered:**
  1. **Run 4B–8B GGUF directly on a free HF Space (2 vCPU, 16 GB RAM):** Generates at ~2–4 tok/s → multi-call pipeline takes 6–10+ minutes and times out under concurrent users.
  2. **Host a public web demo backed by your own paid API key:** A single viral Reddit/WhatsApp post (500 students × 5 applications) creates a surprise €100–€300+ bill overnight.
  3. **Rent a dedicated cloud GPU (A10G/L4):** Costs €300–€600/month — unsustainable for a free student open-source project.
  4. **Dual-Mode Distribution:**
     - **Primary (Private & Free):** Local install (`pip`/`uvx` + `ollama pull`) — 100% offline, zero data leaves localhost.
     - **Instant Browser Preview (Free HF Space CPU):** Runs all deterministic 0-LLM tools (`Bewerbungs-Check`, ATS CV Parse Preview, Bavarian Grade Calculator, DIN 5008 PDF compiler) in `<1 s`; enables AI generation **only** via user-supplied endpoint/key (BYOK) with an explicit privacy banner.
- **Decision:** **Option 4.**
- **Why:** Delivers both the **strongest possible GDPR/privacy story** for real CVs AND a fast, zero-install browser entry point with **strictly €0/month recurring cost**.
- **Trade-offs / Revisit:** Browser-only visitors need an API key to test live AI generation on the Space (mitigated by clear 1-click free-tier OpenRouter/Groq BYOK instructions and a 3-line local Ollama quickstart).

---

### ADR-014: Python Stack (`uv`, OpenAI-Compatible Client, Streamlit) & Honest 12-Week Pace

- **Context:** Solo CS Master's student working ~10–12 h/week on an **Apple M2 Pro (16 GB unified memory)** with a GitHub Student Developer Pack (active through Feb 2028).
- **Options Considered:**
  1. **Provider-specific SDKs (`ollama-python` + `anthropic` + `google-genai`):** Duplicates client logic and locks inference/eval to one backend.
  2. **React/Next.js + FastAPI + Docker Compose from Day 1:** Doubles frontend/infra hours before core German quality is even proven.
  3. **Aggressive 10-week / 111 h schedule:** Silently hides 20–28 h overload weeks (KB writing, 100-JD rewriting, v0.2 CV tab).
  4. **Lean, portable Python stack (`uv`, Pydantic v2, single `openai`-SDK compatible client, Streamlit, Kaggle `T4 x2`) on a realistic 12-week (~137 h, max 12 h/week) schedule, deferring FastAPI & Voice strictly to Post-v1.0.**
- **Decision:** **Option 4.**
- **Why:**
  - One OpenAI-compatible client talks seamlessly to **Ollama, OpenRouter, vLLM, llama.cpp server, Azure AI Foundry, and HF Inference** with zero code changes.
  - `uv` provides sub-second lockfile reproducibility (`uv.lock`) without global pip pollution.
  - Streamlit ships a polished 3–4 tab UI in ~5 hours instead of 30 hours.
  - Capping every week at ≤12 h (with dedicated Eval Freeze Week 3 and dedicated `v0.2.0` Week 6) prevents solo burnout while still shipping public `v0.1.0` at Week 5 and full distilled `v1.0.0` at Week 12.
- **Trade-offs / Revisit:** Streamlit isn't suited for high-concurrency multi-tenant SaaS — if community adoption warrants a programmatic API or custom frontend after `v1.0.0`, `src/bewerbung/` is cleanly decoupled from `app/streamlit_app.py` so `app/api.py` (FastAPI) wraps it in <1 day.

---

### ADR-015: Ollama `/v1/` Thinking Control & Kaggle Single-T4 Pinning

- **Context:** Two subtle runtime incompatibilities surfaced during Week-0 execution on modern reasoning-capable models (`Qwen3.5`, `Gemma 4`) and Kaggle's dual-GPU environment (`T4 x2`).
- **Observed Failures & Options Considered:**
  1. **Ollama `/v1/chat/completions` Thinking Toggle:** Passing Ollama's native `extra_body={"think": False}` to the OpenAI-compatible `/v1/` endpoint was silently dropped by Ollama's compatibility layer, causing `qwen3.5:9b` to spend all `max_tokens` inside hidden reasoning and emit `0w` blank content + `JSON=FAIL`.
     - *Option A:* Switch to Ollama's proprietary `/api/chat` SDK (breaks OpenAI-compatible portability across OpenRouter/vLLM/Azure).
     - *Option B:* Pass OpenAI's standard **`reasoning_effort="none"`** (mapped by Ollama `/v1/` to thinking-off for Qwen3.5 & Gemma 4), with automatic fallback stripping `reasoning_effort` on `BadRequestError` for non-reasoning backends.
  2. **Kaggle `T4 x2` Multi-GPU Unsloth Behavior:** Unsloth 4-bit QLoRA is single-GPU; leaving both T4 GPUs visible causes Hugging Face `SFTTrainer` to wrap 4-bit `bitsandbytes` weights in PyTorch `DataParallel`, triggering a fatal crash.
- **Decision:** **Option B** (`reasoning_effort="none"` in `src/bewerbung/llm/client.py`) + explicit `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` at the top of all Kaggle Unsloth notebooks (`training/notebooks/smoke_test_kaggle.ipynb`).
- **Why:** Preserves 100% OpenAI-API portability while immediately fixing `0w` empty generations (`JSON=OK`, ~277–330 words) and guaranteeing crash-free free-tier Kaggle `T4 x2` runs.
- **Trade-offs / Revisit:** Uses 1 of 2 T4 cards per Unsloth job (sufficient since 4B QLoRA takes only ~1–1.8 h on a single 16 GB T4). If we ever fine-tune >14B models, switch to multi-GPU `accelerate` / FSDP or rent a single 24–80 GB GPU.
