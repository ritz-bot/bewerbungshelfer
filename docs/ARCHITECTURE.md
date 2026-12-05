# Bewerbungshelfer System Architecture

Bewerbungshelfer is a **local-first, deterministic-first** application pipeline for German tech job applications (Werkstudent, Praktikum, HiWi / Abschlussarbeit, Junior SWE/AI/ML/Data roles). The core engineering principle (`ADR-002`) is simple: **never ask an LLM to do what deterministic Python or Typst can guarantee 100% of the time.**

---

## 1. End-to-End Call 0 → 1 → 2 → Gate → 3 Pipeline

```mermaid
flowchart TD
    CV["User CV PDF / YAML"] --> ATS["pymupdf Text + Link Extraction & ATS Check"]
    ATS --> CACHE{"SHA-256 Profile Cache Hit?"}
    CACHE -- Yes --> PROF["Verified CandidateProfile JSON"]
    CACHE -- No --> CALL0["Call 0: profile_extract.jinja (temp=0, JSON)"]
    CALL0 --> PROF

    JD["Raw Job Description (DE or EN)"] --> PRESCAN["Deterministic Pre-Scan: Lang, Du/Sie, Photo Ban, Hard Blockers"]
    PRESCAN --> CALL1["Call 1: triage.jinja (temp=0, ParsedJD JSON)"]
    PROF --> CALL1
    CALL1 --> FIT["FitReport + Merged Blockers + Requirement->Evidence Map"]

    FIT --> KB["Deterministic YAML Metadata KB Router"]
    KB --> CALL2["Call 2: writer.jinja (<plan> + <letter> body-only)"]
    PROF --> CALL2
    CALL2 --> STREAM["StatefulPlanLetterParser + DIN Micro-Typography Normalizer"]

    STREAM --> GATE["Deterministic Gate: Linter + Partial Grounding + 1-Page Typst PDF + Optional LT"]
    GATE -- "PASS (typical: 2 calls)" --> OUT["1-Page DIN 5008 PDF + Plain Text + Audit Report"]
    GATE -- "FAIL (max 1 retry)" --> CALL3["Call 3: repair.jinja (Surgical Fix Only)"]
    CALL3 --> GATE2["Re-Run Deterministic Gate"]
    GATE2 --> OUT
```

### Latency & Budget Discipline
- **Call 0 (CV → JSON):** Runs **once** per CV PDF, cached by SHA-256 in `~/.cache/bewerbungshelfer/`, extracting both selectable text and embedded PDF URI links (`page.get_links()`).
- **Call 1 (Triage):** Strict Pydantic v2 JSON (`temperature=0.0`, 1 automatic schema-repair retry) merged with deterministic overrides (`detect_language`, `detect_tone`, `detect_photo_forbidden`, `scan_hard_blockers`, CEFR non-blocker filtering).
- **Call 2 (Plan + Body):** Generates `<plan>...</plan><letter>...</letter>` containing **only body paragraphs**; deterministic code renders all headers, addresses, salutations, dates, subjects, closings, and `Anlagen:` around it.
- **Conditional Call 3 (Repair):** Triggered **only** if a blocking deterministic gate error occurs (max 1 pass). Trivial German micro-typography (lowercasing known non-noun openers after the salutation comma and adding DIN 5008 `%` spacing) is fixed deterministically in 0 ms (`normalize_german_body_typography`) so Call 3 is reserved strictly for semantic or structural failures.

---

## 2. Deterministic vs. LLM Responsibility Split

| Concern | Owner | Module | Why |
|---|---|---|---|
| Address block, `Prof.`/`Dr.` Duden salutation, gender-neutral fallback, closing without German comma | **Deterministic Python** | `src/bewerbung/utils/salutation.py` | 100% Duden/DIN 5008 compliance; zero gender guessing from first names |
| Language (`de`/`en`), `Du`/`Sie` register, AGG photo ban, hard blockers (`C1`, `Pflichtpraktikum`, city, `<6 mo`) | **Deterministic Python + Call-1 Merge** | `src/bewerbung/checks/blockers.py`, `pipeline/triage.py` | Eliminates silent language drift and bogus LLM "no blocker" warnings |
| Modified Bavarian Grade conversion (`N_min` required) | **Deterministic Python** | `src/bewerbung/utils/grade_conversion.py` | Exact arithmetic; never relies on LLM math |
| Externalized § 16b (`140/280`, `20 h/wk`) & § 20 (`18 mo`) rules & outdated `120/240` detection | **YAML Config + Linter** | `config/rules.yaml`, `checks/linter.py` | Single maintainable source of truth with verification dates & URLs |
| Leak guard (`<plan>`, placeholders), DE/EN clichés, `Sie`-caps, DE-in-EN leak, word bounds | **Deterministic Python** | `src/bewerbung/checks/linter.py` | Zero-latency checking + powers 0-LLM `Bewerbungs-Check` tab |
| A4 DIN 5008 Form B layout, fold/punch marks, bundled OFL Inter font, strict `page_count == 1` | **Offline Typst + `pymupdf`** | `src/bewerbung/render/compiler.py`, `templates/anschreiben.typ` | Identical PDF wraps on macOS & Linux; JSON `sys_inputs` prevents markup injection |
| Evidence selection, argument synthesis, tailored German/English prose, honest gap framing | **Local / BYOK LLM** | `pipeline/writer.py`, `pipeline/repair.py` | Genuine natural-language synthesis grounded strictly in `CandidateProfile` |

---

## 3. Metadata-Routed Markdown KB vs. Vector RAG (`ADR-004`)

Rather than bundling an embedding model and vector database (~200–500 MB RAM overhead + non-deterministic retrieval), all German norms live as small YAML-frontmatter Markdown files under `knowledge/` (`CC-BY-4.0`):

- **Deterministic Routing (`KnowledgeRouter.route`):** Filters KB documents by exact `(role_type, language, applicant_type, tone)` tags. A non-EU `werkstudent` applying in formal German **always** receives `student-permit-16b`, `werkstudent-norms`, `anschreiben-din5008`, `cliches-and-understatement`, `cefr-honesty-and-gaps`, and `du-vs-sie-register` — never `graduate-permit-20`.
- **Prompt Hygiene for 4B–9B Models:** Deterministic-only docs (`anlagen-checklist`, `photo-policy-agg`, `formal-register-salutations`) are omitted from Call-2 prompts, and full prose exemplars default to off at local inference (`include_exemplars=False`, toggleable for ablations) because live Week-2 testing proved 9B models copy domain terms from competing candidate biographies.
- **Lexical Q&A Fallback:** `rank-bm25` provides instant zero-dependency keyword search over `knowledge/` for free-text questions.

---

## 4. Stateful `<plan>...</plan><letter>...</letter>` Stream Parser

Streaming raw LLM tokens directly to a UI risks flashing `<plan>` reasoning or broken split tags (`<let` + `ter>`). `StatefulPlanLetterParser` (`src/bewerbung/llm/structured.py`) maintains a small bounded lookahead buffer matching any tag prefix (`<plan>`, `</plan>`, `<letter>`, `</letter>`):
- Emits typed `("plan", chunk)` events to a collapsible reasoning drawer.
- Emits typed `("letter", chunk)` events to the live Anschreiben canvas.
- Drops any stray preamble or trailing text outside XML tags, with a graceful unclosed-tag fallback in `parse_plan_and_letter`.

---

## 5. Honest Fact-Checking Architecture (`ADR-007`)

We never claim a 100% deterministic hallucination detector. Instead, Bewerbungshelfer explicitly separates **fast local partial grounding** (runtime) from **deep cross-family LLM judging** (offline eval & dataset filtering):

| Layer | Where It Runs | What It Catches | Known Limits (Disclosed in UI/CLI) |
|---|---|---|---|
| **Local Partial Grounding** (`checks/entity_grounding.py`) | Runtime (<5 ms, 0 LLM, 100% offline) | Invented skills/tools (65+ tech taxonomy with DE/EN gap-framing exemption), unverified percentages & metrics, inflated German/English CEFR levels | Cannot catch paraphrased soft claims (*"led 3 sprints"*) or cross-project attribution blending |
| **Cross-Family Fact Judge** (`eval/judge.py`, Week 5 & 8) | Offline eval & dataset filtering (`gemma4:e4b` local or frontier API) | Semantic claim decomposition, project attribution errors, subtle date/role distortions | Too heavy/slow for default 8 GB laptop runtime |
| **Human Verification Banner** | Always shown in CLI & UI | Final pre-send verification of every factual claim | Mandatory user responsibility before submitting |

---

## 6. Privacy, Offline Safety & Legal Boundaries

- **Local-First Default:** `LLMClient` defaults to local Ollama (`http://localhost:11434/v1`) using `reasoning_effort="none"` (with `BadRequestError` fallback) and bypasses `HTTP_PROXY` strictly for loopback hosts (`localhost`, `127.0.0.1`, `::1`) so university Wi-Fi or VPN proxies never break local inference.
- **Explicit BYOK Consent:** Any external OpenAI-compatible endpoint requires explicit user configuration and displays a privacy notice in the UI; zero API keys are embedded in public deployments.
- **§ 44b UrhG Compliance:** Raw third-party job postings (`data/raw/`) are `.gitignore`d, checked against `robots.txt` / `TDM-Reservation` opt-outs (`tdm_compliance.py`), and purged immediately after derived-field extraction (`purge_raw_jds.py`). Frozen evaluation benchmarks (`eval/eval_set/`) contain 100% original fictional postings locked with `SHA256SUMS`.
