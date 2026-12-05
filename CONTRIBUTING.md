# Contributing to Bewerbungshelfer

We welcome contributions from both **German-speaking recruiters/engineers (no Python needed!)** and **software / ML engineers**.

---

## 1. Contributing to the German Knowledge Base (No Python Required!)

All German application norms, phrasing guides, and work-rule notes live as plain Markdown files under [`knowledge/`](./knowledge/) (licensed under **CC-BY-4.0**):
- `knowledge/norms/*.md` — DIN 5008, Duden salutations, Werkstudent/Praktikum/HiWi/Junior norms, relocation framing, CV norms.
- `knowledge/phrases/*.md` — Cliché replacements, German understatement, CEFR honesty & gap framing.
- `knowledge/work_rules/*.md` — § 16b & § 20 AufenthG informational notes (always include official `.de` source URLs and `last_verified` date!).
- `knowledge/exemplars/*.md` — Gold body-only exemplars (must use **100% fictional personas** with zero overlap with `eval/`).

### How to open a KB PR
1. Edit or add a Markdown file in `knowledge/` keeping the YAML frontmatter block (`id`, `kind`, `roles`, `languages`, `applicant_types`, `tone`, `last_verified`, `sources`).
2. Or simply open a **[KB Correction Issue](.github/ISSUE_TEMPLATE/kb-correction.yml)** — no git setup needed!
3. If editing time-sensitive legal limits or linter rules, update [`config/rules.yaml`](./config/rules.yaml) alongside the Markdown doc.

---

## 2. Contributing Code (Python / Typst / Streamlit)

### Local Dev Setup
```bash
uv sync --dev
.venv/bin/ruff check src data_pipeline eval tests app
.venv/bin/pytest -v
```

### Run the Streamlit App Locally
```bash
.venv/bin/streamlit run app/streamlit_app.py
```

---

## 3. Non-Negotiable Repository Guardrails

1. **Never commit personal CVs or raw third-party job postings (`data/raw/`):** All third-party job descriptions are excluded from git under § 44b UrhG and must be purged after derived extraction (`data_pipeline/purge_raw_jds.py`).
2. **Never modify frozen evaluation files (`eval/eval_set/`):** `tests/test_eval_set_integrity.py` enforces cryptographic `SHA256SUMS` checks in CI. Never train on or tune prompts against individual eval rows.
3. **Never hardcode API keys or send user CVs externally by default:** Local Ollama / 0-LLM mode must remain the default, with explicit privacy notices on any opt-in BYOK or external API feature.
4. **Keep tests green:** Every bugfix or new linter/blocker rule should include a regression unit test under `tests/`.
