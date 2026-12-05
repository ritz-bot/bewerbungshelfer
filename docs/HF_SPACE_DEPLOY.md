# Deploying Bewerbungshelfer on Hugging Face Spaces (Free CPU Basic)

Bewerbungshelfer runs on a **free Hugging Face Space (CPU Basic, Streamlit SDK)** with **zero server-side API keys**:
- **Works immediately with 0 LLM / 0 API key:**
  - Tab 3: **Bewerbungs-Check** (instant German/English norms, clichés, Duden salutation, `120/240` outdated-law linter)
  - Sidebar: **ATS CV PDF Parse Preview** (`pymupdf` + clickable link extraction)
  - Sidebar: **Modified Bavarian Grade Calculator** (explicit `N_min` + country presets)
  - Tab 1: **Instant 0-LLM JD Pre-Scan** (language, `Du`/`Sie`, photo ban, hard blockers)
  - Offline **DIN 5008 Form B 1-page Typst PDF compiler** (bundled OFL `Inter` font)
- **Optional BYOK AI Generation:** Visitors can supply their own OpenRouter / OpenAI-compatible API key in the sidebar (held in memory only, with mandatory privacy notice). **Never embed your own paid API key in Space Secrets.**

## 1. Space Metadata (`README.md` frontmatter on the HF Space repo)

```yaml
---
title: Bewerbungshelfer
emoji: 📄
colorFrom: blue
colorTo: slate
sdk: streamlit
sdk_version: 1.40.0
python_version: 3.11
app_file: app/streamlit_app.py
pinned: false
license: apache-2.0
---
```

## 2. Requirements File on the HF Space
Copy `requirements-hf.txt` to `requirements.txt` in the Space repo (and include `-e .` or set `PYTHONPATH=src:.` via Space variables so `bewerbung` and `app` resolve cleanly):

```bash
# In the HF Space repo root:
cp requirements-hf.txt requirements.txt
echo "-e ." >> requirements.txt
```

## 3. Private Beta Share Message (10–15 RPTU / International Classmates)
- Share the HF Space link for instant 0-LLM testing (`Bewerbungs-Check` + ATS PDF Check + Grade Calculator), plus the 3-line local Ollama setup for 100% private AI cover-letter generation:
  ```bash
  ollama pull qwen3.5:9b   # or qwen3.5:4b on 8 GB laptops
  uv sync
  .venv/bin/streamlit run app/streamlit_app.py
  ```
- Ask testers to log bugs via GitHub Issue template **[Beta Tester Feedback](../.github/ISSUE_TEMPLATE/beta-feedback.yml)** (redacting personal CV data).
