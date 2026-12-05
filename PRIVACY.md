# Privacy & Data Handling Policy

Bewerbungshelfer is designed to be **local-first and privacy-preserving by default**. Job applications contain highly sensitive personal data (full name, phone number, address, grades, residence-permit status), so we treat data minimization as an architectural invariant.

---

## 1. Local Mode (Default — 100% Private)
When you run Bewerbungshelfer locally with **Ollama** (`http://localhost:11434/v1`) or in **0-LLM Tools Only** mode:
- **Zero external network calls:** Your CV, job descriptions, cover letters, and compiled PDFs never leave your machine.
- **Zero telemetry:** Bewerbungshelfer contains no analytics, crash-reporting beacons, tracking pixels, or hidden API calls.
- **Offline PDF typography:** DIN 5008 PDF compilation uses `typst` in-process with bundled OFL `Inter` fonts (`src/bewerbung/render/fonts/`). No external font or package downloads happen at runtime.
- **Loopback proxy safety:** Local Ollama requests bypass `HTTP_PROXY` / `HTTPS_PROXY` environment variables strictly for `localhost` / `127.0.0.1` / `::1` so your CV is never accidentally forwarded through a university or VPN proxy.
- **Local SHA-256 CV Cache:** Parsed `CandidateProfile` JSON files are cached only in `~/.cache/bewerbungshelfer/` on your local disk so Call 0 does not re-run on unchanged PDFs. Delete that folder at any time to wipe the cache.

## 2. Optional External Features (Explicit User Opt-In Only)
1. **External BYOK (Bring Your Own Key) LLM Endpoint:**
   - If you select **External BYOK API** (e.g., OpenRouter or another OpenAI-compatible provider), the UI displays an explicit warning: *"Your CV & JD will be sent to this external provider."*
   - API keys entered in the Streamlit sidebar are held in session memory only and are **never** written to disk, logs, or git.
   - Public Hugging Face Space deployments **never** embed a shared paid API key.
2. **LanguageTool Grammar Checking (`--lt` / Sidebar selector):**
   - Defaults to **`off`** (zero external calls).
   - **`docker`** mode connects only to your local container (`http://localhost:8010/v2/check`).
   - **`public_api`** mode is strictly opt-in and explicitly warns that your letter text is transmitted to `api.languagetool.org`.

## 3. Public Hugging Face Space Deployment
- The free CPU Space runs all **0-LLM tools** (`Bewerbungs-Check`, ATS CV Parse Preview, Modified Bavarian Grade Calculator, offline Typst compilation) inside your ephemeral session container without calling external AI providers.
- Uploaded files are processed in temporary files during your session and are not stored in any database or repository.

## 4. Legal & Accuracy Disclaimers
- **Not legal advice:** § 16b and § 20 AufenthG summaries (`config/rules.yaml`, `knowledge/work_rules/`) are informational only; verify your exact work authorization with your local Ausländerbehörde.
- **Not an official grade conversion:** Modified Bavarian Formula conversions (`grade_conversion.py`) are non-binding approximations; German universities and uni-assist determine official grades.
- **Partial local fact check:** Runtime grounding (`entity_grounding.py`) catches invented tech skills, unverified metrics, and inflated CEFR levels, but cannot guarantee 100% semantic accuracy. **Always review every claim before submitting an application.**
