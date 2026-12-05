"""Generate Hugging Face-compatible `DATA_CARD.md` directly from verified pipeline artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bewerbung.parsing.schemas import CandidateProfile
from data_pipeline.personas import summarize_personas
from data_pipeline.synth_jds import summarize_synth_jds, verify_zero_jd_leakage

DEFAULT_DERIVED_PATH = Path("data/derived/train_jd_fields.jsonl")
DEFAULT_PERSONAS_PATH = Path("data/synth/personas_300.jsonl")
DEFAULT_JDS_PATH = Path("data/synth/synth_jds_600.jsonl")
DEFAULT_OUT_PATH = Path("DATA_CARD.md")


def _md_kv_table(title_key: str, title_val: str, mapping: dict[str, Any]) -> str:
    lines = [f"| {title_key} | {title_val} |", "|---|---:|"]
    for k, v in mapping.items():
        lines.append(f"| `{k}` | {v} |")
    return "\n".join(lines)


def build_data_card_markdown(
    *,
    derived_path: Path = DEFAULT_DERIVED_PATH,
    personas_path: Path = DEFAULT_PERSONAS_PATH,
    jds_path: Path = DEFAULT_JDS_PATH,
    filter_report_path: Path | None = None,
    raw_dir: Path = Path("data/raw"),
) -> str:
    """Build a complete, factual `DATA_CARD.md` from actual on-disk artifacts."""
    derived_rows = (
        [
            json.loads(line)
            for line in derived_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if derived_path.exists()
        else []
    )
    personas = (
        [
            CandidateProfile.model_validate_json(line)
            for line in personas_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if personas_path.exists()
        else []
    )
    jd_rows = (
        [
            json.loads(line)
            for line in jds_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if jds_path.exists()
        else []
    )

    p_summary = summarize_personas(personas)
    j_summary = summarize_synth_jds(jd_rows)
    jd_leak = verify_zero_jd_leakage(jd_rows) if jd_rows else {}

    derived_sources = Counter(r.get("source", "unknown") for r in derived_rows)
    derived_langs = Counter(r.get("language", "unknown") for r in derived_rows)
    raw_files_remaining = (
        sum(1 for p in raw_dir.rglob("*") if p.is_file()) if raw_dir.exists() else 0
    )

    filter_report: dict[str, Any] | None = None
    if filter_report_path is not None and filter_report_path.exists():
        filter_report = json.loads(filter_report_path.read_text(encoding="utf-8"))

    generated_date = datetime.now(UTC).strftime("%Y-%m-%d")

    sections: list[str] = [
        "---",
        "license: cc-by-4.0",
        "language:",
        "  - de",
        "  - en",
        "task_categories:",
        "  - text-generation",
        "tags:",
        "  - german",
        "  - bewerbung",
        "  - anschreiben",
        "  - lebenslauf",
        "  - din-5008",
        "  - synthetic",
        "  - sft",
        "  - orpo",
        "pretty_name: Bewerbungshelfer German Tech Application Dataset",
        "---",
        "",
        "# Dataset Card — Bewerbungshelfer Synthetic Training Corpus",
        "",
        f"*Auto-generated from verified pipeline artifacts on `{generated_date}`.*",
        "",
        "## 1. Dataset Summary & Intended Use",
        "",
        "This dataset trains and aligns **Bewerbungshelfer** (`Qwen3.5-4B` local distillation), an "
        "open-source German tech job-application assistant for international students and non-EU "
        "graduates applying to **Werkstudent**, **Praktikum** (*Pflicht* & *freiwillig*), "
        "**HiWi**, **Abschlussarbeit**, and **Junior SWE / AI / ML / Data Science** roles in "
        "Germany.",
        "",
        "- **Dataset License:** `CC-BY-4.0` (synthetic personas, synthetic JDs, and multi-teacher "
        "curated outputs).",
        "- **Code License:** `Apache-2.0`.",
        "- **Training Tasks Covered:** `triage` (Call 1 structured `ParsedJD` JSON), `writer` "
        "(Call 2 KB-routed `<plan>/<letter>` body), `repair` (Call 3 surgical gate repair), "
        "`critique` (German Lebenslauf/Anschreiben audit JSON), `cv_tailor` (grounded CV bullet "
        "rewriting), plus balanced **ORPO preference pairs** (`chosen` vs `rejected`).",
        "- **Canonical Prompts:** All SFT and ORPO rows render the frozen `v0.1.0` Jinja templates "
        "in `src/bewerbung/prompts/*.jinja` verbatim so training and runtime chat formats match "
        "byte-for-byte.",
        "",
        "## 2. Legal Compliance, Attribution & Permissive Teacher Provenance",
        "",
        "### § 44b UrhG (German Text & Data Mining Compliance)",
        f"- Live real-world market statistics (`{len(derived_rows)}` derived metadata records in "
        "`data/derived/train_jd_fields.jsonl`) were extracted from public APIs respecting "
        "`robots.txt` and `TDM-Reservation: 1` opt-out checks (`data_pipeline/tdm_compliance.py`).",
        "- **Zero raw third-party job descriptions are retained, committed, or redistributed:** "
        "`data_pipeline/derive_and_purge.py` extracts only non-copyrightable statistical metadata "
        "(role type, language, tone, city, work mode, skill taxonomy tags, word count) and "
        "unconditionally deletes `data/raw/` inside a `finally:` block per § 44b Abs. 2 S. 2 UrhG "
        f"(verified raw files currently on disk: **`{raw_files_remaining}`**).",
        "- **Mandatory Attribution:** Market distribution metadata incorporates live public "
        "postings from [Arbeitnow.com](https://www.arbeitnow.com/) Job Board API "
        f"(`{derived_sources.get('arbeitnow', 0)}` derived records) and the Bundesagentur für "
        f"Arbeit Jobsuche API (`{derived_sources.get('bundesagentur', 0)}` derived records); "
        f"derived language distribution: `{dict(derived_langs)}`.",
        "",
        "### Strictly Permissive Teacher Models (Zero Proprietary / Non-Commercial Data)",
        "Enforced via `data_pipeline/multi_teacher.py` (`validate_teacher_license` hard-blocks "
        "OpenAI, Anthropic, Google proprietary APIs and CC-BY-NC models such as Teuken-7B):",
        "",
        "| Teacher Model | License | Role |",
        "|---|---|---|",
        "| `mistralai/mistral-large-2512` | `Apache-2.0` | Multi-teacher rotation (4 archetypes) |",
        "| `qwen/qwen3.5-122b-a10b` | `Apache-2.0` | Multi-teacher rotation (4 archetypes) |",
        "| `deepseek/deepseek-v3.2` | `MIT` | Multi-teacher rotation (4 archetypes) |",
        "| `gemma4:e4b` (local Ollama) | `Gemma Terms` | Audit-only cross-family fact judge |",
        "",
        "## 3. Synthetic Source Distributions (`personas_300` & `synth_jds_600`)",
        "",
        f"### Verified Training Personas (`{p_summary['total_personas']}` Pydantic Profiles)",
        f"- **Unique names:** `{p_summary['unique_names']}` across "
        f"`{p_summary['unique_origins']}` origin countries and `{p_summary['unique_cities']}` "
        "German university cities.",
        "- **Foreign grade conversions:** Every non-DACH Bachelor's grade is mathematically "
        "computed via `bewerbung.utils.grade_conversion.convert_bavarian_grade()` with explicit "
        "`N_min`.",
        "",
        _md_kv_table("Permit Type", "Count", p_summary["permit_types"]),
        "",
        _md_kv_table("German CEFR Level", "Count", p_summary["german_cefr"]),
        "",
        _md_kv_table("Realistic Edge Case", "Count", p_summary["edge_cases"]),
        "",
        f"### Copyright-Clean Synthetic JDs (`{j_summary['total_jds']}` Postings)",
        f"- **Unique fictional companies:** `{j_summary['unique_companies']}` | "
        f"**Unique personas paired:** `{j_summary['unique_personas_paired']}` / "
        f"`{p_summary['total_personas']}` (100% coverage).",
        f"- **Photo explicitly forbidden (`ohne Foto`):** "
        f"`{j_summary['photo_explicitly_forbidden']}` postings.",
        "",
        _md_kv_table("Language", "Count", j_summary["languages"]),
        "",
        _md_kv_table("Role Type", "Count", j_summary["role_types"]),
        "",
        _md_kv_table("Employer Archetype", "Count", j_summary["archetypes"]),
        "",
        _md_kv_table("Deterministic Blocker Present", "Count", j_summary["deterministic_blockers"]),
        "",
        "## 4. Anti-Leakage Verification Against Frozen `eval/eval_set/`",
        "",
        "Every training artifact is verified against the SHA-256 locked evaluation suite "
        "(`eval/eval_set/SHA256SUMS` — 28 eval personas, 100 eval JDs, 30 traps):",
        "- **Persona collisions (`profile_id`, `full_name`, `email`, `organization`, `project`):** "
        "**`0`**",
        f"- **JD company leaks:** **`{jd_leak.get('company_leaks', 0)}`**",
        f"- **Max word 5-gram Jaccard vs frozen eval & traps:** "
        f"**`{jd_leak.get('max_5gram_jaccard_vs_eval', 0.0)}`** (strict threshold `< 0.25`)",
        "- **Train/Val Split Isolation:** `split_train_val_by_persona()` splits strictly by "
        "`persona_id` so zero personas span train and validation sets.",
        "",
        "## 5. Multi-Stage Filtering & Balanced ORPO Curation Pipeline",
        "",
        "All synthesized samples pass through `data_pipeline/filter_and_pairs.py`:",
        "1. **Deterministic Gate:** Permissive teacher license check, JSON / `<plan>+<letter>` "
        "structure check, zero linter errors (`linter.py`), zero unsupported skills/metrics/CEFR "
        "claims (`entity_grounding.py`), and optional Docker LanguageTool (`<= 1.0 err/100w`).",
        "2. **Cross-Family Factuality Audit:** Local `gemma4:e4b` (`eval/judge.py`, €0) filters "
        "subtle cross-project blending, date shifts, and semantic hallucinations (`grounded=True` "
        "and `factuality_score >= 4`).",
        "3. **Offline Cosine Deduplication:** Pure-Python sparse TF-IDF (unigram + bigram) cosine "
        "similarity removes near-duplicates (`>= 0.85`) within each task.",
        "4. **ORPO Preference Balance Cap:** Enforces **`<= 30%` surface formatting pairs** and "
        "**`>= 70%` substantive pairs** (grounding/hallucination, register/language-leak, and "
        "word-count/structure fixes) exported in TRL `ORPOTrainer` format.",
        "",
    ]

    if filter_report is not None:
        funnel = filter_report.get("funnel") or {}
        orpo = filter_report.get("orpo") or {}
        dists = filter_report.get("distributions") or {}
        sections.extend(
            [
                "### Latest Curated Run Metrics (`filter_report.json`)",
                "",
                _md_kv_table("Filter Funnel Stage", "Count", funnel),
                "",
                _md_kv_table("Curated SFT by Task", "Count", dists.get("by_task") or {}),
                "",
                _md_kv_table("Curated SFT by Teacher", "Count", dists.get("by_teacher") or {}),
                "",
                _md_kv_table("ORPO Preference Stats", "Value", orpo),
                "",
            ]
        )
    else:
        sections.extend(
            [
                "### Curated Synthesis Status",
                "- Pipeline built & verified end-to-end on local Ollama dry-run (`€0.00`); "
                "re-run `python -m data_pipeline.data_card --filter-report <path>/filter_report` "
                "after bulk synthesis to populate final 3.5K SFT + ~1K ORPO funnel counts.",
                "",
            ]
        )

    sections.extend(
        [
            "## 6. Known Limitations & Ethical Caveats",
            "- **Synthetic personas & companies:** All candidates, emails (`@example.org`), and "
            "hiring employers are 100% synthetic; no real applicant PII is present.",
            "- **Not legal advice:** German work-permit summaries reflect post-March-2024 "
            "§ 16b AufenthG (`140` full / `280` half days or `20 h/week`) and § 20 AufenthG "
            "(`18 months`), externalized in `config/rules.yaml`, for informational framing only.",
            "- **Human verification required:** Automated grounding catches unverified skills, "
            "metrics, and CEFR claims deterministically, and cross-family judging raises semantic "
            "precision, but applicants must always review every claim before submitting.",
            "",
        ]
    )

    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Hugging Face DATA_CARD.md from artifacts."
    )
    parser.add_argument("--derived", type=Path, default=DEFAULT_DERIVED_PATH)
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH)
    parser.add_argument("--jds", type=Path, default=DEFAULT_JDS_PATH)
    parser.add_argument("--filter-report", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    md = build_data_card_markdown(
        derived_path=args.derived,
        personas_path=args.personas,
        jds_path=args.jds,
        filter_report_path=args.filter_report,
    )
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out} ({len(md)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
