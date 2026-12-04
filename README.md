# Bewerbungshelfer

Open-source, local-first German tech job-application assistant for international students and non-EU graduates applying to **Werkstudent**, **Praktikum**, **HiWi / Abschlussarbeit**, and entry-level tech roles (AI/ML, Software Engineering, Data Science) in Germany.

> **Status:** Week 0 (Setup, live job-API collectors & 30-prompt model bake-off). See [PLAN.md](./PLAN.md), [ROADMAP.md](./ROADMAP.md), and [docs/DECISIONS.md](./docs/DECISIONS.md) (Architecture Decision Records).

## Quickstart (Development)

```bash
uv sync --dev
uv run pytest
```

## Week-0 Model Bake-Off

```bash
# 1. Pull sample German/English tech job postings (stored locally in gitignored data/raw/)
uv run python -m data_pipeline.ba_collector --limit 25 --out data/raw/week0_sample/ba.jsonl
uv run python -m data_pipeline.arbeitnow_collector --limit 25 --out data/raw/week0_sample/arbeitnow.jsonl

# 2. Run 30-prompt bake-off across Ollama models
uv run python -m eval.bakeoff.run_bakeoff --models qwen3.5:9b qwen3.5:4b gemma4:e4b ministral-3:8b
```

## Attribution & Licenses

- **Code:** Apache-2.0 (`LICENSE`)
- **Knowledge Base & Synthetic Datasets (upcoming):** CC-BY-4.0
- Job posting metadata/testing utilizes the public [Arbeitnow.com](https://www.arbeitnow.com/) Job Board API and the Bundesagentur für Arbeit Jobsuche API. Raw third-party job descriptions are never committed or redistributed.
