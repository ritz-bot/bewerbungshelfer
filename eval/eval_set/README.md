# Frozen Held-Out Evaluation Suite (`eval/eval_set/`)

> **FROZEN ARTIFACT — DO NOT MODIFY OR TRAIN ON THESE FILES.**
> Integrity is enforced in CI via [`SHA256SUMS`](./SHA256SUMS) and [`tests/test_eval_set_integrity.py`](../../tests/test_eval_set_integrity.py).

## Purpose & Anti-Leakage Rules
This held-out suite benchmarks `v0.1.0` (Week 5: Zero-Shot vs Prompted 9B vs Prompted 4B vs Frontier Baseline) and `v1.0.0` (Week 11: Fine-Tuned `Bewerbungshelfer-4B`) on identical, copyright-clean tasks:
1. **Zero third-party copyright text:** All 100 JDs, 30 traps, and 28 personas use completely original fictional companies, research groups, and synthetic applicant profiles.
2. **Permanent training exclusion:** Week-7 synthetic training persona generation (`personas_300.jsonl`) and Week-8 filtering (`filter_and_pairs.py`) programmatically exclude all persona IDs, names, companies, and high-similarity texts against this folder.
3. **Never hill-climb individual rows:** Tune general rules/prompts on independent development examples, never on individual eval cases.

## Contents

| File | Rows | Breakdown |
|---|---:|---|
| `personas_eval.jsonl` | **28** | 28 origins, German `A1`–`native` (skewed A1–B1), `student_16b` (19) / `graduate_20` (5) / `eu_eea` (3) / `other` § 24 (1), study gaps, non-CS pivots, <6 mo graduation, relocation cases |
| `jds_100.jsonl` | **100** | **65 DE / 35 EN** across 100 unique fictional companies — `werkstudent` (38), `junior` (16), `praktikum_freiwillig` (14), `praktikum_pflicht` (12), `hiwi` (12), `abschlussarbeit` (8); Konzern / Mittelstand / Startup / Research |
| `traps_30.jsonl` | **30** | Adversarial edge cases: `Prof. Dr.` / `Dr.` Duden salutations (4), unknown-gender contacts (4), `Du` startups (3), C1/B2 German blockers (4), Pflichtpraktikum-only (3), `<6 mo` remaining study (3), location mismatch vs 100% remote contrast (3), missing-skill hallucination bait (3), outdated `120/240` § 16b card bait (2), English photo ban (1) |
| `flawed_30.jsonl` | **30** | **27** programmatically defect-injected letters (via `data_pipeline/defect_injector.py`, single + multi-defect combos across DE & EN) + **3** clean negative controls for Precision/Recall grading |
| `SHA256SUMS` | 4 | Cryptographic freeze checksums verified on every `pytest` run |
