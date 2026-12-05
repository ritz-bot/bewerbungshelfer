"""Week 8 filtering, cross-family fact judging, offline cosine dedup, and balanced ORPO curation.

Pipeline stages (all runnable at €0 using local `gemma4:e4b` + deterministic checks):
1. Permissive license + strict schema/deterministic Gate re-verification (`linter=0`,
   `entity_grounding=0`, optional LanguageTool `<= 1.0 errors / 100w`).
2. Optional cross-family factuality audit (`gemma4:e4b` via `eval.judge.judge_fact_grounding`,
   resumably cached per `sample_id`) catching subtle semantic & cross-project attribution errors.
3. Offline pure-Python TF-IDF (1-2 gram) cosine similarity deduplication (`< 0.85` threshold)
   within each task.
4. Programmatic anti-leakage gate verifying 0% overlap against frozen `eval/eval_set/`.
5. Balanced ORPO preference pair curation enforcing `<= 30%` surface / `>= 70%` substantive
   ratios in TRL `ORPOTrainer`-compatible format.
6. Persona-grouped train/val split (zero cross-split persona leakage) + stratified 100-row
   human spot-check export (`spot_check.jsonl` + `spot_check.md`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.checks.languagetool import LTMode, check_languagetool
from bewerbung.checks.linter import lint_letter
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.llm.structured import parse_plan_and_letter
from bewerbung.parsing.schemas import CandidateProfile, ParsedJD, ToneRegister
from bewerbung.pipeline.critique import BulletTailoringPayload, LLMCritiqueReport
from data_pipeline.multi_teacher import SURFACE_ISSUE_CODES, validate_teacher_license
from data_pipeline.tdm_compliance import save_jsonl
from eval.judge import FactJudgment, judge_fact_grounding

DEFAULT_EVAL_SET_DIR = Path("eval/eval_set")
_TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+")


def _extract_assistant_content(record: dict[str, Any]) -> str:
    messages = record.get("messages") or []
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            return str(msg.get("content") or "").strip()
    return ""


def _extract_user_content(record: dict[str, Any]) -> str:
    messages = record.get("messages") or []
    for msg in messages:
        if msg.get("role") == "user":
            return str(msg.get("content") or "").strip()
    return ""


def _tokenize_ngrams(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < 2:
        return tokens
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def build_tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    """Compute L2-normalized sparse TF-IDF vectors (unigrams + bigrams) in pure Python."""
    n_docs = len(texts)
    if n_docs == 0:
        return []

    term_counts_per_doc: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for text in texts:
        counts = Counter(_tokenize_ngrams(text))
        term_counts_per_doc.append(counts)
        for term in counts:
            df[term] += 1

    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
    vectors: list[dict[str, float]] = []
    for counts in term_counts_per_doc:
        if not counts:
            vectors.append({})
            continue
        raw_vec = {term: (1.0 + math.log(c)) * idf[term] for term, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in raw_vec.values()))
        if norm > 0:
            vectors.append({t: v / norm for t, v in raw_vec.items()})
        else:
            vectors.append({})
    return vectors


def sparse_cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    """Exact cosine similarity between two L2-normalized sparse vectors."""
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2[k] for k, val in v1.items() if k in v2)


def deduplicate_by_cosine(
    records: list[dict[str, Any]],
    *,
    max_cosine: float = 0.85,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate records within each task using offline TF-IDF cosine similarity `< max_cosine`.

    Records are ordered by quality priority (higher factuality score first, first-pass before
    repaired) so the highest-quality representative of any near-duplicate cluster is retained.
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec.get("task") or "other")].append(rec)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for _task, task_rows in by_task.items():
        # Prefer higher judge score and cleaner first-pass drafts
        ordered = sorted(
            task_rows,
            key=lambda r: (
                -int(r.get("factuality_score", 5)),
                bool(r.get("repaired", False)),
                str(r.get("sample_id") or ""),
            ),
        )
        texts = [_extract_assistant_content(r) for r in ordered]
        vectors = build_tfidf_vectors(texts)

        kept_vecs: list[dict[str, float]] = []
        for rec, vec in zip(ordered, vectors, strict=True):
            is_dup = False
            max_seen = 0.0
            for prev_vec in kept_vecs:
                sim = sparse_cosine(vec, prev_vec)
                if sim > max_seen:
                    max_seen = sim
                if sim >= max_cosine:
                    is_dup = True
                    break
            if is_dup:
                dropped.append(
                    {
                        "sample_id": rec.get("sample_id"),
                        "task": rec.get("task"),
                        "reason": f"cosine_dup ({max_seen:.3f} >= {max_cosine})",
                    }
                )
            else:
                kept.append(rec)
                kept_vecs.append(vec)

    return kept, dropped


def verify_sft_record_deterministic(
    record: dict[str, Any],
    *,
    personas_by_id: dict[str, CandidateProfile],
    lt_mode: LTMode = "off",
    max_lt_errors_per_100w: float = 1.0,
) -> tuple[bool, list[str]]:
    """Re-verify permissive teacher license, chat format, schema, linter, grounding, and LT."""
    reasons: list[str] = []

    teacher = str(record.get("teacher") or "")
    try:
        spec = validate_teacher_license(teacher)
        if spec.license_name not in {"Apache-2.0", "MIT"}:
            reasons.append(f"non_permissive_license:{spec.license_name}")
    except ValueError as exc:
        reasons.append(f"invalid_teacher:{exc}")

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return False, [*reasons, "invalid_messages_structure"]
    if messages[-1].get("role") != "assistant":
        return False, [*reasons, "last_message_not_assistant"]

    assistant = _extract_assistant_content(record)
    if not assistant:
        return False, [*reasons, "empty_assistant_content"]

    task = str(record.get("task") or "")
    persona_id = str(record.get("persona_id") or "")
    profile = personas_by_id.get(persona_id)
    if profile is None:
        return False, [*reasons, f"unknown_persona_id:{persona_id}"]

    if task == "triage":
        try:
            ParsedJD.model_validate_json(assistant)
        except ValidationError as exc:
            reasons.append(f"invalid_triage_json:{exc.error_count()}")

    elif task == "writer":
        parsed = parse_plan_and_letter(assistant)
        if not parsed.plan_text.strip() or not parsed.letter_body.strip():
            reasons.append("missing_plan_or_letter_tags")
        else:
            lang = str(record.get("language") or "de")
            tone: ToneRegister = str(record.get("tone") or "sie")  # type: ignore[assignment]
            lint_res = lint_letter(parsed.letter_body, language=lang, tone=tone, is_body_only=True)
            if not lint_res.passed:
                err_codes = [i.code for i in lint_res.issues if i.severity == "error"]
                reasons.append(f"linter_fail:{','.join(err_codes)}")
            ground = check_entity_grounding(parsed.letter_body, profile)
            if not ground.passed:
                claims = [u.claim for u in ground.unsupported_claims]
                reasons.append(f"grounding_fail:{','.join(claims)}")
            if lt_mode != "off":
                lt_res = check_languagetool(parsed.letter_body, language=lang, mode=lt_mode)
                if (
                    lt_res.errors_per_100w is not None
                    and lt_res.errors_per_100w > max_lt_errors_per_100w
                ):
                    reasons.append(
                        f"lt_fail:{lt_res.errors_per_100w:.2f}>{max_lt_errors_per_100w:.2f}"
                    )

    elif task == "repair":
        parsed = parse_plan_and_letter(assistant)
        if not parsed.letter_body.strip():
            reasons.append("missing_repair_letter")
        else:
            lang = str(record.get("language") or "de")
            tone = str(record.get("tone") or "sie")  # type: ignore[assignment]
            lint_res = lint_letter(parsed.letter_body, language=lang, tone=tone, is_body_only=True)
            if not lint_res.passed:
                err_codes = [i.code for i in lint_res.issues if i.severity == "error"]
                reasons.append(f"linter_fail:{','.join(err_codes)}")
            ground = check_entity_grounding(parsed.letter_body, profile)
            if not ground.passed:
                claims = [u.claim for u in ground.unsupported_claims]
                reasons.append(f"grounding_fail:{','.join(claims)}")

    elif task == "critique":
        try:
            report = LLMCritiqueReport.model_validate_json(assistant)
            if not report.issues:
                reasons.append("critique_zero_issues")
        except ValidationError as exc:
            reasons.append(f"invalid_critique_json:{exc.error_count()}")

    elif task == "cv_tailor":
        try:
            payload = BulletTailoringPayload.model_validate_json(assistant)
            if not payload.items:
                reasons.append("cv_tailor_empty_items")
            for item in payload.items:
                for b in item.tailored_bullets:
                    g = check_entity_grounding(b, profile)
                    if not g.passed:
                        claims = [u.claim for u in g.unsupported_claims]
                        reasons.append(f"cv_grounding_fail:{','.join(claims)}")
                        break
        except ValidationError as exc:
            reasons.append(f"invalid_cv_tailor_json:{exc.error_count()}")

    else:
        reasons.append(f"unknown_task:{task}")

    return len(reasons) == 0, reasons


def check_no_eval_leakage(
    records: list[dict[str, Any]],
    *,
    eval_set_dir: Path = DEFAULT_EVAL_SET_DIR,
    max_5gram_jaccard: float = 0.25,
) -> dict[str, Any]:
    """Programmatically verify 0% leakage against frozen `eval/eval_set/` before training."""
    eval_personas_path = eval_set_dir / "personas_eval.jsonl"
    eval_jds_path = eval_set_dir / "jds_100.jsonl"
    eval_traps_path = eval_set_dir / "traps_30.jsonl"

    eval_persona_ids: set[str] = set()
    eval_names: set[str] = set()
    eval_companies: set[str] = set()
    eval_jd_5grams: list[tuple[str, set[tuple[str, ...]]]] = []

    if eval_personas_path.exists():
        for line in eval_personas_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("profile_id"):
                eval_persona_ids.add(str(row["profile_id"]).lower())
            if row.get("full_name"):
                eval_names.add(str(row["full_name"]).strip().lower())

    for path in (eval_jds_path, eval_traps_path):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            comp = str((row.get("expected") or {}).get("company") or "").strip()
            if comp:
                eval_companies.add(comp.lower())
            jd_text = str(row.get("jd_text") or "")
            rid = str(row.get("eval_id") or row.get("trap_id") or path.name)
            eval_jd_5grams.append((rid, _word_5grams(jd_text)))

    pid_leaks = 0
    name_leaks = 0
    company_leaks = 0
    worst_jaccard = 0.0

    for rec in records:
        pid = str(rec.get("persona_id") or "").lower()
        if pid in eval_persona_ids:
            pid_leaks += 1
        blob = (_extract_user_content(rec) + "\n" + _extract_assistant_content(rec)).lower()
        for nm in eval_names:
            if nm and nm in blob:
                name_leaks += 1
                break
        for comp in eval_companies:
            if comp and comp in blob:
                company_leaks += 1
                break
        if rec.get("task") in {"triage", "writer"}:
            cur5 = _word_5grams(_extract_assistant_content(rec))
            for _eid, e5 in eval_jd_5grams:
                if cur5 and e5:
                    inter = len(cur5 & e5)
                    if inter > 0:
                        sim = inter / (len(cur5) + len(e5) - inter)
                        if sim > worst_jaccard:
                            worst_jaccard = sim

    report = {
        "eval_persona_id_leaks": pid_leaks,
        "eval_name_leaks": name_leaks,
        "eval_company_leaks": company_leaks,
        "max_5gram_jaccard_vs_eval": round(worst_jaccard, 4),
    }
    if pid_leaks or name_leaks or company_leaks or worst_jaccard >= max_5gram_jaccard:
        raise AssertionError(f"Frozen eval_set leakage detected in training dataset: {report}")
    return report


def run_cross_family_fact_filter(
    records: list[dict[str, Any]],
    *,
    personas_by_id: dict[str, CandidateProfile],
    jds_by_id: dict[str, str],
    judge_client: LLMClient,
    cache_path: Path,
    min_factuality_score: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit `writer` rows with cross-family LLM fact judge (e.g. local `gemma4:e4b`, €0)."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[str(row["sample_id"])] = row

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rec in records:
        if rec.get("task") != "writer":
            kept.append(rec)
            continue

        sid = str(rec.get("sample_id") or "")
        if sid in cache:
            verdict = FactJudgment.model_validate(cache[sid]["verdict"])
        else:
            profile = personas_by_id[str(rec["persona_id"])]
            jd_text = jds_by_id.get(str(rec.get("train_id") or ""), "")
            parsed = parse_plan_and_letter(_extract_assistant_content(rec))
            verdict = judge_fact_grounding(
                letter_text=parsed.letter_body,
                profile=profile,
                jd_text=jd_text,
                judge_client=judge_client,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {"sample_id": sid, "verdict": verdict.model_dump(mode="json")},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fh.flush()

        enriched = {
            **rec,
            "factuality_score": verdict.factuality_score,
            "fact_judge_grounded": verdict.grounded,
        }
        if verdict.grounded and verdict.factuality_score >= min_factuality_score:
            kept.append(enriched)
        else:
            rejected.append(
                {
                    "sample_id": sid,
                    "train_id": rec.get("train_id"),
                    "task": "writer",
                    "reason": (
                        f"fact_judge_reject (score={verdict.factuality_score}, "
                        f"invented={verdict.invented_claims[:2]}, "
                        f"attrib={verdict.attribution_errors[:2]})"
                    ),
                    "verdict": verdict.model_dump(mode="json"),
                    "raw_record": rec,
                }
            )

    return kept, rejected


def classify_orpo_category(rejection_codes: list[str]) -> Literal["surface", "substantive"]:
    """Tag an ORPO pair as `surface` only if ALL failure codes are purely formatting/cliché."""
    cleaned = [c.strip().upper() for c in rejection_codes if c and c.strip()]
    if cleaned and all(c in SURFACE_ISSUE_CODES for c in cleaned):
        return "surface"
    return "substantive"


def build_balanced_orpo_pairs(
    raw_pairs: list[dict[str, Any]],
    *,
    personas_by_id: dict[str, CandidateProfile],
    max_surface_ratio: float = 0.30,
    seed: int = 202607,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate and balance ORPO preference pairs (`<= 30%` surface, `>= 70%` substantive).

    Every kept pair guarantees:
    - `chosen` passes deterministic linter + grounding cleanly (`0` errors)
    - `chosen != rejected` and both are non-empty
    - TRL `ORPOTrainer` schema (`prompt`, `chosen`, `rejected` chat lists) preserved.
    """
    rng = random.Random(seed)
    valid_substantive: list[dict[str, Any]] = []
    valid_surface: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    invalid_count = 0

    for pair in raw_pairs:
        pid = str(pair.get("pair_id") or "")
        if pid and pid in seen_pair_ids:
            continue
        prompt_msgs = pair.get("prompt_messages") or []
        chosen = str(pair.get("chosen") or "").strip()
        rejected = str(pair.get("rejected") or "").strip()
        persona = personas_by_id.get(str(pair.get("persona_id") or ""))

        if not prompt_msgs or not chosen or not rejected or chosen == rejected or persona is None:
            invalid_count += 1
            continue

        # Re-verify `chosen` strictly passes deterministic Gate
        parsed_chosen = parse_plan_and_letter(chosen)
        lang = str(pair.get("language") or "de")
        tone: ToneRegister = str(pair.get("tone") or "sie")  # type: ignore[assignment]
        lint_ok = lint_letter(
            parsed_chosen.letter_body, language=lang, tone=tone, is_body_only=True
        ).passed
        ground_ok = check_entity_grounding(parsed_chosen.letter_body, persona).passed
        if not (lint_ok and ground_ok and parsed_chosen.letter_body.strip()):
            invalid_count += 1
            continue

        codes = [str(c) for c in (pair.get("rejection_codes") or [])]
        category = classify_orpo_category(codes)
        formatted_pair = {
            "pair_id": pid or f"orpo_{len(seen_pair_ids) + 1:04d}",
            "train_id": pair.get("train_id"),
            "persona_id": pair.get("persona_id"),
            "task": pair.get("task", "writer"),
            "archetype": pair.get("archetype", "mittelstand"),
            "teacher": pair.get("teacher", "unknown"),
            "language": lang,
            "tone": tone,
            "pair_category": category,
            "rejection_codes": codes,
            # TRL ORPOTrainer conversational format
            "prompt": prompt_msgs,
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
        if pid:
            seen_pair_ids.add(pid)
        if category == "surface":
            valid_surface.append(formatted_pair)
        else:
            valid_substantive.append(formatted_pair)

    # Enforce strict `<= max_surface_ratio` surface cap
    n_sub = len(valid_substantive)
    if n_sub == 0:
        # Never emit a 100%-surface ORPO set
        kept_surface: list[dict[str, Any]] = []
        trimmed_surface = len(valid_surface)
    else:
        max_surface = int(math.floor(n_sub * (max_surface_ratio / (1.0 - max_surface_ratio))))
        if len(valid_surface) > max_surface:
            rng.shuffle(valid_surface)
            kept_surface = valid_surface[:max_surface]
            trimmed_surface = len(valid_surface) - max_surface
        else:
            kept_surface = list(valid_surface)
            trimmed_surface = 0

    balanced = [*valid_substantive, *kept_surface]
    rng.shuffle(balanced)

    total = len(balanced)
    surface_share = round(len(kept_surface) / total, 4) if total else 0.0
    sub_share = round(n_sub / total, 4) if total else 0.0
    stats = {
        "raw_pairs_in": len(raw_pairs),
        "invalid_pairs_dropped": invalid_count,
        "valid_substantive": n_sub,
        "valid_surface_before_cap": len(valid_surface),
        "surface_trimmed_for_balance": trimmed_surface,
        "final_orpo_pairs": total,
        "surface_ratio": surface_share,
        "substantive_ratio": sub_share,
    }
    return balanced, stats


def split_train_val_by_persona(
    records: list[dict[str, Any]],
    *,
    val_ratio: float = 0.08,
    seed: int = 202607,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-split SFT dataset strictly by `persona_id` so zero personas span train & val."""
    if len(records) <= 1:
        return list(records), []

    persona_ids = sorted({str(r.get("persona_id") or "") for r in records})
    if len(persona_ids) <= 1:
        return list(records), []

    rng = random.Random(seed)
    rng.shuffle(persona_ids)
    n_val_personas = max(1, round(len(persona_ids) * val_ratio))
    val_pids = set(persona_ids[:n_val_personas])

    train_rows = [r for r in records if str(r.get("persona_id") or "") not in val_pids]
    val_rows = [r for r in records if str(r.get("persona_id") or "") in val_pids]
    return train_rows, val_rows


def export_spot_check_packet(
    records: list[dict[str, Any]],
    *,
    out_dir: Path,
    sample_size: int = 100,
    seed: int = 202607,
) -> list[dict[str, Any]]:
    """Export a stratified human spot-check packet (`spot_check.jsonl` + `spot_check.md`)."""
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec.get("task") or "other")].append(rec)

    selected: list[dict[str, Any]] = []
    tasks = sorted(by_task)
    if tasks:
        per_task = max(1, sample_size // len(tasks))
        for t in tasks:
            pool = list(by_task[t])
            rng.shuffle(pool)
            selected.extend(pool[:per_task])
        if len(selected) < sample_size:
            seen_ids = {r.get("sample_id") for r in selected}
            leftovers = [r for r in records if r.get("sample_id") not in seen_ids]
            rng.shuffle(leftovers)
            selected.extend(leftovers[: sample_size - len(selected)])
    selected = selected[:sample_size]

    save_jsonl(selected, out_dir / "spot_check.jsonl")

    md_lines = [
        "# Week-8 Stratified Human Spot-Check Packet",
        "",
        f"Generated: `{datetime.now(UTC).isoformat()}` | Rows: **{len(selected)}**",
        "",
        "Check each sample for: (1) zero invented claims/tools/metrics, "
        "(2) natural German/English register matching `Du`/`Sie`, "
        "(3) zero clichés or prompt leakage.",
        "",
    ]
    for i, rec in enumerate(selected, start=1):
        assistant = _extract_assistant_content(rec)
        preview = assistant[:900] + ("..." if len(assistant) > 900 else "")
        md_lines.extend(
            [
                f"## {i}. `{rec.get('sample_id')}` "
                f"({rec.get('task')} · {rec.get('teacher')} · "
                f"{rec.get('language', 'n/a')}/{rec.get('tone', 'n/a')})",
                f"- Persona: `{rec.get('persona_id')}` | Archetype: `{rec.get('archetype')}` "
                f"| Factuality: `{rec.get('factuality_score', 'not_judged')}`",
                "",
                "```text",
                preview,
                "```",
                "",
            ]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spot_check.md").write_text("\n".join(md_lines), encoding="utf-8")
    return selected


def run_filter_and_pairs(
    *,
    raw_dir: Path,
    personas_path: Path,
    jds_path: Path,
    out_dir: Path,
    eval_set_dir: Path = DEFAULT_EVAL_SET_DIR,
    lt_mode: LTMode = "off",
    max_lt_errors_per_100w: float = 1.0,
    fact_judge: Literal["off", "local"] = "off",
    judge_model: str = "gemma4:e4b",
    min_factuality_score: int = 4,
    max_cosine: float = 0.85,
    max_surface_ratio: float = 0.30,
    val_ratio: float = 0.08,
    spot_check_size: int = 100,
    seed: int = 202607,
    judge_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Execute the full Week-8 multi-stage filter, dedup, ORPO balance & split pipeline."""
    personas_by_id = {
        p.profile_id: p
        for p in (
            CandidateProfile.model_validate_json(line)
            for line in personas_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    jds_by_id: dict[str, str] = {}
    if jds_path.exists():
        for line in jds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                jds_by_id[str(row["train_id"])] = str(row["jd_text"])

    sft_raw_path = raw_dir / "sft_raw.jsonl"
    pref_raw_path = raw_dir / "preference_raw.jsonl"
    raw_sft = (
        [
            json.loads(line)
            for line in sft_raw_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if sft_raw_path.exists()
        else []
    )
    raw_prefs = (
        [
            json.loads(line)
            for line in pref_raw_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if pref_raw_path.exists()
        else []
    )

    # Stage 1: Deterministic Gate + License + Optional LT
    stage1_kept: list[dict[str, Any]] = []
    stage1_dropped: list[dict[str, Any]] = []
    for rec in raw_sft:
        ok, reasons = verify_sft_record_deterministic(
            rec,
            personas_by_id=personas_by_id,
            lt_mode=lt_mode,
            max_lt_errors_per_100w=max_lt_errors_per_100w,
        )
        if ok:
            stage1_kept.append(rec)
        else:
            stage1_dropped.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "task": rec.get("task"),
                    "reasons": reasons,
                }
            )

    # Stage 2: Optional Cross-Family Factuality Judge (`gemma4:e4b`, €0 local)
    stage2_dropped: list[dict[str, Any]] = []
    if fact_judge == "local":
        client = judge_client or LLMClient(
            LLMConfig(
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                model=judge_model,
                timeout_s=120.0,
                enable_thinking=False,
            )
        )
        stage2_kept, stage2_dropped = run_cross_family_fact_filter(
            stage1_kept,
            personas_by_id=personas_by_id,
            jds_by_id=jds_by_id,
            judge_client=client,
            cache_path=out_dir / "fact_judge_cache.jsonl",
            min_factuality_score=min_factuality_score,
        )
    else:
        stage2_kept = stage1_kept

    # Stage 3: Offline TF-IDF Cosine Deduplication (< 0.85)
    dedup_kept, dedup_dropped = deduplicate_by_cosine(stage2_kept, max_cosine=max_cosine)

    # Stage 4: Mandatory 0% Frozen Eval Leakage Gate
    leak_report = check_no_eval_leakage(dedup_kept, eval_set_dir=eval_set_dir)

    # Stage 5: Balanced ORPO Preference Pairs (<=30% surface, >=70% substantive)
    orpo_pairs, orpo_stats = build_balanced_orpo_pairs(
        raw_prefs,
        personas_by_id=personas_by_id,
        max_surface_ratio=max_surface_ratio,
        seed=seed,
    )

    # Stage 6: Persona-Grouped Train/Val Split + Spot-Check Export
    train_rows, val_rows = split_train_val_by_persona(dedup_kept, val_ratio=val_ratio, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_rows, out_dir / "sft_train.jsonl")
    save_jsonl(val_rows, out_dir / "sft_val.jsonl")
    save_jsonl(orpo_pairs, out_dir / "orpo_pairs.jsonl")
    save_jsonl(
        [*stage1_dropped, *stage2_dropped, *dedup_dropped],
        out_dir / "filtered_out.jsonl",
    )
    spot_rows = export_spot_check_packet(
        dedup_kept,
        out_dir=out_dir,
        sample_size=spot_check_size,
        seed=seed,
    )

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "lt_mode": lt_mode,
            "max_lt_errors_per_100w": max_lt_errors_per_100w,
            "fact_judge": fact_judge,
            "judge_model": judge_model if fact_judge == "local" else None,
            "min_factuality_score": min_factuality_score,
            "max_cosine": max_cosine,
            "max_surface_ratio": max_surface_ratio,
            "val_ratio": val_ratio,
        },
        "funnel": {
            "raw_sft_in": len(raw_sft),
            "after_deterministic_gate": len(stage1_kept),
            "dropped_deterministic_gate": len(stage1_dropped),
            "after_fact_judge": len(stage2_kept),
            "dropped_fact_judge": len(stage2_dropped),
            "after_cosine_dedup": len(dedup_kept),
            "dropped_cosine_dedup": len(dedup_dropped),
            "sft_train_rows": len(train_rows),
            "sft_val_rows": len(val_rows),
            "spot_check_rows": len(spot_rows),
        },
        "distributions": {
            "by_task": dict(Counter(r.get("task") for r in dedup_kept)),
            "by_teacher": dict(Counter(r.get("teacher") for r in dedup_kept)),
            "by_language": dict(Counter(r.get("language", "n/a") for r in dedup_kept)),
            "by_archetype": dict(Counter(r.get("archetype", "n/a") for r in dedup_kept)),
        },
        "orpo": orpo_stats,
        "anti_leakage": leak_report,
    }
    (out_dir / "filter_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter multi-teacher synthesis outputs, dedup, balance ORPO pairs & split."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/synth/pilot_run"))
    parser.add_argument("--personas", type=Path, default=Path("data/synth/personas_300.jsonl"))
    parser.add_argument("--jds", type=Path, default=Path("data/synth/synth_jds_600.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synth/curated_run"))
    parser.add_argument("--lt-mode", choices=["off", "local", "public"], default="off")
    parser.add_argument("--max-lt-errors", type=float, default=1.0)
    parser.add_argument("--fact-judge", choices=["off", "local"], default="off")
    parser.add_argument("--judge-model", type=str, default="gemma4:e4b")
    parser.add_argument("--min-factuality", type=int, default=4)
    parser.add_argument("--max-cosine", type=float, default=0.85)
    parser.add_argument("--max-surface-ratio", type=float, default=0.30)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    parser.add_argument("--spot-check-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202607)
    args = parser.parse_args(argv)

    report = run_filter_and_pairs(
        raw_dir=args.raw_dir,
        personas_path=args.personas,
        jds_path=args.jds,
        out_dir=args.out_dir,
        lt_mode=args.lt_mode,
        max_lt_errors_per_100w=args.max_lt_errors,
        fact_judge=args.fact_judge,
        judge_model=args.judge_model,
        min_factuality_score=args.min_factuality,
        max_cosine=args.max_cosine,
        max_surface_ratio=args.max_surface_ratio,
        val_ratio=args.val_ratio,
        spot_check_size=args.spot_check_size,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
