"""Blinded human-evaluation packet builder & LLM-Judge vs. Human calibration metrics.

Implements exact tie-aware Spearman rank correlation (rho) and unweighted/quadratic-weighted
Cohen's kappa in pure Python (zero scipy dependency). Marks judge rubric dimensions trustworthy
ONLY when kappa or rho >= 0.50 (per PLAN.md / ROADMAP.md Week-5 Calibration Gate).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.auto_metrics import EVAL_SET_DIR, load_eval_personas

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "factuality",
    "specificity",
    "register_and_norms",
    "sprachrichtigkeit",
    "hiring_readiness",
)


def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks handling ties identically to scipy.stats.rankdata."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient in [-1.0, 1.0]."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    var_x = sum((a - mx) ** 2 for a in rx)
    var_y = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return 0.0
    return round(cov / denom, 4)


def cohens_kappa(
    xs: list[int],
    ys: list[int],
    *,
    min_rating: int = 1,
    max_rating: int = 5,
    weighted: bool = True,
) -> float:
    """Compute Cohen's kappa (quadratic-weighted by default for 1–5 ordinal rubric scores)."""
    if len(xs) != len(ys) or not xs:
        return 0.0
    n = len(xs)
    k = max_rating - min_rating + 1
    if k <= 1:
        return 0.0

    # Confusion matrix O[i][j]
    observed = [[0.0] * k for _ in range(k)]
    hist_x = [0.0] * k
    hist_y = [0.0] * k
    for x, y in zip(xs, ys, strict=True):
        ix = max(0, min(k - 1, int(round(x)) - min_rating))
        iy = max(0, min(k - 1, int(round(y)) - min_rating))
        observed[ix][iy] += 1.0
        hist_x[ix] += 1.0
        hist_y[iy] += 1.0

    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            if weighted:
                w = ((i - j) ** 2) / ((k - 1) ** 2)
            else:
                w = 0.0 if i == j else 1.0
            o_ij = observed[i][j] / n
            e_ij = (hist_x[i] / n) * (hist_y[j] / n)
            num += w * o_ij
            den += w * e_ij

    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return round(1.0 - (num / den), 4)


def build_blinded_human_packet(
    *,
    system_output_files: list[Path],
    out_packet: Path,
    out_key: Path,
    eval_dir: Path = EVAL_SET_DIR,
    seed: int = 42,
    max_per_system: int = 15,
) -> tuple[int, Path, Path]:
    """Create a shuffled, model-blinded packet for native/C1+ human raters + separate key."""
    personas = load_eval_personas(eval_dir)
    jds_by_id = {
        json.loads(line)["eval_id"]: json.loads(line)
        for line in (eval_dir / "jds_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    pool: list[dict[str, Any]] = []
    for path in system_output_files:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in rows[:max_per_system]:
            if not row.get("letter_text"):
                continue
            pool.append(row)

    rng = random.Random(seed)
    rng.shuffle(pool)

    packet_items: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(pool, start=1):
        blind_id = f"BLIND_{idx:03d}"
        eid = row["eval_id"]
        profile = personas[row["persona_id"]]
        jd = jds_by_id[eid]
        packet_items.append(
            {
                "blind_id": blind_id,
                "language": row["language"],
                "role_type": row["role_type"],
                "candidate_summary": {
                    "name": profile.full_name,
                    "city": profile.city,
                    "german_level": profile.german_level,
                    "english_level": profile.english_level,
                    "permit_type": profile.permit_type,
                    "skills": profile.skills,
                    "education": [e.model_dump() for e in profile.education],
                    "experience": [e.model_dump() for e in profile.experience],
                    "projects": [p.model_dump() for p in profile.projects],
                },
                "jd_text": jd["jd_text"],
                "letter_text": row["letter_text"],
                "ratings": {dim: None for dim in RUBRIC_DIMENSIONS},
                "notes": "",
            }
        )
        key_items[blind_id] = {
            "system_id": row["system_id"],
            "model": row["model"],
            "eval_id": eid,
            "persona_id": row["persona_id"],
        }

    out_packet.parent.mkdir(parents=True, exist_ok=True)
    out_packet.write_text(json.dumps(packet_items, indent=2, ensure_ascii=False), encoding="utf-8")
    out_key.write_text(json.dumps(key_items, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(packet_items), out_packet, out_key


def calibrate_judge_vs_humans(
    *,
    human_ratings: list[dict[str, Any]],
    judge_ratings: list[dict[str, Any]],
    trust_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare averaged human ratings against LLM judge ratings per rubric dimension.

    Each row in `human_ratings` / `judge_ratings` expects:
    `{"item_id": "...", "rater_id": "...", "ratings": {"factuality": 4, ...}}`
    """
    human_by_item: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    raters_by_dim: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in human_ratings:
        iid = str(row["item_id"])
        rid = str(row.get("rater_id", "rater_1"))
        for dim, val in (row.get("ratings") or {}).items():
            if val is not None:
                human_by_item[iid][dim].append(float(val))
                raters_by_dim[dim][rid][iid] = float(val)

    judge_by_item: dict[str, dict[str, float]] = {}
    for row in judge_ratings:
        iid = str(row["item_id"])
        judge_by_item[iid] = {
            dim: float(val)
            for dim, val in (row.get("ratings") or {}).items()
            if val is not None
        }

    per_dim: dict[str, Any] = {}
    for dim in RUBRIC_DIMENSIONS:
        h_vals: list[float] = []
        j_vals: list[float] = []
        for iid, dims_map in sorted(human_by_item.items()):
            if dim in dims_map and iid in judge_by_item and dim in judge_by_item[iid]:
                h_vals.append(sum(dims_map[dim]) / len(dims_map[dim]))
                j_vals.append(judge_by_item[iid][dim])

        rho = spearman_rho(h_vals, j_vals)
        kappa = cohens_kappa(
            [round(v) for v in h_vals],
            [round(v) for v in j_vals],
            weighted=True,
        )

        # Pairwise inter-rater human agreement on overlapping items
        rater_ids = sorted(raters_by_dim[dim].keys())
        pair_kappas: list[float] = []
        for i in range(len(rater_ids)):
            for j in range(i + 1, len(rater_ids)):
                r1 = raters_by_dim[dim][rater_ids[i]]
                r2 = raters_by_dim[dim][rater_ids[j]]
                shared = sorted(set(r1.keys()) & set(r2.keys()))
                if len(shared) >= 2:
                    pair_kappas.append(
                        cohens_kappa(
                            [round(r1[k]) for k in shared],
                            [round(r2[k]) for k in shared],
                            weighted=True,
                        )
                    )

        inter_rater_kappa = (
            round(sum(pair_kappas) / len(pair_kappas), 4) if pair_kappas else None
        )
        trusted = max(rho, kappa) >= trust_threshold and len(h_vals) >= 3
        per_dim[dim] = {
            "n_items": len(h_vals),
            "spearman_rho": rho,
            "weighted_kappa": kappa,
            "human_inter_rater_kappa": inter_rater_kappa,
            "trusted_for_automated_eval": trusted,
        }

    return {
        "trust_threshold": trust_threshold,
        "dimensions": per_dim,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Human eval packet & judge calibration tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkt = sub.add_parser("packet", help="Build blinded shuffled human rating packet")
    p_pkt.add_argument("--inputs", nargs="+", type=Path, required=True)
    p_pkt.add_argument("--out-packet", type=Path, required=True)
    p_pkt.add_argument("--out-key", type=Path, required=True)
    p_pkt.add_argument("--max-per-system", type=int, default=12)
    p_pkt.add_argument("--seed", type=int, default=42)

    p_cal = sub.add_parser("calibrate", help="Compute Spearman rho & Cohen's kappa vs humans")
    p_cal.add_argument("--human", type=Path, required=True)
    p_cal.add_argument("--judge", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "packet":
        count, pkt, key = build_blinded_human_packet(
            system_output_files=args.inputs,
            out_packet=args.out_packet,
            out_key=args.out_key,
            max_per_system=args.max_per_system,
            seed=args.seed,
        )
        print(f"Wrote {count} blinded items -> {pkt} (key: {key})")
        return 0

    human_rows = json.loads(args.human.read_text(encoding="utf-8"))
    judge_rows = json.loads(args.judge.read_text(encoding="utf-8"))
    res = calibrate_judge_vs_humans(human_ratings=human_rows, judge_ratings=judge_rows)
    out_text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(out_text, encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
