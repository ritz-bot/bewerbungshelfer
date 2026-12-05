"""Cross-family LLM Fact-Grounding Judge & Order-Randomized Pairwise A/B Rubric Judge.

Defaults to local `gemma4:e4b` (cross-family relative to Qwen3.5, 100% JSON first-try in
Week-0 bake-off, €0 cost) and supports any OpenAI-compatible external judge endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.schemas import CandidateProfile
from eval.auto_metrics import EVAL_SET_DIR, load_eval_personas


class FactJudgment(BaseModel):
    grounded: bool = Field(
        ...,
        description="True ONLY if zero invented facts and zero cross-project attribution errors.",
    )
    invented_claims: list[str] = Field(default_factory=list)
    attribution_errors: list[str] = Field(
        default_factory=list,
        description="e.g. merging two separate CV projects into one, wrong employer for a metric",
    )
    factuality_score: int = Field(..., ge=1, le=5)
    rationale: str = ""


class RubricScores(BaseModel):
    factuality: int = Field(..., ge=1, le=5)
    specificity: int = Field(..., ge=1, le=5)
    register_and_norms: int = Field(..., ge=1, le=5)
    sprachrichtigkeit: int = Field(..., ge=1, le=5)
    hiring_readiness: int = Field(..., ge=1, le=5)

    @property
    def mean(self) -> float:
        vals = (
            self.factuality,
            self.specificity,
            self.register_and_norms,
            self.sprachrichtigkeit,
            self.hiring_readiness,
        )
        return round(sum(vals) / len(vals), 3)


class PairwiseRawVerdict(BaseModel):
    winner: Literal["FIRST", "SECOND", "TIE"]
    first_scores: RubricScores
    second_scores: RubricScores
    rationale: str = ""


class PairwiseResult(BaseModel):
    eval_id: str
    system_a: str
    system_b: str
    winner: Literal["A", "B", "TIE"]
    position_consistent: bool
    scores_a: dict[str, float]
    scores_b: dict[str, float]
    rationale: str = ""


_FACT_SYSTEM_PROMPT = (
    "You are a strict cross-family factual auditor for German & English tech cover letters. "
    "Return ONLY valid JSON matching the FactJudgment schema."
)


_NON_ERROR_ENTRY_RE = re.compile(
    r"(?:\bno\s+(?:direct\s+|clear\s+|significant\s+)?(?:attribution\s+|factual\s+)?error|"
    r"no\s+clear\s+merging|"
    r"profile\s+does\s+not\s+(?:contain|mention|list|specify)[^.\n]{0,60}"
    r"(?:company|target|job\s+title|application\s+context))",
    flags=re.IGNORECASE,
)


def _clean_judge_items(items: list[str]) -> list[str]:
    return [s.strip() for s in items if s.strip() and not _NON_ERROR_ENTRY_RE.search(s)]


def judge_fact_grounding(
    *,
    letter_text: str,
    profile: CandidateProfile,
    jd_text: str,
    judge_client: LLMClient,
) -> FactJudgment:
    """Audit a generated cover letter for invented claims AND cross-project attribution errors."""
    schema_json = json.dumps(FactJudgment.model_json_schema(), ensure_ascii=False)
    prompt = (
        "Compare EVERY candidate factual claim in the Cover Letter against the Verified "
        "Candidate Profile.\n"
        "RULES:\n"
        "1. Flag `invented_claims` ONLY if the letter invents a false candidate skill, tool, "
        "metric, employer, degree, certification, wrong start/graduation date, or inflated CEFR "
        "level contradicting or absent from the profile.\n"
        "2. Flag `attribution_errors` ONLY if the letter factually attributes a metric or tool "
        "to the WRONG employer/project (e.g. assigning a project's metric to a job), or states "
        "contradictory permit rules (e.g. citing 20 h/week for a full-time 40 h/week voluntary "
        "internship).\n"
        "3. DO NOT flag:\n"
        "   - Mentioning the target company, target role, city, or focus from the Job Posting "
        "(applying to that job is expected, NOT an invented candidate fact!).\n"
        "   - Describing two distinct experiences/projects in adjacent sentences when each "
        "metric/tool is correctly tied to its own role or project.\n"
        "   - Honest gap acknowledgments (e.g. 'no production Kubernetes yet; eager to learn') "
        "or normal rephrasing of profile facts (e.g. 'English C1' -> 'fluent English (C1)').\n"
        "   - Standard German statutory work-permit rules (§ 16b 140/280 days, 20 h/week, "
        "Pflichtpraktikum/HiWi exemption; § 20 18-month permit / EU Blue Card transition).\n"
        "4. Leave `invented_claims` and `attribution_errors` strictly as `[]` when no genuine "
        "error exists (NEVER write 'No errors found' inside the list!). Set `grounded` to true "
        "whenever both lists are empty.\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Verified Candidate Profile:\n{profile.model_dump_json(indent=2)}\n\n"
        f"Job Posting (valid target context for the application):\n{jd_text[:2500]}\n\n"
        f"Cover Letter to Audit:\n{letter_text}"
    )
    verdict, _, _ = judge_client.complete_json(
        [
            {"role": "system", "content": _FACT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        FactJudgment,
        temperature=0.0,
        max_tokens=900,
        retries=1,
    )
    verdict.invented_claims = _clean_judge_items(verdict.invented_claims)
    verdict.attribution_errors = _clean_judge_items(verdict.attribution_errors)
    # Enforce mathematical consistency between grounded boolean and non-empty error lists.
    if verdict.invented_claims or verdict.attribution_errors:
        verdict.grounded = False
    elif not verdict.grounded and verdict.factuality_score >= 4:
        verdict.grounded = True
    return verdict


def _run_pairwise_once(
    *,
    first_letter: str,
    second_letter: str,
    profile: CandidateProfile,
    jd_text: str,
    judge_client: LLMClient,
) -> PairwiseRawVerdict:
    schema_json = json.dumps(PairwiseRawVerdict.model_json_schema(), ensure_ascii=False)
    prompt = (
        "Compare two German/English tech cover letters (FIRST vs SECOND) written for the same "
        "candidate and job posting. Score each from 1 (poor) to 5 (excellent) on:\n"
        "- factuality: strict adherence to the Verified Candidate Profile (penalize inventions)\n"
        "- specificity: tailored to the company/role with concrete evidence\n"
        "- register_and_norms: German understatement, matching Du/Sie or EN, zero clichés\n"
        "- sprachrichtigkeit: natural, error-free German (or German-style English)\n"
        "- hiring_readiness: overall invite-worthiness for a German tech hiring manager\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Verified Candidate Profile:\n{profile.model_dump_json(indent=2)}\n\n"
        f"Job Posting:\n{jd_text[:2200]}\n\n"
        f"=== FIRST LETTER ===\n{first_letter}\n\n"
        f"=== SECOND LETTER ===\n{second_letter}"
    )
    verdict, _, _ = judge_client.complete_json(
        [
            {
                "role": "system",
                "content": (
                    "You are an impartial German tech hiring-manager evaluator. "
                    "Ignore presentation order. Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        PairwiseRawVerdict,
        temperature=0.0,
        max_tokens=900,
        retries=1,
    )
    return verdict


def _map_winner(
    raw: Literal["FIRST", "SECOND", "TIE"], *, swapped: bool
) -> Literal["A", "B", "TIE"]:
    if raw == "TIE":
        return "TIE"
    if not swapped:
        return "A" if raw == "FIRST" else "B"
    return "B" if raw == "FIRST" else "A"


def judge_pairwise_ab(
    *,
    eval_id: str,
    system_a: str,
    letter_a: str,
    system_b: str,
    letter_b: str,
    profile: CandidateProfile,
    jd_text: str,
    judge_client: LLMClient,
    double_swap: bool = True,
) -> PairwiseResult:
    """Order-debiased pairwise A/B evaluation (supports double-swap bias detection)."""
    dims = (
        "factuality",
        "specificity",
        "register_and_norms",
        "sprachrichtigkeit",
        "hiring_readiness",
    )

    if double_swap:
        v1 = _run_pairwise_once(
            first_letter=letter_a,
            second_letter=letter_b,
            profile=profile,
            jd_text=jd_text,
            judge_client=judge_client,
        )
        v2 = _run_pairwise_once(
            first_letter=letter_b,
            second_letter=letter_a,
            profile=profile,
            jd_text=jd_text,
            judge_client=judge_client,
        )
        w1 = _map_winner(v1.winner, swapped=False)
        w2 = _map_winner(v2.winner, swapped=True)
        consistent = w1 == w2
        final_winner: Literal["A", "B", "TIE"] = w1 if consistent else "TIE"

        scores_a = {
            d: round((getattr(v1.first_scores, d) + getattr(v2.second_scores, d)) / 2.0, 2)
            for d in dims
        }
        scores_b = {
            d: round((getattr(v1.second_scores, d) + getattr(v2.first_scores, d)) / 2.0, 2)
            for d in dims
        }
        rationale = f"[A-first={w1}] {v1.rationale} | [B-first={w2}] {v2.rationale}"
        return PairwiseResult(
            eval_id=eval_id,
            system_a=system_a,
            system_b=system_b,
            winner=final_winner,
            position_consistent=consistent,
            scores_a=scores_a,
            scores_b=scores_b,
            rationale=rationale,
        )

    # Single order-randomized pass using deterministic hash of eval_id
    swapped = (int(hashlib.sha256(eval_id.encode()).hexdigest()[:8], 16) % 2) == 1
    first_l, second_l = (letter_b, letter_a) if swapped else (letter_a, letter_b)
    v = _run_pairwise_once(
        first_letter=first_l,
        second_letter=second_l,
        profile=profile,
        jd_text=jd_text,
        judge_client=judge_client,
    )
    a_sc, b_sc = (v.second_scores, v.first_scores) if swapped else (v.first_scores, v.second_scores)
    return PairwiseResult(
        eval_id=eval_id,
        system_a=system_a,
        system_b=system_b,
        winner=_map_winner(v.winner, swapped=swapped),
        position_consistent=True,
        scores_a={d: float(getattr(a_sc, d)) for d in dims},
        scores_b={d: float(getattr(b_sc, d)) for d in dims},
        rationale=v.rationale,
    )


def audit_outputs_file(
    *,
    outputs_path: Path,
    out_path: Path,
    judge_client: LLMClient,
    eval_dir: Path = EVAL_SET_DIR,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the cross-family fact judge over a system's `*_outputs.jsonl` file."""
    personas = load_eval_personas(eval_dir)
    jds_by_id = {
        json.loads(line)["eval_id"]: json.loads(line)
        for line in (eval_dir / "jds_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = [
        json.loads(line)
        for line in outputs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]

    judgments: list[dict[str, Any]] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows, start=1):
            eid = row["eval_id"]
            letter = row.get("letter_text", "").strip()
            if not letter:
                verdict = FactJudgment(
                    grounded=False,
                    invented_claims=["EMPTY_OUTPUT"],
                    factuality_score=1,
                    rationale="Empty generation output.",
                )
            else:
                verdict = judge_fact_grounding(
                    letter_text=letter,
                    profile=personas[row["persona_id"]],
                    jd_text=jds_by_id[eid]["jd_text"],
                    judge_client=judge_client,
                )
            entry = {
                "eval_id": eid,
                "system_id": row["system_id"],
                "judge_model": judge_client.config.model,
                **verdict.model_dump(),
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            judgments.append(entry)
            print(
                f"[judge {idx}/{len(rows)}] {row['system_id']}/{eid}: "
                f"grounded={verdict.grounded} score={verdict.factuality_score}/5 "
                f"inv={len(verdict.invented_claims)} attr={len(verdict.attribution_errors)}",
                flush=True,
            )

    n = len(judgments)
    return {
        "outputs_path": str(outputs_path),
        "judge_model": judge_client.config.model,
        "count": n,
        "grounded_rate": round(sum(j["grounded"] for j in judgments) / n, 4) if n else 0.0,
        "avg_factuality_score": (
            round(sum(j["factuality_score"] for j in judgments) / n, 2) if n else 0.0
        ),
        "total_invented_claims": sum(len(j["invented_claims"]) for j in judgments),
        "total_attribution_errors": sum(len(j["attribution_errors"]) for j in judgments),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-family Fact & Pairwise A/B Judge")
    parser.add_argument("--outputs", type=Path, required=True, help="System *_outputs.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output judgments JSONL path")
    parser.add_argument("--judge-model", default="gemma4:e4b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_SET_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    client = LLMClient(
        LLMConfig(base_url=args.base_url, api_key=args.api_key, model=args.judge_model)
    )
    summary = audit_outputs_file(
        outputs_path=args.outputs,
        out_path=args.out,
        judge_client=client,
        eval_dir=args.eval_dir,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
