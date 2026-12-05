"""Unit tests for Week-5 automated eval harness, cross-family judge, and calibration metrics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from bewerbung.llm.client import LLMClient, LLMConfig
from eval.auto_metrics import (
    evaluate_flawed_30_linter,
    evaluate_traps_deterministic,
    load_eval_jds,
    load_eval_personas,
    run_eval_system,
)
from eval.calibrate import (
    build_blinded_human_packet,
    calibrate_judge_vs_humans,
    cohens_kappa,
    spearman_rho,
)
from eval.judge import judge_fact_grounding, judge_pairwise_ab


class _ScriptedClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        del kwargs
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._responses.pop(0)))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=80),
        )


def test_deterministic_traps_30_and_flawed_30_metrics() -> None:
    traps = evaluate_traps_deterministic()
    assert traps["traps_total"] == 30
    assert traps["blocker_precision"] == 1.0
    assert traps["blocker_recall"] == 1.0
    assert traps["lang_accuracy"] == 1.0
    assert traps["tone_accuracy"] == 1.0
    assert traps["photo_accuracy"] == 1.0

    flawed = evaluate_flawed_30_linter()
    assert flawed["rows_total"] == 30
    assert flawed["recall"] == 1.0
    assert flawed["precision"] >= 0.95
    assert flawed["clean_controls_passed"] == "3/3"


def test_load_eval_jds_stratified_subset_and_resumable_checkpointing(tmp_path: Path) -> None:
    jds = load_eval_jds(limit=12)
    assert len(jds) == 12
    langs = {r["expected"]["language"] for r in jds}
    roles = {r["expected"]["role_type"] for r in jds}
    assert langs == {"de", "en"}
    assert len(roles) >= 5

    personas = load_eval_personas()
    two_jds = jds[:2]
    fake = _ScriptedClient(["Short zero-shot letter 1.", "Short zero-shot letter 2."])
    client = LLMClient(LLMConfig(model="qwen3.5:9b"), client=fake)  # type: ignore[arg-type]

    summary1, recs1 = run_eval_system(
        system_id="zeroshot_test",
        mode="zeroshot",
        llm_client=client,
        jds=two_jds,
        personas=personas,
        out_dir=tmp_path,
    )
    assert summary1.jds_evaluated == 2
    assert len(recs1) == 2
    assert fake.calls == 2

    # Second run MUST resume from checkpoint with 0 new LLM calls!
    summary2, recs2 = run_eval_system(
        system_id="zeroshot_test",
        mode="zeroshot",
        llm_client=client,
        jds=two_jds,
        personas=personas,
        out_dir=tmp_path,
    )
    assert summary2.jds_evaluated == 2
    assert len(recs2) == 2
    assert fake.calls == 2


def test_cross_family_fact_judge_and_double_swap_pairwise_bias_detection() -> None:
    personas = load_eval_personas()
    profile = personas["P_EVAL_01"]

    # Fact judge enforces grounded=False when attribution_errors is non-empty
    fact_json = json.dumps(
        {
            "grounded": True,
            "invented_claims": [],
            "attribution_errors": ["Merged capstone and Fargate agent projects into one."],
            "factuality_score": 3,
            "rationale": "Cross-project blending detected.",
        }
    )
    fake_fact = _ScriptedClient([fact_json])
    verdict = judge_fact_grounding(
        letter_text="Sample letter text",
        profile=profile,
        jd_text="Sample JD",
        judge_client=LLMClient(LLMConfig(model="gemma4:e4b"), client=fake_fact),  # type: ignore[arg-type]
    )
    assert verdict.grounded is False
    assert len(verdict.attribution_errors) == 1

    # Position-biased judge always picks FIRST -> double-swap detects inconsistency & returns TIE
    first_wins = json.dumps(
        {
            "winner": "FIRST",
            "first_scores": {
                "factuality": 5,
                "specificity": 4,
                "register_and_norms": 4,
                "sprachrichtigkeit": 4,
                "hiring_readiness": 4,
            },
            "second_scores": {
                "factuality": 3,
                "specificity": 3,
                "register_and_norms": 3,
                "sprachrichtigkeit": 3,
                "hiring_readiness": 3,
            },
            "rationale": "Preferred first.",
        }
    )
    fake_biased = _ScriptedClient([first_wins, first_wins])
    pw_biased = judge_pairwise_ab(
        eval_id="JD_EVAL_001",
        system_a="pipeline_9b",
        letter_a="Letter A",
        system_b="zeroshot_9b",
        letter_b="Letter B",
        profile=profile,
        jd_text="JD",
        judge_client=LLMClient(LLMConfig(model="gemma4:e4b"), client=fake_biased),  # type: ignore[arg-type]
        double_swap=True,
    )
    assert pw_biased.position_consistent is False
    assert pw_biased.winner == "TIE"

    # Consistent judge picks A regardless of order (FIRST on pass 1, SECOND on swapped pass 2)
    second_wins = json.dumps(
        {
            "winner": "SECOND",
            "first_scores": {
                "factuality": 3,
                "specificity": 3,
                "register_and_norms": 3,
                "sprachrichtigkeit": 3,
                "hiring_readiness": 3,
            },
            "second_scores": {
                "factuality": 5,
                "specificity": 5,
                "register_and_norms": 5,
                "sprachrichtigkeit": 4,
                "hiring_readiness": 5,
            },
            "rationale": "Preferred second (still A).",
        }
    )
    fake_consistent = _ScriptedClient([first_wins, second_wins])
    pw_ok = judge_pairwise_ab(
        eval_id="JD_EVAL_001",
        system_a="pipeline_9b",
        letter_a="Letter A",
        system_b="zeroshot_9b",
        letter_b="Letter B",
        profile=profile,
        jd_text="JD",
        judge_client=LLMClient(LLMConfig(model="gemma4:e4b"), client=fake_consistent),  # type: ignore[arg-type]
        double_swap=True,
    )
    assert pw_ok.position_consistent is True
    assert pw_ok.winner == "A"
    assert pw_ok.scores_a["factuality"] == 5.0


def test_calibration_spearman_kappa_and_blinded_packet(tmp_path: Path) -> None:
    assert spearman_rho([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert spearman_rho([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0
    assert cohens_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], weighted=True) == 1.0

    # Calibration gate: factuality matches humans (trusted), specificity inverted (untrusted)
    human_rows = [
        {
            "item_id": f"B{i}",
            "rater_id": "r1",
            "ratings": {"factuality": i, "specificity": i},
        }
        for i in range(1, 6)
    ] + [
        {
            "item_id": f"B{i}",
            "rater_id": "r2",
            "ratings": {"factuality": i, "specificity": i},
        }
        for i in range(1, 6)
    ]
    judge_rows = [
        {"item_id": f"B{i}", "ratings": {"factuality": i, "specificity": 6 - i}}
        for i in range(1, 6)
    ]
    cal = calibrate_judge_vs_humans(human_ratings=human_rows, judge_ratings=judge_rows)
    assert cal["dimensions"]["factuality"]["trusted_for_automated_eval"] is True
    assert cal["dimensions"]["factuality"]["human_inter_rater_kappa"] == 1.0
    assert cal["dimensions"]["specificity"]["trusted_for_automated_eval"] is False

    # Blinded packet hides system/model identifiers completely
    sys_a = tmp_path / "pipeline_9b_outputs.jsonl"
    sys_a.write_text(
        json.dumps(
            {
                "eval_id": "JD_EVAL_001",
                "persona_id": "P_EVAL_01",
                "language": "de",
                "role_type": "werkstudent",
                "system_id": "pipeline_9b",
                "model": "qwen3.5:9b",
                "letter_text": "Sample blinded cover letter text.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pkt_path = tmp_path / "packet.json"
    key_path = tmp_path / "key.json"
    count, _, _ = build_blinded_human_packet(
        system_output_files=[sys_a],
        out_packet=pkt_path,
        out_key=key_path,
    )
    assert count == 1
    pkt_raw = pkt_path.read_text(encoding="utf-8")
    assert "qwen3.5:9b" not in pkt_raw
    assert "pipeline_9b" not in pkt_raw
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    assert key_data["BLIND_001"]["system_id"] == "pipeline_9b"
