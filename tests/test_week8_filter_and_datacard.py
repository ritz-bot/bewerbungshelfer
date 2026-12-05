"""Unit & integration tests for Week 8 filtering, ORPO balancing, dedup & DATA_CARD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bewerbung.llm.client import LLMResponse
from bewerbung.parsing.schemas import CandidateProfile
from data_pipeline.data_card import build_data_card_markdown
from data_pipeline.filter_and_pairs import (
    build_balanced_orpo_pairs,
    check_no_eval_leakage,
    deduplicate_by_cosine,
    run_filter_and_pairs,
    split_train_val_by_persona,
    verify_sft_record_deterministic,
)
from eval.judge import FactJudgment

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_first_persona() -> CandidateProfile:
    path = REPO_ROOT / "data/synth/personas_300.jsonl"
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    return CandidateProfile.model_validate_json(first_line)


def _clean_en_letter(persona: CandidateProfile) -> str:
    return (
        f"Your engineering role matches my verified foundation in {persona.skills[0]} and "
        f"{persona.skills[1]}, and I would like to support your engineering team in Germany.\n\n"
        f"During my graduate studies in {persona.education[0].field} at "
        f"{persona.education[0].institution}, I have focused on dependable software architecture, "
        "automated testing, and reproducible container builds. Across my coursework and personal "
        f"repositories, I regularly work with {persona.skills[0]}, {persona.skills[1]}, and "
        f"{persona.skills[2]}, emphasizing maintainable APIs, structured debugging, and clear "
        "code reviews rather than fragile prototypes. This practical habit lets me navigate "
        "unfamiliar services systematically and contribute reviewable pull requests early "
        "while preserving test reliability and clean operational documentation.\n\n"
        "Where your stack uses additional tooling beyond my current day-to-day workflow, my "
        "core systems foundation allows me to ramp up steadily through documentation and team "
        "feedback. I communicate clearly in English engineering teams, write concise design "
        "notes, and continue expanding my German alongside my weekly coursework schedule.\n\n"
        f"I am available starting {persona.earliest_start_date} with verified work authorization "
        "in Germany matching the weekly scope of this position, ensuring predictable sprint "
        "capacity, transparent communication, and reliable handoffs throughout the semester "
        "without administrative delays. My university timetable is structured to leave clear "
        "focus blocks each week for implementation, debugging, pair reviews, and technical "
        "documentation alongside my regular lectures and project seminars.\n\n"
        "I would welcome the opportunity to discuss my relevant engineering projects, "
        "testing workflow, and how I can contribute to your upcoming technical milestones "
        "in a personal or virtual interview with your engineering team at your convenience."
    )


def test_verify_sft_record_rejects_proprietary_teacher_and_ungrounded_writer() -> None:
    persona = _load_first_persona()
    personas_by_id = {persona.profile_id: persona}
    good_letter = _clean_en_letter(persona)

    good_rec = {
        "sample_id": "S_OK",
        "persona_id": persona.profile_id,
        "task": "writer",
        "teacher": "mistralai/mistral-large-2512",
        "language": "en",
        "tone": "english_formal",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "content": f"<plan>\n- Plan\n</plan>\n<letter>\n{good_letter}\n</letter>",
            },
        ],
    }
    ok, reasons = verify_sft_record_deterministic(good_rec, personas_by_id=personas_by_id)
    assert ok is True, f"Unexpected failure reasons: {reasons}"
    assert reasons == []

    # Proprietary teacher MUST fail
    bad_teacher = {**good_rec, "teacher": "openai/gpt-4o"}
    ok2, reasons2 = verify_sft_record_deterministic(bad_teacher, personas_by_id=personas_by_id)
    assert ok2 is False
    assert any("invalid_teacher" in r for r in reasons2)

    # Hallucinated COBOL skill MUST fail grounding
    bad_letter = good_letter + "\n\nI also have 4 years of production COBOL migration work."
    bad_ground = {
        **good_rec,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "content": f"<plan>\n- Plan\n</plan>\n<letter>\n{bad_letter}\n</letter>",
            },
        ],
    }
    ok3, reasons3 = verify_sft_record_deterministic(bad_ground, personas_by_id=personas_by_id)
    assert ok3 is False
    assert any("grounding_fail" in r for r in reasons3)


def test_deduplicate_by_cosine_drops_near_duplicates_and_keeps_best_quality() -> None:
    base = (
        "Built resilient Python FastAPI microservices backed by PostgreSQL and Docker with "
        "automated integration tests, structured monitoring, and clear OpenAPI specifications."
    )
    near_dup = base.replace("resilient", "reliable")
    distinct = (
        "Implemented embedded C++17 CAN-bus telemetry drivers on Linux microcontrollers with "
        "deterministic ring-buffer logging and hardware-in-the-loop regression checks."
    )
    rows = [
        {
            "sample_id": "A_repaired",
            "task": "writer",
            "repaired": True,
            "factuality_score": 4,
            "messages": [{"role": "assistant", "content": near_dup}],
        },
        {
            "sample_id": "A_best",
            "task": "writer",
            "repaired": False,
            "factuality_score": 5,
            "messages": [{"role": "assistant", "content": base}],
        },
        {
            "sample_id": "B_distinct",
            "task": "writer",
            "repaired": False,
            "factuality_score": 5,
            "messages": [{"role": "assistant", "content": distinct}],
        },
    ]
    kept, dropped = deduplicate_by_cosine(rows, max_cosine=0.85)
    kept_ids = {r["sample_id"] for r in kept}
    assert kept_ids == {"A_best", "B_distinct"}
    assert len(dropped) == 1
    assert dropped[0]["sample_id"] == "A_repaired"


def test_check_no_eval_leakage_blocks_frozen_eval_names_and_companies() -> None:
    clean_rows = [
        {
            "sample_id": "CLEAN_1",
            "persona_id": "P_TRAIN_001",
            "task": "writer",
            "messages": [
                {"role": "user", "content": "Candidate Duc Pham applying to GäuRoute GmbH"},
                {"role": "assistant", "content": "<plan>p</plan><letter>clean body</letter>"},
            ],
        }
    ]
    report = check_no_eval_leakage(clean_rows)
    assert report["eval_persona_id_leaks"] == 0
    assert report["eval_name_leaks"] == 0
    assert report["eval_company_leaks"] == 0

    leaked_name = [
        {
            "sample_id": "LEAK_1",
            "persona_id": "P_TRAIN_001",
            "task": "writer",
            "messages": [
                {"role": "user", "content": "Candidate Rohan Kulkarni applying to Test GmbH"},
                {"role": "assistant", "content": "body"},
            ],
        }
    ]
    with pytest.raises(AssertionError, match="leakage"):
        check_no_eval_leakage(leaked_name)

    leaked_company = [
        {
            "sample_id": "LEAK_2",
            "persona_id": "P_TRAIN_001",
            "task": "writer",
            "messages": [
                {"role": "user", "content": "Target company: PfalzData Systems GmbH"},
                {"role": "assistant", "content": "body"},
            ],
        }
    ]
    with pytest.raises(AssertionError, match="leakage"):
        check_no_eval_leakage(leaked_company)


def test_build_balanced_orpo_pairs_enforces_30pct_surface_cap() -> None:
    persona = _load_first_persona()
    personas_by_id = {persona.profile_id: persona}
    chosen_text = f"<plan>\n- Grounded\n</plan>\n<letter>\n{_clean_en_letter(persona)}\n</letter>"
    rejected_sub = "<plan>\n- Plan\n</plan>\n<letter>\nI used COBOL in production.\n</letter>"
    rejected_surf = "<plan>\n- Plan\n</plan>\n<letter>\nMit freundlichen Grüßen,\n</letter>"

    raw_pairs: list[dict[str, Any]] = []
    # 7 substantive pairs
    for i in range(7):
        raw_pairs.append(
            {
                "pair_id": f"sub_{i}",
                "train_id": f"JD_{i}",
                "persona_id": persona.profile_id,
                "language": "en",
                "tone": "english_formal",
                "rejection_codes": ["UNSUPPORTED_SKILL"],
                "prompt_messages": [{"role": "user", "content": f"prompt {i}"}],
                "chosen": chosen_text,
                "rejected": rejected_sub,
            }
        )
    # 10 surface pairs (would be 58.8% if uncapped!)
    for i in range(10):
        raw_pairs.append(
            {
                "pair_id": f"surf_{i}",
                "train_id": f"JD_S_{i}",
                "persona_id": persona.profile_id,
                "language": "en",
                "tone": "english_formal",
                "rejection_codes": ["CLOSING_COMMA_ERROR", "CLICHE_DETECTED"],
                "prompt_messages": [{"role": "user", "content": f"surf {i}"}],
                "chosen": chosen_text,
                "rejected": rejected_surf,
            }
        )

    balanced, stats = build_balanced_orpo_pairs(
        raw_pairs, personas_by_id=personas_by_id, max_surface_ratio=0.30
    )
    assert stats["valid_substantive"] == 7
    assert stats["final_orpo_pairs"] == 10
    assert stats["surface_ratio"] <= 0.30
    assert stats["substantive_ratio"] >= 0.70
    assert all("prompt" in p and "chosen" in p and "rejected" in p for p in balanced)


def test_split_train_val_by_persona_has_zero_cross_split_persona_leakage() -> None:
    rows = [
        {"sample_id": f"S_{i}_{t}", "persona_id": f"P_{i:02d}", "task": t}
        for i in range(25)
        for t in ("triage", "writer", "critique")
    ]
    train_rows, val_rows = split_train_val_by_persona(rows, val_ratio=0.12, seed=42)
    train_pids = {r["persona_id"] for r in train_rows}
    val_pids = {r["persona_id"] for r in val_rows}
    assert len(train_pids) > 0 and len(val_pids) > 0
    assert train_pids.isdisjoint(val_pids)
    assert len(train_rows) + len(val_rows) == len(rows)


def test_run_filter_and_pairs_with_mock_cross_family_judge_and_cache(tmp_path: Path) -> None:
    persona = _load_first_persona()
    good_letter = _clean_en_letter(persona)
    alt_letter = good_letter.replace("upcoming technical milestones", "next engineering goals")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Two distinct persona writer rows: one grounded (kept), one judge-rejected (dropped)
    personas_lines = (REPO_ROOT / "data/synth/personas_300.jsonl").read_text(encoding="utf-8")
    p2 = CandidateProfile.model_validate_json(personas_lines.splitlines()[1])
    p2_letter = _clean_en_letter(p2)

    sft_rows = [
        {
            "sample_id": "JD_TRAIN_001__writer",
            "train_id": "JD_TRAIN_001",
            "persona_id": persona.profile_id,
            "task": "writer",
            "archetype": "mittelstand",
            "teacher": "mistralai/mistral-large-2512",
            "language": "en",
            "tone": "english_formal",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {
                    "role": "assistant",
                    "content": f"<plan>\n- P1\n</plan>\n<letter>\n{good_letter}\n</letter>",
                },
            ],
        },
        {
            "sample_id": "JD_TRAIN_002__writer",
            "train_id": "JD_TRAIN_002",
            "persona_id": p2.profile_id,
            "task": "writer",
            "archetype": "startup",
            "teacher": "deepseek/deepseek-v3.2",
            "language": "en",
            "tone": "english_formal",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u2"},
                {
                    "role": "assistant",
                    "content": f"<plan>\n- P2\n</plan>\n<letter>\n{p2_letter}\n</letter>",
                },
            ],
        },
    ]
    (raw_dir / "sft_raw.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8"
    )
    (raw_dir / "preference_raw.jsonl").write_text(
        json.dumps(
            {
                "pair_id": "P_1",
                "train_id": "JD_TRAIN_001",
                "persona_id": persona.profile_id,
                "language": "en",
                "tone": "english_formal",
                "rejection_codes": ["UNSUPPORTED_SKILL"],
                "prompt_messages": [{"role": "user", "content": "u1"}],
                "chosen": f"<plan>\n- P1\n</plan>\n<letter>\n{alt_letter}\n</letter>",
                "rejected": "<plan>\n- P1\n</plan>\n<letter>\nCOBOL expert\n</letter>",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _FakeJudge:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], schema: Any, **_: Any) -> Any:
            self.calls += 1
            is_first = persona.full_name in messages[1]["content"]
            verdict = (
                FactJudgment(grounded=True, factuality_score=5, rationale="Clean")
                if is_first
                else FactJudgment(
                    grounded=False,
                    attribution_errors=["Merged two projects"],
                    factuality_score=2,
                    rationale="Attribution error",
                )
            )
            resp = LLMResponse(
                content=verdict.model_dump_json(),
                raw_content=verdict.model_dump_json(),
                thinking=None,
                model="gemma4:e4b",
                prompt_tokens=500,
                completion_tokens=100,
                latency_s=0.1,
            )
            return verdict, resp, True

    judge = _FakeJudge()
    out_dir = tmp_path / "curated"
    report = run_filter_and_pairs(
        raw_dir=raw_dir,
        personas_path=REPO_ROOT / "data/synth/personas_300.jsonl",
        jds_path=REPO_ROOT / "data/synth/synth_jds_600.jsonl",
        out_dir=out_dir,
        fact_judge="local",
        judge_client=judge,  # type: ignore[arg-type]
        spot_check_size=10,
    )
    assert judge.calls == 2
    assert report["funnel"]["after_deterministic_gate"] == 2
    assert report["funnel"]["after_fact_judge"] == 1
    assert report["funnel"]["dropped_fact_judge"] == 1
    assert report["orpo"]["final_orpo_pairs"] == 1
    assert (out_dir / "spot_check.md").exists()
    assert (out_dir / "filter_report.json").exists()

    # Re-run MUST hit fact_judge_cache.jsonl with 0 extra judge LLM calls
    run_filter_and_pairs(
        raw_dir=raw_dir,
        personas_path=REPO_ROOT / "data/synth/personas_300.jsonl",
        jds_path=REPO_ROOT / "data/synth/synth_jds_600.jsonl",
        out_dir=out_dir,
        fact_judge="local",
        judge_client=judge,  # type: ignore[arg-type]
    )
    assert judge.calls == 2


def test_data_card_markdown_contains_mandatory_sections_and_attribution() -> None:
    md = build_data_card_markdown()
    assert "license: cc-by-4.0" in md
    assert "Arbeitnow.com" in md
    assert "§ 44b" in md
    assert "mistralai/mistral-large-2512" in md
    assert "qwen/qwen3.5-122b-a10b" in md
    assert "deepseek/deepseek-v3.2" in md
    assert "300" in md
    assert "600" in md
    assert (REPO_ROOT / "DATA_CARD.md").exists()


def test_judge_clean_items_strips_non_error_meta_statements() -> None:
    from eval.judge import _clean_judge_items

    raw_items = [
        "No direct attribution errors found in the letter.",
        "Profile does not mention the target company JuraSense GmbH.",
        "Claimed 5 years of production Rust experience not present in profile.",
        "   ",
    ]
    cleaned = _clean_judge_items(raw_items)
    assert cleaned == ["Claimed 5 years of production Rust experience not present in profile."]


def test_entity_grounding_allows_honest_gap_framing_phrases() -> None:
    from bewerbung.checks.entity_grounding import check_entity_grounding

    persona = _load_first_persona()
    # Pick a known tech term absent from persona skills to test honest gap framing
    absent_skill = "Kotlin" if "Kotlin" not in persona.skills else "COBOL"
    en_draft = (
        f"While {absent_skill} is listed as a plus, my software engineering background "
        "provides a solid foundation for quickly learning it."
    )
    res_en = check_entity_grounding(en_draft, persona)
    assert res_en.passed is True, f"EN honest gap wrongly flagged: {res_en.issues}"

    de_draft = (
        f"{absent_skill} habe ich im Produktivbetrieb noch nicht eingesetzt, "
        "arbeite mich aber strukturiert darin ein."
    )
    res_de = check_entity_grounding(de_draft, persona)
    assert res_de.passed is True, f"DE honest gap wrongly flagged: {res_de.issues}"
