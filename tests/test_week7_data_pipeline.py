"""Unit & integrity tests for Week 7 synthetic data engine (`data_pipeline/`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bewerbung.llm.client import LLMResponse
from bewerbung.parsing.schemas import CandidateProfile, ContactPerson, ParsedJD
from data_pipeline.derive_and_purge import (
    deduplicate_raw_postings,
    extract_derived_record,
    run_derive_and_purge,
)
from data_pipeline.multi_teacher import (
    DEFAULT_OPENROUTER_TEACHERS,
    BudgetExceededError,
    CostTracker,
    run_multi_teacher_synthesis,
    select_teacher_for_item,
    validate_teacher_license,
)
from data_pipeline.personas import verify_zero_eval_leakage
from data_pipeline.synth_jds import verify_zero_jd_leakage

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_deduplicate_raw_postings_catches_exact_and_near_duplicates() -> None:
    base_desc = (
        "Wir suchen einen Werkstudenten im Bereich Python Backend und FastAPI mit PostgreSQL "
        "und Docker am Standort Berlin für 20 Stunden pro Woche im hybriden Entwicklungsteam "
        "zur Weiterentwicklung stabiler APIs und automatisierter Tests."
    )
    near_dup = base_desc.replace("Berlin", "München")
    distinct = (
        "Join our robotics research lab working on C++ embedded firmware, Rust drivers, "
        "and real-time LiDAR point-cloud segmentation on Linux hardware in Freiburg."
    )
    postings = [
        {"title": "Werkstudent Python", "company": "Alpha GmbH", "description": base_desc},
        # Exact (title, company) duplicate
        {"title": "  werkstudent python ", "company": "alpha gmbh", "description": distinct},
        # Near-duplicate body across different agency name
        {"title": "Python Student", "company": "Staffing Agency", "description": near_dup},
        # Distinct posting
        {"title": "Embedded Robotics Intern", "company": "Beta Lab", "description": distinct},
    ]
    kept, dropped = deduplicate_raw_postings(postings, jaccard_threshold=0.75)
    assert len(kept) == 2
    assert dropped == 2


def test_extract_derived_record_contains_zero_raw_text() -> None:
    raw = {
        "source": "bundesagentur",
        "url": "https://example.org/job/1",
        "title": "Werkstudent Machine Learning & Python (m/w/d)",
        "company": "BeispielWerk GmbH",
        "location": "80331 München (Hybrid)",
        "description": (
            "Ihre Aufgaben: Entwicklung von PyTorch und FastAPI Diensten mit Docker und SQL. "
            "Ihr Profil: Gute Deutschkenntnisse (B2). Bitte bewerben Sie sich ohne Foto."
        ),
    }
    derived = extract_derived_record(raw, record_id="DERIVED_0001")
    assert "description" not in derived
    assert "title" not in derived
    assert "company" not in derived
    assert derived["role_type"] == "werkstudent"
    assert derived["language"] == "de"
    assert derived["tone"] == "sie"
    assert derived["city"] == "Munich"
    assert derived["work_mode"] == "hybrid"
    assert derived["photo_explicitly_forbidden"] is True
    assert derived["required_german_level_hint"] == "B2"
    assert {"Python", "PyTorch", "FastAPI", "Docker", "SQL"}.issubset(
        set(derived["detected_tech_skills"])
    )


def test_run_derive_and_purge_always_cleans_raw_dir_even_on_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raw_dir = Path("data/raw/_test_purge_guarantee")
    out_path = tmp_path / "derived.jsonl"

    def fake_ba(**_: Any) -> list[dict[str, Any]]:
        return [
            {
                "source": "bundesagentur",
                "url": "https://example.org/1",
                "title": "Werkstudent Python",
                "company": "Test GmbH",
                "location": "Berlin",
                "description": "Python FastAPI Docker " * 30,
            }
        ]

    def boom_save(*_: Any, **__: Any) -> Path:
        raise RuntimeError("Simulated mid-pipeline crash after raw file write")

    monkeypatch.setattr("data_pipeline.derive_and_purge.collect_ba_jobs", fake_ba)
    monkeypatch.setattr("data_pipeline.derive_and_purge.collect_arbeitnow_jobs", lambda **_: [])
    monkeypatch.setattr(
        "data_pipeline.derive_and_purge.extract_derived_record",
        boom_save,
    )

    with pytest.raises(RuntimeError, match="Simulated mid-pipeline crash"):
        run_derive_and_purge(
            ba_limit=1,
            arbeitnow_limit=0,
            raw_dir=raw_dir,
            out_path=out_path,
        )

    # Raw directory MUST have been purged inside `finally:` per § 44b Abs. 2 S. 2 UrhG
    assert not raw_dir.exists() or list(raw_dir.rglob("*")) == []


def test_personas_300_artifact_schema_quotas_and_zero_leakage() -> None:
    path = REPO_ROOT / "data/synth/personas_300.jsonl"
    assert path.exists(), "Expected Week-7 artifact data/synth/personas_300.jsonl"
    profiles = [
        CandidateProfile.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(profiles) == 300
    assert len({p.full_name for p in profiles}) == 300

    # Verify exact stratified permit & CEFR quotas
    assert sum(1 for p in profiles if p.permit_type == "student_16b") == 195
    assert sum(1 for p in profiles if p.permit_type == "graduate_20") == 60
    assert sum(1 for p in profiles if p.permit_type == "eu_eea") == 30
    assert sum(1 for p in profiles if p.permit_type == "other") == 15
    assert sum(1 for p in profiles if p.german_level == "A1") == 45
    assert sum(1 for p in profiles if p.german_level == "A2") == 90
    assert sum(1 for p in profiles if p.german_level == "B1") == 75
    assert sum(1 for p in profiles if p.german_level == "B2") == 45
    assert sum(1 for p in profiles if p.german_level == "C1") == 30
    assert sum(1 for p in profiles if p.german_level == "native") == 15

    # Verify 0% eval/starter leakage
    leaks = verify_zero_eval_leakage(profiles)
    assert all(v == 0 for v in leaks.values())

    # Negative test: leaking an eval name MUST raise AssertionError
    polluted = [profiles[0].model_copy(update={"full_name": "Rohan Kulkarni"})]
    with pytest.raises(AssertionError, match="leakage"):
        verify_zero_eval_leakage(polluted)


def test_synth_jds_600_artifact_stratification_and_zero_leakage() -> None:
    path = REPO_ROOT / "data/synth/synth_jds_600.jsonl"
    assert path.exists(), "Expected Week-7 artifact data/synth/synth_jds_600.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 600
    assert len({r["expected"]["company"] for r in records}) == 600
    assert len({r["persona_id"] for r in records}) == 300
    assert sum(1 for r in records if r["expected"]["language"] == "de") == 390
    assert sum(1 for r in records if r["expected"]["language"] == "en") == 210

    report = verify_zero_jd_leakage(records, max_5gram_jaccard=0.25)
    assert report["company_leaks"] == 0
    assert report["max_5gram_jaccard_vs_eval"] < 0.25

    # Negative test: leaking a frozen eval company MUST raise AssertionError
    bad_rec = json.loads(json.dumps(records[0]))
    bad_rec["expected"]["company"] = "PfalzData Systems GmbH"
    with pytest.raises(AssertionError, match="leakage"):
        verify_zero_jd_leakage([bad_rec])


def test_teacher_license_guardrail_and_archetype_rotation() -> None:
    for t in DEFAULT_OPENROUTER_TEACHERS:
        spec = validate_teacher_license(t)
        assert spec.license_name in {"Apache-2.0", "MIT"}

    for forbidden in (
        "openai/gpt-4o",
        "anthropic/claude-3.7-sonnet",
        "google/gemini-2.5-pro",
        "openGPT-X/Teuken-7B-instruct-research-v0.4",
        "unknown/unverified-model",
    ):
        with pytest.raises(ValueError):
            validate_teacher_license(forbidden)

    teachers = list(DEFAULT_OPENROUTER_TEACHERS)
    rotated = {
        arch: select_teacher_for_item(teachers, item_index=0, archetype=arch)
        for arch in ("konzern", "mittelstand", "startup", "research")
    }
    assert len(set(rotated.values())) == 3


def test_cost_tracker_enforces_hard_budget_cap() -> None:
    spec = validate_teacher_license("mistralai/mistral-large-2512")
    tracker = CostTracker(max_cost_usd=0.01)
    tracker.check_before_call(spec, est_prompt_tokens=1000, est_completion_tokens=500)
    resp = LLMResponse(
        content="ok",
        raw_content="ok",
        thinking=None,
        model=spec.model_id,
        prompt_tokens=10_000,
        completion_tokens=4_000,
        latency_s=1.0,
    )
    tracker.record_response(spec, resp)
    assert tracker.total_cost_usd > 0.01
    with pytest.raises(BudgetExceededError):
        tracker.check_before_call(spec, est_prompt_tokens=1000, est_completion_tokens=500)

    restored = CostTracker.from_dict(tracker.to_dict(), max_cost_usd=0.05)
    assert restored.total_prompt_tokens == 10_000
    assert restored.calls_made == 1


def test_multi_teacher_gate_repair_orpo_capture_and_resume(tmp_path: Path) -> None:
    personas_path = REPO_ROOT / "data/synth/personas_300.jsonl"
    jds_path = REPO_ROOT / "data/synth/synth_jds_600.jsonl"

    # Build a deterministic clean passing English body (>220 words, 0 clichés, grounded)
    # and a flawed initial draft (triggers CLICHE_DETECTED + UNSUPPORTED_SKILL -> Call 3 repair)
    first_jd = json.loads(jds_path.read_text(encoding="utf-8").splitlines()[0])
    personas = {
        p.profile_id: p
        for p in (
            CandidateProfile.model_validate_json(line)
            for line in personas_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    persona = personas[first_jd["persona_id"]]
    is_de = first_jd["expected"]["language"] == "de"
    is_du = first_jd["expected"]["tone"] == "du"

    if is_de and is_du:
        flawed_body = (
            "hiermit bewerbe ich mich auf die ausgeschriebene Stelle. "
            "Ich bringe produktive Erfahrung mit COBOL und Kubernetes mit."
        )
        clean_body = (
            f"eure Ausschreibung bei {first_jd['expected']['company']} spricht mich gezielt an, "
            f"da ich meine Kenntnisse in {persona.skills[0]} und {persona.skills[1]} direkt in "
            "einem strukturierten Entwicklungsteam in Deutschland einbringen möchte.\n\n"
            f"Im Masterstudium an der {persona.education[0].institution} vertiefe ich meine "
            f"Grundlagen in {persona.education[0].field} und setze regelmäßig praktische "
            "Softwareprojekte mit reproduzierbaren Tests, klarer Dokumentation und strukturierter "
            "Versionskontrolle um. Besonders hilfreich ist dabei meine praktische Arbeit mit "
            f"{persona.skills[0]}, {persona.skills[1]} und {persona.skills[2]}, bei der ich "
            "Wert auf nachvollziehbare Architektur, saubere Schnittstellen und belastbare "
            "Qualitätssicherung lege. Durch die Kombination aus theoretischer Fundierung und "
            "eigener Implementierung arbeite ich mich schnell in bestehende Codebasen ein und "
            "liefere früh überprüfbare Beiträge im Teamalltag.\n\n"
            "Auch in angrenzende Werkzeuge, die noch nicht im Mittelpunkt meiner bisherigen "
            "Praxis standen, arbeite ich mich auf Basis meiner bisherigen Erfahrung systematisch "
            "ein. Im täglichen Austausch kommuniziere ich zuverlässig im internationalen Umfeld, "
            "nehme Rückmeldungen aus Code-Reviews konstruktiv auf und baue meine Sprachpraxis "
            "kontinuierlich weiter aus.\n\n"
            f"Ich stehe ab {persona.earliest_start_date} zuverlässig zur Verfügung und bringe "
            "eine klare, langfristige Motivation für die Zusammenarbeit in eurem Team mit. "
            "Alle formalen Rahmenbedingungen meines Aufenthaltsstatus in Deutschland sind "
            "vollständig geklärt und erlauben eine direkte und unkomplizierte Aufnahme der "
            "Tätigkeit ohne zusätzliche Verzögerungen.\n\n"
            "Über die Möglichkeit, meine bisherigen Projekte, meine Arbeitsweise und meinen "
            "möglichen Beitrag zu euren aktuellen Aufgaben in einem persönlichen Gespräch näher "
            "vorzustellen, freue ich mich."
        )
    elif is_de:
        flawed_body = (
            "hiermit bewerbe ich mich auf die ausgeschriebene Stelle. "
            "Ich bringe produktive Erfahrung mit COBOL und Kubernetes mit."
        )
        clean_body = (
            f"Ihre Ausschreibung bei {first_jd['expected']['company']} spricht mich gezielt an, "
            f"da ich meine Kenntnisse in {persona.skills[0]} und {persona.skills[1]} in einem "
            "strukturierten Entwicklungsteam in Deutschland einbringen möchte.\n\n"
            f"Im Masterstudium an der {persona.education[0].institution} vertiefe ich meine "
            f"Grundlagen in {persona.education[0].field} und setze regelmäßig praktische "
            "Softwareprojekte mit reproduzierbaren Tests, klarer Dokumentation und strukturierter "
            "Versionskontrolle um. Besonders hilfreich ist dabei meine praktische Arbeit mit "
            f"{persona.skills[0]}, {persona.skills[1]} und {persona.skills[2]}, bei der ich "
            "Wert auf nachvollziehbare Architektur, saubere Schnittstellen und belastbare "
            "Qualitätssicherung lege. Durch die Kombination aus theoretischer Fundierung und "
            "eigener Implementierung arbeite ich mich schnell in bestehende Codebasen ein und "
            "liefere früh überprüfbare Beiträge im Teamalltag.\n\n"
            "Auch in angrenzende Werkzeuge, die noch nicht im Mittelpunkt meiner bisherigen "
            "Praxis standen, arbeite ich mich auf Basis meiner bisherigen Erfahrung systematisch "
            "ein. Im täglichen Austausch kommuniziere ich zuverlässig im internationalen Umfeld, "
            "nehme Rückmeldungen aus Code-Reviews konstruktiv auf und baue meine Sprachpraxis "
            "kontinuierlich weiter aus.\n\n"
            f"Ich stehe ab {persona.earliest_start_date} zuverlässig zur Verfügung und bringe "
            "eine klare, langfristige Motivation für die Zusammenarbeit in Ihrem Team mit. "
            "Alle formalen Rahmenbedingungen meines Aufenthaltsstatus in Deutschland sind "
            "vollständig geklärt und erlauben eine direkte und unkomplizierte Aufnahme der "
            "Tätigkeit ohne zusätzliche Verzögerungen.\n\n"
            "Über die Möglichkeit, meine bisherigen Projekte, meine Arbeitsweise und meinen "
            "möglichen Beitrag zu Ihren aktuellen Aufgaben in einem persönlichen Gespräch näher "
            "vorzustellen, freue ich mich."
        )
    else:
        flawed_body = (
            "I am writing to express my strong interest in your role. "
            "I have extensive production experience with COBOL."
        )
        clean_body = (
            f"Your open role at {first_jd['expected']['company']} matches my technical background "
            f"in {persona.skills[0]} and {persona.skills[1]}, and I would like to contribute "
            "directly to your engineering team in Germany.\n\n"
            f"During my graduate studies at {persona.education[0].institution}, I have focused on "
            f"{persona.education[0].field} while shipping practical engineering projects with "
            "clean testing, reproducible setups, and maintainable interfaces. Across my coursework "
            f"and personal engineering repositories, I work routinely with {persona.skills[0]}, "
            f"{persona.skills[1]}, and {persona.skills[2]}, emphasizing reliable delivery, clear "
            "code reviews, and careful debugging rather than quick prototypes. This combination "
            "enables me to navigate unfamiliar repositories methodically and contribute solid pull "
            "requests early without sacrificing long-term maintainability or test coverage.\n\n"
            "Where your team relies on additional tooling beyond my current day-to-day stack, my "
            "systems foundation lets me ramp up steadily and independently through documentation "
            "and structured pairing. I collaborate cleanly in English engineering environments, "
            "write concise technical notes, and continue strengthening my German alongside my "
            "weekly study schedule.\n\n"
            f"I am available starting {persona.earliest_start_date} and hold verified work "
            "authorization in Germany matching the scope of the position, allowing a smooth and "
            "timely onboarding with your engineering group without administrative delays. My "
            "current university schedule leaves predictable weekly capacity for focused "
            "implementation, pair debugging, and dependable sprint commitments.\n\n"
            "I would welcome the opportunity to discuss my relevant engineering projects, "
            "technical decisions, and how I can support your upcoming milestones in an interview."
        )

    class _FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], schema: Any, **_: Any) -> Any:
            self.calls += 1
            parsed = ParsedJD(
                company=first_jd["expected"]["company"],
                role_title=first_jd["expected"]["role_title"],
                role_type=first_jd["expected"]["role_type"],
                contact_person=ContactPerson(),
                must_have=persona.skills[:3],
                nice_to_have=[],
                location=first_jd["expected"]["location"],
                work_mode=first_jd["expected"]["work_mode"],
                language=first_jd["expected"]["language"],
                tone=first_jd["expected"]["tone"],
                photo_explicitly_forbidden=first_jd["expected"]["photo_explicitly_forbidden"],
            )
            resp = LLMResponse(
                content=parsed.model_dump_json(),
                raw_content=parsed.model_dump_json(),
                thinking=None,
                model="qwen3.5:9b",
                prompt_tokens=800,
                completion_tokens=250,
                latency_s=0.1,
            )
            return parsed, resp, True

        def complete(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
            self.calls += 1
            sys_msg = messages[0]["content"]
            if "surgically repaired" in sys_msg:
                body = f"<letter>\n{clean_body}\n</letter>"
            else:
                body = f"<plan>\n- Grounded points\n</plan>\n<letter>\n{flawed_body}\n</letter>"
            return LLMResponse(
                content=body,
                raw_content=body,
                thinking=None,
                model="qwen3.5:9b",
                prompt_tokens=1200,
                completion_tokens=450,
                latency_s=0.1,
            )

    fake = _FakeClient()
    out_dir = tmp_path / "synth_out"

    # Run 1: triage + writer (flawed draft -> Call 3 repair -> PASS + ORPO pair captured)
    res1 = run_multi_teacher_synthesis(
        jds_path=jds_path,
        personas_path=personas_path,
        out_dir=out_dir,
        tasks=["triage", "writer"],
        teachers=["qwen3.5:9b"],
        limit=1,
        local_dry_run=True,
        client_factory=lambda _: fake,
    )
    assert res1["sft_written"]["triage"] == 1
    assert res1["sft_written"]["writer"] == 1
    assert res1["sft_written"]["repair"] == 1
    assert res1["writer_repaired_ok"] == 1
    assert res1["preference_pairs_written"] == 1

    pref_lines = (out_dir / "preference_raw.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(pref_lines) == 1
    pair = json.loads(pref_lines[0])
    assert pair["pair_category"] == "substantive"
    assert "UNSUPPORTED_SKILL" in pair["rejection_codes"]

    # Run 2 (Resume): MUST skip already-completed keys with 0 extra LLM calls
    calls_before_resume = fake.calls
    res2 = run_multi_teacher_synthesis(
        jds_path=jds_path,
        personas_path=personas_path,
        out_dir=out_dir,
        tasks=["triage", "writer"],
        teachers=["qwen3.5:9b"],
        limit=1,
        local_dry_run=True,
        client_factory=lambda _: fake,
    )
    assert fake.calls == calls_before_resume
    assert res2["skipped_resumed"] == 2

    # Run 3 (Budget cap breaker on paid teacher): halts cleanly before any call
    budget_dir = tmp_path / "budget_out"
    res3 = run_multi_teacher_synthesis(
        jds_path=jds_path,
        personas_path=personas_path,
        out_dir=budget_dir,
        tasks=["triage"],
        teachers=["mistralai/mistral-large-2512"],
        limit=1,
        max_cost_usd=0.0001,
        local_dry_run=False,
        client_factory=lambda _: fake,
    )
    assert res3["stopped_for_budget"] is True
    assert fake.calls == calls_before_resume


def test_data_raw_directory_is_empty_per_44b_urhg() -> None:
    raw_root = REPO_ROOT / "data/raw"
    if raw_root.exists():
        leftover_files = [p for p in raw_root.rglob("*") if p.is_file()]
        assert leftover_files == [], f"Raw files must be purged after TDM: {leftover_files}"
