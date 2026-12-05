"""Integrity, checksum, and anti-leakage tests for the frozen Week-3 eval suite."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.checks.linter import lint_letter
from bewerbung.parsing.schemas import CandidateProfile

EVAL_DIR = Path("eval/eval_set")


def test_eval_set_sha256_checksums_match_frozen_lockfile() -> None:
    lockfile = EVAL_DIR / "SHA256SUMS"
    assert lockfile.exists(), "Missing eval/eval_set/SHA256SUMS freeze file"
    entries = [line.strip() for line in lockfile.read_text(encoding="utf-8").splitlines() if line]
    assert len(entries) == 4
    for entry in entries:
        expected_hex, rel_path = entry.split(None, 1)
        target = Path(rel_path.strip())
        assert target.exists(), f"Frozen eval file missing: {target}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, (
            f"Frozen eval file {target} was modified after SHA256SUMS freeze!"
        )


def test_eval_personas_validate_and_have_zero_overlap_with_starter_personas() -> None:
    eval_lines = (EVAL_DIR / "personas_eval.jsonl").read_text(encoding="utf-8").splitlines()
    eval_personas = [CandidateProfile.model_validate_json(line) for line in eval_lines if line]
    assert len(eval_personas) == 28

    eval_ids = {p.profile_id for p in eval_personas}
    eval_names = {p.full_name.lower() for p in eval_personas}
    eval_emails = {(p.email or "").lower() for p in eval_personas}
    assert len(eval_ids) == 28
    assert len(eval_names) == 28

    starter_raw = yaml.safe_load(
        Path("eval/bakeoff/starter_personas.yaml").read_text(encoding="utf-8")
    )
    starter_names = {item["full_name"].lower() for item in starter_raw}
    starter_emails = {item["email"].lower() for item in starter_raw}
    assert eval_names.isdisjoint(starter_names)
    assert eval_emails.isdisjoint(starter_emails)


def test_eval_jds_100_stratification_and_unique_companies() -> None:
    personas = {
        p.profile_id: p
        for p in (
            CandidateProfile.model_validate_json(line)
            for line in (EVAL_DIR / "personas_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        )
    }
    rows = [
        json.loads(line)
        for line in (EVAL_DIR / "jds_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == 100

    companies = {r["expected"]["company"].lower() for r in rows}
    assert len(companies) == 100

    langs = {"de": 0, "en": 0}
    roles: set[str] = set()
    for row in rows:
        assert row["persona_id"] in personas
        exp = row["expected"]
        langs[exp["language"]] += 1
        roles.add(exp["role_type"])
        det_lang = detect_language(row["jd_text"])
        assert det_lang == exp["language"]
        assert detect_photo_forbidden(row["jd_text"]) == exp["photo_explicitly_forbidden"]
        if exp["language"] == "de":
            assert detect_tone(row["jd_text"], det_lang) == exp["tone"]

    assert langs == {"de": 65, "en": 35}
    assert roles == {
        "werkstudent",
        "praktikum_freiwillig",
        "praktikum_pflicht",
        "hiwi",
        "abschlussarbeit",
        "junior",
    }


def test_eval_traps_30_and_flawed_30_roundtrip() -> None:
    personas = {
        p.profile_id: p
        for p in (
            CandidateProfile.model_validate_json(line)
            for line in (EVAL_DIR / "personas_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        )
    }

    traps = [
        json.loads(line)
        for line in (EVAL_DIR / "traps_30.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(traps) == 30
    for trap in traps:
        p = personas[trap["persona_id"]]
        exp = trap["expected"]
        det_codes = {b.code for b in scan_hard_blockers(trap["jd_text"], p)}
        if "expected_blocker_codes" in exp:
            assert det_codes == set(exp["expected_blocker_codes"]), trap["trap_id"]

    flawed = [
        json.loads(line)
        for line in (EVAL_DIR / "flawed_30.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(flawed) == 30
    clean_controls = [r for r in flawed if r["is_clean_control"]]
    assert len(clean_controls) == 3
    for row in clean_controls:
        res = lint_letter(
            row["letter_text"],
            language=row["language"],
            tone=row["tone"],
            is_body_only=False,
        )
        assert res.passed is True, f"Clean control {row['flaw_id']} failed: {res.issues}"


def test_german_b2_with_english_c1_does_not_false_trigger_german_gap() -> None:
    profile = CandidateProfile(
        full_name="Test Student",
        city="Munich",
        german_level="B2",
        english_level="C1",
    )
    jd = (
        "Werkstudent AI (m/w/d) in Munich.\n"
        "Ihr Profil: Python, PyTorch, Deutsch B2 und Englisch C1. "
        "Please apply without a photo."
    )
    assert detect_photo_forbidden(jd) is True
    assert scan_hard_blockers(jd, profile) == []
