"""Unit & integration tests for Week-2 pipeline (streaming, grounding, Typst, orchestrator)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pymupdf

from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.checks.linter import lint_letter, normalize_german_body_typography
from bewerbung.cli import main as cli_main
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.llm.structured import StatefulPlanLetterParser, parse_plan_and_letter
from bewerbung.parsing.cv_parser import extract_cv_text, load_structured_profile
from bewerbung.parsing.schemas import CandidateProfile, ContactPerson, HardBlocker, ParsedJD
from bewerbung.pipeline.orchestrator import generate_application
from bewerbung.pipeline.triage import _merge_blockers
from bewerbung.render.compiler import FONTS_DIR, build_pdf_filename, compile_anschreiben_pdf
from bewerbung.utils.salutation import format_address_recipient


def _fake_completion(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=120),
    )


class _ScriptedOpenAI:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.call_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        del kwargs
        self.call_count += 1
        return _fake_completion(self._outputs.pop(0))


def _load_first_starter_profile():
    return load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))


def _clean_exemplar_body() -> str:
    raw = Path("knowledge/exemplars/werkstudent_de_mittelstand.md").read_text(encoding="utf-8")
    return raw.split("---", 2)[2].split("-->", 1)[1].strip()


def test_stateful_stream_parser_handles_split_xml_tags() -> None:
    parser = StatefulPlanLetterParser()
    chunks = [
        "noise <pl",
        "an>Point 1\nPoint 2</pl",
        "an>\n<le",
        "tter>die Stelle passt.",
        " Weiterer Text.</let",
        "ter> trailing",
    ]
    events: list[tuple[str, str]] = []
    for ch in chunks:
        events.extend(parser.feed(ch))
    events.extend(parser.flush())

    plan = "".join(t for ch, t in events if ch == "plan")
    letter = "".join(t for ch, t in events if ch == "letter")
    assert plan == "Point 1\nPoint 2"
    assert letter == "die Stelle passt. Weiterer Text."
    assert "<" not in letter and ">" not in letter


def test_parse_plan_and_letter_handles_missing_close_tag() -> None:
    raw = "<plan>1. FastAPI</plan>\n<letter>die Aufgabe passt zu meinem Profil."
    res = parse_plan_and_letter(raw)
    assert res.had_valid_tags is False
    assert res.plan_text == "1. FastAPI"
    assert res.letter_body == "die Aufgabe passt zu meinem Profil."


def test_entity_grounding_catches_hallucinations_and_allows_honest_gaps() -> None:
    profile = _load_first_starter_profile()  # Aarav: Python, FastAPI, Docker, A2 German, 32%, 12k

    honest_letter = (
        "Ich habe FastAPI-Dienste für 12.000 Anfragen gebaut und die Latenz um 32 % gesenkt. "
        "Zu Ihren Nice-to-Have-Anforderungen fehlt mir bisher die direkte Erfahrung mit "
        "Kubernetes. "
        "Bisher habe ich Docker eingesetzt; in Kubernetes arbeite ich mich auf dieser Basis "
        "zügig ein. Meine Deutschkenntnisse liegen bei A2, Englisch C1. "
        "Gemäß § 16b AufenthG darf ich 140 ganze / 280 halbe Tage bzw. 20 Stunden arbeiten."
    )
    res_ok = check_entity_grounding(honest_letter, profile)
    assert res_ok.passed is True, f"Unexpected false positives: {res_ok.unsupported_claims}"

    hallucinated = (
        "Ich habe fünf Jahre Erfahrung in Rust und SAP ABAP und reduzierte Kosten um 65 %. "
        "Meine Deutschkenntnisse liegen auf C1-Niveau."
    )
    res_bad = check_entity_grounding(hallucinated, profile)
    assert res_bad.passed is False
    cats = {c.category for c in res_bad.unsupported_claims}
    claims = {c.claim for c in res_bad.unsupported_claims}
    assert {"skill", "metric", "cefr"} <= cats
    assert "Rust" in claims
    assert "SAP ABAP" in claims


def test_compile_din5008_pdf_with_bundled_inter_font_and_overflow_check(tmp_path: Path) -> None:
    assert (FONTS_DIR / "Inter-Variable.ttf").exists()
    profile = _load_first_starter_profile()
    jd = ParsedJD(
        company="DFKI & Partner #1 GmbH",
        role_title="Werkstudent AI/ML (m/w/d) — $Team",
        role_type="werkstudent",
        location="Kaiserslautern",
        language="de",
        tone="sie",
        contact_person=ContactPerson(
            full_name="Anna Schmidt",
            last_name="Schmidt",
            titles=["Prof.", "Dr."],
            stated_salutation="Frau",
        ),
    )

    body = _clean_exemplar_body()
    out_pdf = tmp_path / "letter.pdf"
    res = compile_anschreiben_pdf(
        profile=profile,
        parsed_jd=jd,
        letter_body=body,
        today=date(2026, 12, 5),
        out_path=out_pdf,
    )
    assert res.is_one_page is True
    assert res.page_count == 1
    assert out_pdf.exists()

    doc = pymupdf.open(out_pdf)
    try:
        text = doc[0].get_text("text")
        assert "Frau Prof. Dr. Anna Schmidt" in text
        assert "Sehr geehrte Frau Professorin Schmidt," in text
        assert "Mit freundlichen Grüßen" in text
        assert "Mit freundlichen Grüßen," not in text
        assert "DFKI & Partner #1 GmbH" in text
    finally:
        doc.close()

    # Verify ATS CV text extraction works on real PDF too
    cv_ext = extract_cv_text(out_pdf)
    assert cv_ext.ats_ok is True
    assert cv_ext.page_count == 1

    # Verify overflow detection catches 2-page letters strictly!
    bloated = "\n\n".join([body] * 3)
    res_big = compile_anschreiben_pdf(profile=profile, parsed_jd=jd, letter_body=bloated)
    assert res_big.page_count >= 2
    assert res_big.is_one_page is False


def _aarav_grounded_body() -> str:
    return (
        "die Weiterentwicklung datengetriebener Backend-Dienste in Python und SQL knüpft "
        "unmittelbar an meine praktische Erfahrung aus zwei Jahren Softwareentwicklung sowie "
        "mein aktuelles Masterstudium der Informatik an der RPTU Kaiserslautern-Landau an. "
        "Besonders reizt mich an Ihrer Produktarchitektur der direkte Bezug zwischen stabiler "
        "API-Entwicklung und verlässlicher Datenverarbeitung im produktiven Kundenbetrieb.\n\n"
        "Vor meinem Masterbeginn im Oktober 2025 war ich zwei Jahre als Software Engineer bei "
        "FinServe Systems tätig. Dort habe ich REST-Microservices mit Python (FastAPI) und "
        "Java (Spring Boot) für rund 12.000 Anfragen pro Minute umgesetzt und die "
        "P95-Antwortzeit zentraler Datenbankabfragen durch gezielte PostgreSQL-Indizierung "
        "sowie Redis-Caching um 32 % reduziert. Im Studium vertiefe ich diese Praxis im Bereich "
        "angewandter KI: In einem eigenen Open-Source-Projekt habe ich einen lokalen "
        "Dokumenten-Assistenten mit Python, FastAPI, FAISS und Docker aufgebaut, der über "
        "400 Vorlesungsfolien mit exakten Seitenverweisen durchsuchbar macht.\n\n"
        "Bisher habe ich Container-Workflows mit Docker und Linux produktiv eingesetzt; in "
        "Kubernetes arbeite ich mich auf dieser Basis zügig ein. Meine Deutschkenntnisse "
        "(aktuell A2) baue ich derzeit im studienbegleitenden Sprachkurs an der RPTU "
        "kontinuierlich weiter aus, und die tägliche fachliche Kommunikation auf Englisch "
        "(C1) ist mir aus meiner bisherigen Berufspraxis bestens vertraut.\n\n"
        "Als immatrikulierter Masterstudent der Informatik (aktueller Schnitt 1,9; "
        "voraussichtlicher Abschluss September 2027) stehe ich ab dem 01.02.2027 während der "
        "Vorlesungszeit für 20 Stunden pro Woche und in der vorlesungsfreien Zeit flexibel in "
        "größerem Umfang zur Verfügung. Mit meiner Aufenthaltserlaubnis nach § 16b AufenthG "
        "bin ich berechtigt, ohne Zustimmung der Bundesagentur für Arbeit bis zu 140 ganze "
        "beziehungsweise 280 halbe Tage im Jahr (oder 20 Stunden pro Woche) als Werkstudent "
        "zu arbeiten.\n\n"
        "Über eine Einladung zu einem persönlichen Gespräch freue ich mich."
    )


def test_orchestrator_two_call_happy_path_and_three_call_self_repair(tmp_path: Path) -> None:
    profile = _load_first_starter_profile()
    jd_text = (
        "Wir suchen eine*n Werkstudent*in Backend Python & FastAPI (m/w/d) in Kaiserslautern. "
        "Ihre Aufgaben: Entwicklung von APIs mit Python, PostgreSQL und Docker."
    )
    triage_json = json.dumps(
        {
            "company": "Kaiserslautern Tech GmbH",
            "role_title": "Werkstudent Backend Python (m/w/d)",
            "role_type": "werkstudent",
            "must_have": ["Python", "FastAPI", "PostgreSQL", "Docker"],
            "nice_to_have": ["Kubernetes"],
            "location": "Kaiserslautern",
            "language": "de",
            "tone": "sie",
        }
    )
    clean_body = _aarav_grounded_body()
    call2_clean = f"<plan>- exp_1 FastAPI\n- proj_1 RAG</plan>\n<letter>\n{clean_body}\n</letter>"

    # 1. Happy path -> 2 LLM calls, repair NOT triggered, 1-page PDF written
    fake_happy = _ScriptedOpenAI([triage_json, call2_clean])
    pkg_ok = generate_application(
        jd_text=jd_text,
        profile=profile,
        llm_client=LLMClient(LLMConfig(model="qwen3.5:9b"), client=fake_happy),  # type: ignore[arg-type]
        out_dir=tmp_path / "happy",
    )
    assert pkg_ok.llm_calls_made == 2
    assert pkg_ok.repair_triggered is False
    assert pkg_ok.gate_result.passed is True
    assert pkg_ok.compiled_pdf.page_count == 1
    assert (tmp_path / "happy" / pkg_ok.compiled_pdf.filename).exists()

    # 2. Failure -> self-healing Call 3 path (Call 2 has cliché + hallucinated Rust)
    bad_body = "Hiermit bewerbe ich mich mit 5 Jahren Rust-Erfahrung.\n\n" + clean_body
    call2_bad = f"<plan>- bad draft</plan>\n<letter>\n{bad_body}\n</letter>"
    call3_fixed = f"<letter>\n{clean_body}\n</letter>"

    fake_repair = _ScriptedOpenAI([triage_json, call2_bad, call3_fixed])
    pkg_repaired = generate_application(
        jd_text=jd_text,
        profile=profile,
        llm_client=LLMClient(LLMConfig(model="qwen3.5:9b"), client=fake_repair),  # type: ignore[arg-type]
        out_dir=tmp_path / "repaired",
    )
    assert pkg_repaired.llm_calls_made == 3
    assert pkg_repaired.repair_triggered is True
    assert pkg_repaired.gate_result.passed is True
    assert pkg_repaired.compiled_pdf.page_count == 1


def test_merge_blockers_filters_bogus_llm_non_blockers() -> None:
    profile = _load_first_starter_profile()  # German A2
    jd = ParsedJD(
        company="KL AI GmbH",
        role_title="Werkstudent ML",
        required_german_level="A2",
    )
    bogus = [
        HardBlocker(
            code="GERMAN_LEVEL_GAP",
            severity="warning",
            message="No blocker found based on German level gap since A2 >= A2.",
        ),
        HardBlocker(
            code="CUSTOM_CHECK",
            severity="warning",
            message="Candidate meets the minimum requirement.",
        ),
        HardBlocker(
            code="SECURITY_CLEARANCE",
            severity="hard",
            message="Requires EU citizenship for security clearance.",
        ),
    ]
    merged = _merge_blockers([], bogus, parsed_jd=jd, profile=profile)
    assert [b.code for b in merged] == ["SECURITY_CLEARANCE"]


def test_llm_config_detects_loopback_hosts() -> None:
    assert LLMConfig(base_url="http://localhost:11434/v1").is_local_ollama is True
    assert LLMConfig(base_url="http://127.0.0.1:11434/v1").is_local_ollama is True
    assert LLMConfig(base_url="https://openrouter.ai/api/v1").is_local_ollama is False


def test_normalize_german_body_typography_fixes_opener_and_percent() -> None:
    fixed = normalize_german_body_typography(
        "Als Masterstudent habe ich die Latenz um 32% gesenkt.",
        language="de",
        tone="sie",
    )
    assert fixed == "als Masterstudent habe ich die Latenz um 32 % gesenkt."
    # Nouns and English text stay untouched
    assert (
        normalize_german_body_typography(
            "Building APIs cut latency by 32%.", language="en", tone="english_formal"
        )
        == "Building APIs cut latency by 32%."
    )


def test_english_recipient_filename_and_de_leak_guard() -> None:
    lines = format_address_recipient("BMW AG", None, city_line="Munich", language="en")
    assert lines == ["BMW AG", "Human Resources", "Munich"]

    fname = build_pdf_filename(
        "Intern Artificial Intelligence and Multi-Agent Systems",
        "Ridham Puri",
        language="en",
    )
    assert fname == "CoverLetter_Intern_Artificial_Intelligence_and_Ridham_Puri.pdf"
    assert "Intelligen_" not in fname

    leaked_en = (
        "My Python and LangChain work aligns with your team. " * 45
        + "Über eine Einladung zu einem persönlichen Gespräch freue ich mich."
    )
    res = lint_letter(leaked_en, language="en", tone="english_formal", is_body_only=True)
    assert res.passed is False
    assert any(i.code == "LANGUAGE_LEAK_DE_IN_EN" for i in res.issues)

    # CandidateProfile drops null links cleanly and lowercases keys
    p = CandidateProfile(
        full_name="Test User",
        city="Kaiserslautern",
        german_level="A2",
        english_level="C1",
        links={"GitHub": "https://github.com/test", "LinkedIn": None},  # type: ignore[dict-item]
    )
    assert p.links == {"github": "https://github.com/test"}


def test_cli_grade_and_check_subcommands(tmp_path: Path) -> None:
    assert cli_main(["grade", "--score", "8.1", "--max", "10", "--min", "5"]) == 0

    clean_file = tmp_path / "clean.txt"
    clean_file.write_text(_clean_exemplar_body(), encoding="utf-8")
    assert cli_main(["check", "--letter", str(clean_file), "--body-only"]) == 0
