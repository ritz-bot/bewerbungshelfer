"""Unit tests for the zero-dependency German formal linter and exemplar compliance."""

from __future__ import annotations

from pathlib import Path

from bewerbung.checks.linter import lint_letter
from bewerbung.kb.router import KnowledgeRouter


def _strip_html_comments(text: str) -> str:
    import re

    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()


def test_all_gold_exemplars_pass_deterministic_linter() -> None:
    router = KnowledgeRouter(Path("knowledge"))
    exemplars = [d for d in router.docs if d.kind == "exemplar"]
    assert len(exemplars) >= 8

    for ex in exemplars:
        lang = ex.languages[0]
        tone = ex.tones[0]
        body = _strip_html_comments(ex.content)
        res = lint_letter(body, language=lang, tone=tone, is_body_only=True)  # type: ignore[arg-type]
        error_codes = [i.code for i in res.issues if i.severity == "error"]
        assert res.passed, f"Exemplar {ex.doc_id} failed linter: {error_codes} ({res.issues})"


def test_linter_catches_german_errors_and_leaks() -> None:
    bad_letter = (
        "<plan>Point 1</plan>\n"
        "[Company Address]\n"
        "Sehr geehrte Frau Prof. Dr. Schmidt,\n\n"
        "Ich bin ein leidenschaftlicher Entwickler. Hiermit bewerbe ich mich für ihre Stelle "
        "in ihrem Team und darf 120 ganze Tage im Jahr arbeiten. **Python** mit 30% Speedup.\n\n"
        "Mit freundlichen Grüßen,\n"
        "Aarav Sharma"
    )
    res = lint_letter(bad_letter, language="de", tone="sie", is_body_only=False)
    codes = {i.code for i in res.issues}
    assert res.passed is False
    assert "XML_OR_META_LEAK" in codes
    assert "PLACEHOLDER_LEAK" in codes
    assert "MARKDOWN_LEAK" in codes
    assert "PROF_DR_SALUTATION_ERROR" in codes
    assert "AFTER_SALUTATION_UPPERCASE" in codes
    assert "CLICHE_DETECTED" in codes
    assert "LOWERCASE_FORMAL_PRONOUN" in codes
    assert "OUTDATED_LAW_120_240" in codes
    assert "CLOSING_COMMA_ERROR" in codes
    assert "DIN_PERCENT_SPACE" in codes
    assert "WORD_COUNT_LOW" in codes


def test_linter_catches_register_mixing() -> None:
    body_pad = " technische Umsetzung in Python und SQL im Team. " * 40
    du_in_sie = "die Aufgabe passt perfekt zu dir und deinem Profil." + body_pad
    res1 = lint_letter(du_in_sie, language="de", tone="sie", is_body_only=True)
    assert "REGISTER_MIX_DU_IN_SIE" in {i.code for i in res1.issues}

    sie_in_du = "gerne unterstütze ich Sie und Ihr Team bei Ihnen vor Ort." + body_pad
    res2 = lint_letter(sie_in_du, language="de", tone="du", is_body_only=True)
    assert "REGISTER_MIX_SIE_IN_DU" in {i.code for i in res2.issues}


def test_linter_catches_profile_id_leak() -> None:
    body_pad = " technische Umsetzung in Python und SQL im Team. " * 40
    leaked = "bei Acme GmbH (exp_1) und meinem Projekt (proj_2) arbeitete ich an APIs." + body_pad
    res = lint_letter(leaked, language="de", tone="sie", is_body_only=True)
    codes = [i.code for i in res.issues if i.severity == "error"]
    assert res.passed is False
    assert codes.count("PROFILE_ID_LEAK") == 2

    clean = "mein Fokus auf experience_level und project_scope passt zu Ihrer Stelle." + body_pad
    res_clean = lint_letter(clean, language="de", tone="sie", is_body_only=True)
    assert "PROFILE_ID_LEAK" not in {i.code for i in res_clean.issues}
