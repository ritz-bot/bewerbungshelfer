"""Round-trip tests for defect_injector.py + safety tests for purge_raw_jds.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from bewerbung.checks.linter import lint_letter
from data_pipeline.defect_injector import inject_defects
from data_pipeline.purge_raw_jds import purge_raw_directory


def _clean_de_body() -> str:
    path = Path("knowledge/exemplars/werkstudent_de_mittelstand.md")
    raw = path.read_text(encoding="utf-8")
    body = raw.split("---", 2)[2]
    return body.split("-->", 1)[1].strip()


@pytest.mark.parametrize(
    "code",
    [
        "CLICHE_DETECTED",
        "CLOSING_COMMA_ERROR",
        "LOWERCASE_FORMAL_PRONOUN",
        "PROF_DR_SALUTATION_ERROR",
        "OUTDATED_LAW_120_240",
        "XML_OR_META_LEAK",
        "PLACEHOLDER_LEAK",
        "AFTER_SALUTATION_UPPERCASE",
        "WORD_COUNT_HIGH",
    ],
)
def test_defect_injector_roundtrip_caught_by_linter(code: str) -> None:
    base = _clean_de_body()
    injected = inject_defects(base, [code])
    assert injected.injected_codes == [code]

    is_body = code not in {"PROF_DR_SALUTATION_ERROR", "AFTER_SALUTATION_UPPERCASE"}
    result = lint_letter(injected.flawed_text, language="de", tone="sie", is_body_only=is_body)
    found_codes = {i.code for i in result.issues}
    assert code in found_codes, f"Linter missed injected defect {code}; got {found_codes}"


def test_defect_injector_cv_and_invented_skill() -> None:
    res = inject_defects("Lebenslauf Entwurf", ["INVENTED_SKILL", "CV_HOME_COUNTRY_ITEMS"])
    assert "SAP ABAP" in res.flawed_text
    assert "Religion: Hindu" in res.flawed_text
    assert res.injected_codes == ["INVENTED_SKILL", "CV_HOME_COUNTRY_ITEMS"]


def test_purge_raw_jds_refuses_outside_data_raw(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing to purge path outside"):
        purge_raw_directory(tmp_path)
