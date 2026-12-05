"""Unit tests for the Modified Bavarian Formula grade converter."""

from __future__ import annotations

import pytest

from bewerbung.utils.grade_conversion import GRADE_PRESETS, convert_bavarian_grade


def test_bavarian_formula_standard_and_n_min_sensitivity() -> None:
    # 8.1/10 CGPA with n_min=5.0 -> 1 + 3*(1.9/5.0) = 2.14 -> 2.1
    res_5 = convert_bavarian_grade(8.1, n_max=10.0, n_min=5.0)
    assert res_5.german_grade == 2.1
    assert res_5.german_formatted == "2,1"
    assert res_5.classification_de == "gut"

    # Same 8.1/10 CGPA with n_min=4.0 -> 1 + 3*(1.9/6.0) = 1.95 -> 2.0
    res_4 = convert_bavarian_grade(8.1, n_max=10.0, n_min=4.0)
    assert res_4.german_grade == 2.0

    # Same 8.1/10 CGPA with n_min=6.0 -> 1 + 3*(1.9/4.0) = 2.425 -> 2.4
    res_6 = convert_bavarian_grade(8.1, n_max=10.0, n_min=6.0)
    assert res_6.german_grade == 2.4
    assert res_4.german_grade < res_5.german_grade < res_6.german_grade


def test_bavarian_formula_bounds_and_errors() -> None:
    top = convert_bavarian_grade(10.0, n_max=10.0, n_min=5.0)
    assert top.german_grade == 1.0 and top.classification_de == "sehr gut"

    bottom = convert_bavarian_grade(5.0, n_max=10.0, n_min=5.0)
    assert bottom.german_grade == 4.0 and bottom.classification_de == "ausreichend"

    with pytest.raises(ValueError, match="below minimum passing"):
        convert_bavarian_grade(3.5, n_max=10.0, n_min=4.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        convert_bavarian_grade(10.5, n_max=10.0, n_min=4.0)
    with pytest.raises(ValueError, match="strictly greater"):
        convert_bavarian_grade(5.0, n_max=5.0, n_min=5.0)


def test_presets_have_valid_bounds() -> None:
    assert len(GRADE_PRESETS) >= 4
    for preset in GRADE_PRESETS:
        assert preset.n_max > preset.n_min_suggestion
