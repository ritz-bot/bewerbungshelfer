"""Unit tests for the deterministic YAML-frontmatter KnowledgeRouter and BM25 search."""

from __future__ import annotations

from pathlib import Path

from bewerbung.kb.router import KnowledgeRouter


def test_kb_loads_12_core_norms_and_4_exemplars() -> None:
    router = KnowledgeRouter(Path("knowledge"))
    norms = [d for d in router.docs if d.kind == "norm"]
    exemplars = [d for d in router.docs if d.kind == "exemplar"]
    assert len(norms) == 12
    assert len(exemplars) == 4


def test_route_werkstudent_non_eu_always_includes_16b_and_norms() -> None:
    router = KnowledgeRouter(Path("knowledge"))
    norms, exemplars = router.route(
        role_type="werkstudent",
        language="de",
        applicant_type="student_16b",
        tone="sie",
    )
    norm_ids = {d.doc_id for d in norms}
    exemplar_ids = {d.doc_id for d in exemplars}

    assert "student-permit-16b" in norm_ids
    assert "werkstudent-norms" in norm_ids
    assert "formal-register-salutations" in norm_ids
    assert "anschreiben-din5008" in norm_ids
    assert "graduate-permit-20" not in norm_ids
    assert "exemplar-werkstudent-de-mittelstand" in exemplar_ids


def test_route_graduate_en_includes_20_and_en_norms_not_16b() -> None:
    router = KnowledgeRouter(Path("knowledge"))
    norms, _ = router.route(
        role_type="junior",
        language="en",
        applicant_type="graduate_20",
        tone="english_formal",
    )
    norm_ids = {d.doc_id for d in norms}
    assert "graduate-permit-20" in norm_ids
    assert "english-posting-german-style" in norm_ids
    assert "student-permit-16b" not in norm_ids
    assert "formal-register-salutations" not in norm_ids


def test_bm25_search_finds_16b_and_pflichtpraktikum_docs() -> None:
    router = KnowledgeRouter(Path("knowledge"))
    hits = router.search_bm25("140 Tage Pflichtpraktikum AufenthG", top_k=3)
    hit_ids = {d.doc_id for d in hits}
    assert "student-permit-16b" in hit_ids or "praktikum-norms" in hit_ids
