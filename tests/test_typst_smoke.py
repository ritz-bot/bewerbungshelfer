"""Smoke test verifying in-process Typst PDF compilation + PyMuPDF 1-page verification."""

from __future__ import annotations

import pymupdf
import typst


def test_typst_compiles_one_page_german_pdf_in_process() -> None:
    source = """
    #set page(paper: "a4", margin: (left: 25mm, right: 20mm, top: 27mm, bottom: 25mm))
    #set text(size: 11pt)
    = Bewerbung als Werkstudent (m/w/d)
    Sehr geehrte Frau Professorin Schmidt,

    vielen Dank für die interessante Ausschreibung in Kaiserslautern.
    Umlaute-Test: ä ö ü ß — 30 % Latenzreduktion.

    Mit freundlichen Grüßen

    Aarav Sharma
    """
    pdf_bytes = typst.compile(source.encode("utf-8"))
    assert pdf_bytes.startswith(b"%PDF-")

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        assert len(doc) == 1
        extracted = doc[0].get_text("text")
        assert "Professorin Schmidt" in extracted
        assert "Kaiserslautern" in extracted
        assert "Mit freundlichen Grüßen" in extracted
    finally:
        doc.close()
