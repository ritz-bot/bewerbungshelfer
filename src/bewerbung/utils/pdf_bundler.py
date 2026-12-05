"""German application PDF bundler: Separate ATS PDFs (ZIP) vs. Merged Bewerbungsmappe (<5 MB)."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf

from bewerbung.render.compiler import _slugify

ExportMode = Literal["separate", "merged"]


@dataclass(slots=True)
class BundledPDFResult:
    mode: ExportMode
    filename: str
    payload_bytes: bytes
    mime_type: str
    page_count: int
    size_bytes: int
    size_mb: float
    within_size_limit: bool
    warnings: list[str] = field(default_factory=list)


def build_mappe_filename(
    full_name: str,
    *,
    role_title: str | None = None,
    language: str = "de",
    extension: str = "pdf",
) -> str:
    prefix = "ApplicationBundle" if language == "en" else "Bewerbungsmappe"
    name_slug = _slugify(full_name, max_len=28)
    if role_title:
        role_slug = _slugify(role_title, max_len=28)
        return f"{prefix}_{role_slug}_{name_slug}.{extension}"
    return f"{prefix}_{name_slug}.{extension}"


def bundle_application_pdfs(
    *,
    documents: list[tuple[str, bytes]],
    full_name: str,
    mode: ExportMode = "merged",
    role_title: str | None = None,
    language: str = "de",
    max_size_mb: float = 5.0,
    out_path: Path | None = None,
) -> BundledPDFResult:
    """Package application PDFs as either a merged Bewerbungsmappe.pdf or a separate-PDF ZIP.

    - `separate`: Recommended for modern ATS portals (Personio, Workday, SuccessFactors) that
      parse Anschreiben, Lebenslauf, and certificates in distinct upload slots.
    - `merged`: Standard German email / Mittelstand / university-chair `Bewerbungsmappe.pdf`
      ordered [Anschreiben -> Lebenslauf -> Attachments] with deflate compression & <5 MB check.
    """
    valid_docs = [(name, data) for name, data in documents if data]
    if not valid_docs:
        raise ValueError("At least one non-empty PDF document is required for bundling.")

    warnings: list[str] = []

    if mode == "separate":
        total_pages = 0
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname, data in valid_docs:
                doc = pymupdf.open(stream=data, filetype="pdf")
                try:
                    total_pages += len(doc)
                finally:
                    doc.close()
                zf.writestr(fname, data)
        payload = buf.getvalue()
        size_bytes = len(payload)
        size_mb = round(size_bytes / (1024 * 1024), 3)
        within_limit = size_mb <= max_size_mb
        if not within_limit:
            warnings.append(
                f"Bundle ZIP is {size_mb:.2f} MB "
                f"(exceeds typical {max_size_mb:.0f} MB portal limit)."
            )
        filename = build_mappe_filename(
            full_name, role_title=role_title, language=language, extension="zip"
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(payload)
        return BundledPDFResult(
            mode="separate",
            filename=filename,
            payload_bytes=payload,
            mime_type="application/zip",
            page_count=total_pages,
            size_bytes=size_bytes,
            size_mb=size_mb,
            within_size_limit=within_limit,
            warnings=warnings,
        )

    # Merged Bewerbungsmappe.pdf
    merged = pymupdf.open()
    try:
        for _, data in valid_docs:
            src = pymupdf.open(stream=data, filetype="pdf")
            try:
                merged.insert_pdf(src)
            finally:
                src.close()
        merged.set_metadata(
            {
                "title": f"{'Application' if language == 'en' else 'Bewerbung'} — {full_name}",
                "author": full_name,
            }
        )
        page_count = len(merged)
        payload = bytes(merged.tobytes(garbage=4, deflate=True))
    finally:
        merged.close()

    size_bytes = len(payload)
    size_mb = round(size_bytes / (1024 * 1024), 3)
    within_limit = size_mb <= max_size_mb
    if not within_limit:
        warnings.append(
            f"Merged Bewerbungsmappe.pdf is {size_mb:.2f} MB (exceeds {max_size_mb:.0f} MB "
            "German portal upload limit — compress scanned certificate PDFs before sending)."
        )

    filename = build_mappe_filename(
        full_name, role_title=role_title, language=language, extension="pdf"
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(payload)

    return BundledPDFResult(
        mode="merged",
        filename=filename,
        payload_bytes=payload,
        mime_type="application/pdf",
        page_count=page_count,
        size_bytes=size_bytes,
        size_mb=size_mb,
        within_size_limit=within_limit,
        warnings=warnings,
    )
