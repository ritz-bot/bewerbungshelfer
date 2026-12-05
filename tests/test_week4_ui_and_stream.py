"""Unit & headless Streamlit AppTest suite for Week-4 UI, streaming, and helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from app.ui_helpers import (
    SAMPLE_FLAWED_LETTER,
    build_presend_checklist,
    compute_match_summary,
    highlight_grounding_html,
    highlight_linter_html,
    load_starter_persona_choices,
    render_pdf_preview_png,
)
from bewerbung.checks.entity_grounding import check_entity_grounding
from bewerbung.checks.linter import lint_letter
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.cv_parser import load_structured_profile
from bewerbung.parsing.schemas import EvidenceMapping, FitReport, ParsedJD
from bewerbung.pipeline.writer import stream_writer, translate_letter_to_english
from bewerbung.render.compiler import compile_anschreiben_pdf


class _StreamOpenAI:
    def __init__(self, chunks: list[str], completion_text: str = "") -> None:
        self._chunks = chunks
        self._completion_text = completion_text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if kwargs.get("stream"):
            return (
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
                for c in self._chunks
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._completion_text))],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=60),
        )


def test_stream_writer_splits_plan_and_letter_channels_live() -> None:
    profile = load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))
    fit_report = FitReport(
        parsed_jd=ParsedJD(
            company="PfalzData GmbH",
            role_title="Werkstudent Backend Python",
            role_type="werkstudent",
            location="Kaiserslautern",
            language="de",
            tone="sie",
        ),
        overall_fit="strong",
        recommended_action="apply",
    )
    chunks = [
        "<pl",
        "an>- exp_1 FastAPI\n- proj_1 RAG</pl",
        "an>\n<le",
        "tter>die Stelle passt sehr gut zu ",
        "meinem Profil.</let",
        "ter>",
    ]
    fake_client = LLMClient(
        LLMConfig(model="qwen3.5:9b"),
        client=_StreamOpenAI(chunks),  # type: ignore[arg-type]
    )
    seen: list[tuple[str, str]] = []
    parsed, routed_ids = stream_writer(
        fit_report,
        profile,
        fake_client,
        on_event=lambda ch, txt: seen.append((ch, txt)),
    )

    plan_streamed = "".join(t for ch, t in seen if ch == "plan")
    letter_streamed = "".join(t for ch, t in seen if ch == "letter")
    assert "exp_1 FastAPI" in plan_streamed
    assert letter_streamed == "die Stelle passt sehr gut zu meinem Profil."
    assert parsed.letter_body == "die Stelle passt sehr gut zu meinem Profil."
    assert "student-permit-16b" in routed_ids


def test_translate_letter_to_english_helper() -> None:
    fake_client = LLMClient(
        LLMConfig(model="qwen3.5:9b"),
        client=_StreamOpenAI([], completion_text="Dear Prof. Schmidt, I am applying..."),  # type: ignore[arg-type]
    )
    out = translate_letter_to_english("Sehr geehrte Frau Professorin Schmidt, ...", fake_client)
    assert out.startswith("Dear Prof. Schmidt")


def test_ui_helpers_grounding_html_escapes_xss_and_highlights_claims() -> None:
    profile = load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))
    letter = "I built <script>alert(1)</script> services in Rust and SAP ABAP."
    report = check_entity_grounding(letter, profile)
    rendered = highlight_grounding_html(letter, report)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<mark " in rendered and "Rust</mark>" in rendered
    assert "SAP ABAP</mark>" in rendered


def test_ui_helpers_checklist_and_starter_personas() -> None:
    starters = load_starter_persona_choices()
    assert len(starters) == 3

    profile = next(iter(starters.values()))
    fit = FitReport(
        parsed_jd=ParsedJD(
            company="Test AG",
            role_title="Pflichtpraktikum ML",
            role_type="praktikum_pflicht",
            photo_explicitly_forbidden=True,
        ),
        overall_fit="strong",
        recommended_action="apply",
    )
    items = build_presend_checklist(fit, profile, page_count=1, has_grounding_flags=False)
    joined = " ".join(label for _, label in items)
    assert "NO photo" in joined
    assert "Pflichtpraktikum" in joined
    assert "16b" in joined

    # Sample flawed draft should reliably trigger multiple linter issues in Tab 3
    res = lint_letter(SAMPLE_FLAWED_LETTER, language="de", tone="sie", is_body_only=False)
    codes = {i.code for i in res.issues}
    expected_codes = {
        "PROF_DR_SALUTATION_ERROR",
        "CLICHE_DETECTED",
        "CLOSING_COMMA_ERROR",
        "OUTDATED_LAW_120_240",
    }
    assert expected_codes <= codes


def test_render_pdf_preview_png_and_inline_linter_highlights() -> None:
    profile = load_structured_profile(Path("eval/bakeoff/starter_personas.yaml"))
    jd = ParsedJD(company="PfalzData GmbH", role_title="Werkstudent AI", location="Kaiserslautern")
    compiled = compile_anschreiben_pdf(
        profile=profile,
        parsed_jd=jd,
        letter_body="die Stelle passt sehr gut zu meinem Informatikstudium.",
    )
    png = render_pdf_preview_png(compiled.pdf_bytes, dpi=100)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 5000

    xss_draft = "<script>x()</script>\n" + SAMPLE_FLAWED_LETTER
    res = lint_letter(xss_draft, language="de", tone="sie", is_body_only=False)
    annotated = highlight_linter_html(xss_draft, res.issues)
    assert "<script>" not in annotated
    assert "&lt;script&gt;" in annotated
    assert "<mark " in annotated
    assert "Mit freundlichen Grüßen,</mark>" in annotated

    fit = FitReport(
        parsed_jd=jd,
        evidence_map=[
            EvidenceMapping(requirement="Python", status="matched"),
            EvidenceMapping(requirement="Docker", status="partial"),
            EvidenceMapping(requirement="Kubernetes", status="gap"),
        ],
    )
    assert compute_match_summary(fit) == {"matched": 1, "partial": 1, "gap": 1, "total": 3}


def test_streamlit_app_boots_cleanly_in_headless_apptest() -> None:
    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit app raised an exception on boot: {at.exception}"
    assert len(at.tabs) == 4
