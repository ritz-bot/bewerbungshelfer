"""Bewerbungshelfer — Modern German Editorial Studio (Local-First Streamlit UI).

Layout:
- Clean Top Hero Bar with live privacy, profile, and target-role status pills.
- Decluttered Sidebar: LLM Backend/Privacy toggle, LanguageTool mode, Bavarian Grade Calculator.
- Tab 1 (Profile & Job Fit): 2-column workspace (CV Upload/ATS Check | JD Paste & Fit Triage).
- Tab 2 (Anschreiben Studio): Live 2-column studio (Left: stream/audit/edit | Right: live A4 PDF).
- Tab 3 (Bewerbungs-Check): Split-screen 0-LLM instant linter with inline issue highlights.
"""

from __future__ import annotations

import hashlib
import html
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app.ui_helpers import (
    SAMPLE_DE_JD,
    SAMPLE_FLAWED_LETTER,
    build_presend_checklist,
    compute_match_summary,
    highlight_grounding_html,
    highlight_linter_html,
    load_starter_persona_choices,
    render_pdf_preview_png,
)
from bewerbung import __version__
from bewerbung.checks.blockers import (
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.checks.entity_grounding import PARTIAL_CHECK_DISCLAIMER, check_entity_grounding
from bewerbung.checks.languagetool import LTMode
from bewerbung.checks.linter import lint_letter
from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.cv_parser import (
    extract_cv_text,
    load_structured_profile,
    parse_cv_to_profile,
)
from bewerbung.parsing.schemas import CandidateProfile, FitReport
from bewerbung.pipeline.critique import (
    TailoredBulletResult,
    audit_lebenslauf_deterministic,
    tailor_cv_bullets,
)
from bewerbung.pipeline.orchestrator import ApplicationPackage, finalize_letter_with_gate
from bewerbung.pipeline.triage import run_triage
from bewerbung.pipeline.writer import (
    resolve_target_language_and_tone,
    stream_writer,
    translate_letter_to_english,
)
from bewerbung.render.compiler import compile_anschreiben_pdf, compile_lebenslauf_pdf
from bewerbung.utils.grade_conversion import GRADE_PRESETS, convert_bavarian_grade
from bewerbung.utils.pdf_bundler import ExportMode, bundle_application_pdfs

st.set_page_config(
    page_title="Bewerbungshelfer — German Tech Application Studio",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

_STUDIO_CSS = """
<style>
  .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
  }
  .bh-hero {
    background: linear-gradient(135deg, #0F2540 0%, #1E3A5F 60%, #274C77 100%);
    color: #F8FAFC;
    padding: 1.25rem 1.6rem;
    border-radius: 14px;
    margin-bottom: 1.1rem;
    box-shadow: 0 8px 24px rgba(15, 37, 64, 0.14);
  }
  .bh-hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
  }
  .bh-hero h1 {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
  }
  .bh-hero-sub {
    margin: 0.25rem 0 0 0;
    font-size: 0.9rem;
    color: #CBD5E1;
  }
  .bh-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.75rem;
  }
  .bh-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.4;
  }
  .bh-pill-local { background: #DCFCE7; color: #166534; }
  .bh-pill-byok  { background: #FEF3C7; color: #92400E; }
  .bh-pill-info {
    background: rgba(255,255,255,0.14);
    color: #F1F5F9;
    border: 1px solid rgba(255,255,255,0.22);
  }
  .bh-pill-green { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
  .bh-pill-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
  .bh-pill-red   { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
  .bh-pill-slate { background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }

  .bh-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.9rem;
  }
  .bh-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #1E3A5F;
    margin: 0 0 0.55rem 0;
  }
  .bh-doc-canvas {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 1.25rem 1.35rem;
    color: #0F172A;
    font-size: 0.92rem;
    line-height: 1.65;
    box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .bh-paper-caption {
    font-size: 0.78rem;
    color: #64748B;
    text-align: center;
    margin-top: 0.45rem;
  }
  .bh-skill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.45rem;
  }
  div[data-testid="stImage"] img {
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    box-shadow: 0 14px 36px rgba(15, 23, 42, 0.14);
  }
  div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    font-size: 0.95rem;
    padding: 0.6rem 1.1rem;
  }
</style>
"""


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "profile": None,
        "cv_extraction": None,
        "fit_report": None,
        "jd_text": "",
        "selected_focus": [],
        "user_notes": "",
        "app_package": None,
        "en_translation": "",
        "check_draft": "",
        "studio_view": "Fact-Check Audit",
        "tailored_bullets": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _pill(label: str, variant: str = "slate") -> str:
    return f'<span class="bh-pill bh-pill-{variant}">{html.escape(label)}</span>'


def _render_hero_header(backend_label: str, is_local: bool, is_external: bool) -> None:
    profile: CandidateProfile | None = st.session_state.get("profile")
    fit_report: FitReport | None = st.session_state.get("fit_report")

    if is_local:
        privacy_pill = _pill(f"🔒 100% Local · {backend_label}", "local")
    elif is_external:
        privacy_pill = _pill(f"☁️ External BYOK · {backend_label}", "byok")
    else:
        privacy_pill = _pill("⚡ 0-LLM Offline Mode", "local")

    profile_pill = (
        _pill(
            f"👤 {profile.full_name} · {profile.city} · DE {profile.german_level} · "
            f"{profile.permit_type}",
            "info",
        )
        if profile is not None
        else _pill("👤 No CV loaded yet", "info")
    )

    if fit_report is not None:
        jd = fit_report.parsed_jd
        target_pill = _pill(
            f"🎯 {jd.company} · {jd.role_type} · {fit_report.overall_fit.upper()} FIT",
            "info",
        )
    else:
        target_pill = _pill("🎯 Paste a JD in Tab 1 to start", "info")

    st.markdown(
        f"""
        <div class="bh-hero">
          <div class="bh-hero-top">
            <div>
              <h1>📄 Bewerbungshelfer Studio</h1>
              <p class="bh-hero-sub">
                Local-first DIN 5008 German applications · Werkstudent · Praktikum · HiWi · Junior
              </p>
            </div>
            <div>{_pill(f"v{__version__} · Apache-2.0", "info")}</div>
          </div>
          <div class="bh-pills">{privacy_pill}{profile_pill}{target_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_sidebar() -> tuple[LLMClient | None, LTMode, str, bool, bool]:
    """Decluttered sidebar: only Settings (Privacy/LLM, LanguageTool) & Grade Calculator."""
    st.sidebar.markdown("### ⚙️ Studio Settings")

    backend_mode = st.sidebar.radio(
        "Inference Mode",
        ["Local Ollama (Private)", "External BYOK API", "0-LLM Tools Only"],
        index=0,
    )

    llm_client: LLMClient | None = None
    backend_label = "Offline"
    is_local = False
    is_external = False

    if backend_mode == "Local Ollama (Private)":
        is_local = True
        base_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434/v1")
        model_choice = st.sidebar.selectbox(
            "Model",
            ["qwen3.5:9b", "qwen3.5:4b", "gemma4:e4b", "Custom..."],
            index=0,
        )
        model_name = (
            st.sidebar.text_input("Custom model", value="qwen3.5:9b")
            if model_choice == "Custom..."
            else model_choice
        )
        backend_label = model_name
        llm_client = LLMClient(LLMConfig(base_url=base_url, api_key="ollama", model=model_name))
        st.sidebar.success("Private mode: CV & JDs stay strictly on your laptop.")
    elif backend_mode == "External BYOK API":
        is_external = True
        st.sidebar.warning(
            "Your CV & JD will be sent to this external provider. Keys stay in memory only."
        )
        base_url = st.sidebar.text_input("Base URL", value="https://openrouter.ai/api/v1")
        api_key = st.sidebar.text_input("API Key (BYOK)", type="password", value="")
        model_name = st.sidebar.text_input("Model ID", value="qwen/qwen3.5-9b")
        backend_label = model_name
        if api_key.strip():
            llm_client = LLMClient(
                LLMConfig(
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                    model=model_name.strip(),
                )
            )
    else:
        st.sidebar.info(
            "0-LLM Mode: ATS CV Check, Grade Calculator & Bewerbungs-Check work offline."
        )

    lt_mode: LTMode = st.sidebar.selectbox(
        "LanguageTool Grammar",
        ["off", "docker", "public_api"],
        index=0,
        help="off = private default; docker = localhost:8010; public_api = external API.",
    )
    if lt_mode == "public_api":
        st.sidebar.warning("Public API sends draft text to api.languagetool.org.")

    st.sidebar.divider()

    # Compact 0-LLM Modified Bavarian Grade Calculator
    st.sidebar.markdown("### 🎓 Bavarian Grade Converter")
    presets_by_label = {p.label: p for p in GRADE_PRESETS}
    preset_key = st.sidebar.selectbox(
        "System Preset",
        ["Custom (manual N_min & N_max)", *presets_by_label.keys()],
        index=0,
    )
    if preset_key in presets_by_label:
        p_info = presets_by_label[preset_key]
        default_max = float(p_info.n_max)
        default_min = float(p_info.n_min_suggestion)
        st.sidebar.caption(p_info.note)
    else:
        default_max = 10.0
        default_min = 5.0

    c_a, c_b = st.sidebar.columns(2)
    n_max = c_a.number_input("Best (N_max)", value=default_max, step=0.1)
    n_min = c_b.number_input("Pass (N_min)", value=default_min, step=0.1)
    score = st.sidebar.number_input("Your Score (N_d)", value=min(8.0, n_max), step=0.1)
    try:
        g_res = convert_bavarian_grade(score, n_max=n_max, n_min=n_min)
        st.sidebar.metric(
            "German Grade (approx.)",
            f"{g_res.german_formatted} · {g_res.classification_de}",
        )
        st.sidebar.caption(g_res.disclaimer)
    except ValueError as exc:
        st.sidebar.error(str(exc))

    return llm_client, lt_mode, backend_label, is_local, is_external


def _render_cv_panel(llm_client: LLMClient | None) -> None:
    st.markdown(
        '<div class="bh-card-title">Step 1 · Candidate CV & ATS Check</div>',
        unsafe_allow_html=True,
    )
    cv_mode = st.segmented_control(
        "CV Source",
        ["Upload File", "Paste Text", "Demo Persona"],
        default="Upload File",
        label_visibility="collapsed",
    )

    if cv_mode == "Upload File" or cv_mode is None:
        uploaded = st.file_uploader(
            "Drop your CV PDF, YAML, or JSON",
            type=["pdf", "yaml", "yml", "json"],
        )
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)

            if suffix in {".yaml", ".yml", ".json"}:
                try:
                    profile = load_structured_profile(tmp_path)
                    st.session_state["profile"] = profile
                    st.session_state["cv_extraction"] = None
                    st.success(f"Loaded structured profile: **{profile.full_name}**")
                except Exception as exc:
                    st.error(f"Invalid profile file: {exc}")
            else:
                ext = extract_cv_text(tmp_path)
                st.session_state["cv_extraction"] = ext
                badge = (
                    _pill(f"ATS OK · {ext.page_count}p · {ext.char_count} chars", "green")
                    if ext.ats_ok
                    else _pill(f"ATS Warnings · {ext.page_count}p", "amber")
                )
                st.markdown(badge, unsafe_allow_html=True)
                for w in ext.ats_warnings:
                    st.warning(w)
                with st.expander("Preview ATS Extracted Text & PDF Links"):
                    st.text(ext.raw_text[:2000])

                if st.button(
                    "Extract Verified Profile (Call 0 · SHA-256 Cached)",
                    type="primary",
                    use_container_width=True,
                ):
                    if llm_client is None:
                        st.error("Select Local Ollama or enter a BYOK API key in the sidebar.")
                    else:
                        with st.spinner("Parsing CV PDF into CandidateProfile JSON..."):
                            try:
                                profile, _, from_cache = parse_cv_to_profile(tmp_path, llm_client)
                                st.session_state["profile"] = profile
                                tag = "instant SHA-256 cache" if from_cache else "Call 0"
                                st.success(f"Profile ready: **{profile.full_name}** ({tag})")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"CV parse failed: {exc}")

    elif cv_mode == "Paste Text":
        pasted = st.text_area("Paste plain-text CV", height=160, placeholder="Education, skills...")
        if st.button(
            "Parse Pasted CV (Call 0)",
            type="primary",
            disabled=not pasted.strip(),
            use_container_width=True,
        ):
            if llm_client is None:
                st.error("Select Local Ollama or BYOK API key first.")
            else:
                with tempfile.NamedTemporaryFile(
                    "w", delete=False, suffix=".txt", encoding="utf-8"
                ) as tmp:
                    tmp.write(pasted)
                    tmp_path = Path(tmp.name)
                with st.spinner("Parsing pasted CV..."):
                    try:
                        profile, ext, _ = parse_cv_to_profile(tmp_path, llm_client)
                        st.session_state["profile"] = profile
                        st.session_state["cv_extraction"] = ext
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Parse failed: {exc}")

    else:
        starters = load_starter_persona_choices()
        if starters:
            choice = st.selectbox("Built-in Demo Persona", list(starters.keys()))
            if st.button("Load Demo Persona", type="primary", use_container_width=True):
                st.session_state["profile"] = starters[choice]
                st.session_state["cv_extraction"] = None
                st.rerun()

    # Active Profile Card
    profile: CandidateProfile | None = st.session_state.get("profile")
    if profile is not None:
        skills_html = "".join(_pill(s, "slate") for s in profile.skills[:12])
        de_variant = "amber" if profile.german_level in {"A1", "A2"} else "green"
        st.markdown(
            f"""
            <div class="bh-card">
              <div class="bh-card-title">✅ Active Profile: {html.escape(profile.full_name)}</div>
              <div>
                {_pill(profile.city, "slate")}
                {_pill(f"DE: {profile.german_level}", de_variant)}
                {_pill(f"EN: {profile.english_level}", "green")}
                {_pill(profile.permit_type, "slate")}
              </div>
              <div class="bh-skill-wrap">{skills_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Inspect / Edit Verified Profile JSON"):
            edited = st.text_area(
                "Single source of truth for fact grounding",
                value=profile.model_dump_json(indent=2),
                height=220,
                key="profile_json_editor",
            )
            if st.button("Save Profile Edits"):
                try:
                    st.session_state["profile"] = CandidateProfile.model_validate_json(edited)
                    st.success("Profile updated.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Validation error: {exc}")


def _render_triage_panel(llm_client: LLMClient | None) -> None:
    top_l, top_r = st.columns([3, 1.3])
    top_l.markdown(
        '<div class="bh-card-title">Step 2 · Job Posting & Fit Triage</div>',
        unsafe_allow_html=True,
    )
    if top_r.button("Load Sample KL JD", use_container_width=True):
        st.session_state["jd_text"] = SAMPLE_DE_JD
        st.rerun()

    jd_text = st.text_area(
        "Job Description (German or English)",
        value=st.session_state.get("jd_text", ""),
        height=200,
        placeholder="Paste the complete German or English tech job description...",
        label_visibility="collapsed",
    )
    st.session_state["jd_text"] = jd_text

    profile: CandidateProfile | None = st.session_state.get("profile")

    # Instant 0-LLM Pre-Scan Pills
    if jd_text.strip():
        det_lang = detect_language(jd_text)
        det_tone = detect_tone(jd_text, det_lang)
        det_photo = detect_photo_forbidden(jd_text)
        photo_label = "NO PHOTO REQUIRED" if det_photo else "Photo Optional (AGG)"
        photo_var = "amber" if det_photo else "slate"
        pills = [
            _pill(f"Lang: {det_lang.upper()}", "slate"),
            _pill(f"Tone: {det_tone}", "slate"),
            _pill(photo_label, photo_var),
        ]
        if profile is not None:
            det_blockers = scan_hard_blockers(jd_text, profile)
            if det_blockers:
                pills.append(_pill(f"{len(det_blockers)} Blocker/Warning(s)", "red"))
            else:
                pills.append(_pill("0 Instant Blockers", "green"))
        st.markdown(f'<div class="bh-pills">{"".join(pills)}</div>', unsafe_allow_html=True)
        if profile is not None:
            for b in scan_hard_blockers(jd_text, profile):
                if b.severity == "hard":
                    st.error(f"**[{b.code}]** {b.message}")
                else:
                    st.warning(f"**[{b.code}]** {b.message}")

    st.markdown("")
    if st.button(
        "Analyze Fit & Match Evidence (Call 1)",
        type="primary",
        disabled=not jd_text.strip(),
        use_container_width=True,
    ):
        if profile is None:
            st.error("Load or extract your CV profile in Step 1 first.")
        elif llm_client is None:
            st.error("Select Local Ollama or enter a BYOK API key in the sidebar.")
        else:
            with st.spinner("Running Call 1 (structured JD parsing & requirement matching)..."):
                try:
                    fit_report, resp = run_triage(jd_text, profile, llm_client)
                    st.session_state["fit_report"] = fit_report
                    st.session_state["app_package"] = None
                    st.session_state["en_translation"] = ""
                    st.success(f"Fit report ready in {resp.latency_s:.1f}s.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Triage failed: {exc}")

    fit_report: FitReport | None = st.session_state.get("fit_report")
    if fit_report is None:
        return

    jd = fit_report.parsed_jd
    counts = compute_match_summary(fit_report)
    fit_variant = {
        "strong": "green",
        "moderate": "amber",
        "weak": "amber",
        "blocked": "red",
    }.get(fit_report.overall_fit, "slate")

    st.markdown(
        f"""
        <div class="bh-card">
          <div class="bh-card-title">{html.escape(jd.role_title)} @ {html.escape(jd.company)}</div>
          <div class="bh-pills">
            {_pill(f"FIT: {fit_report.overall_fit.upper()}", fit_variant)}
            {_pill(f"Action: {fit_report.recommended_action}", "slate")}
            {_pill(f"Matched {counts['matched']}/{counts['total']}", "green")}
            {_pill(f"Partial {counts['partial']}", "amber")}
            {_pill(f"Gaps {counts['gap']}", "red" if counts["gap"] else "slate")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if jd.hard_blockers:
        for b in jd.hard_blockers:
            if b.severity == "hard":
                st.error(f"**[{b.code}]** {b.message}")
            else:
                st.warning(f"**[{b.code}]** {b.message}")

    with st.expander("Focus Checkpoints & Optional Notes (feeds Tab 2)", expanded=True):
        selected: list[str] = []
        for idx, ev in enumerate(fit_report.evidence_map):
            icon = {"matched": "🟢", "partial": "🟡", "gap": "🔴"}.get(ev.status, "⚪")
            key = f"ev_{idx}_{hashlib.md5(ev.requirement.encode()).hexdigest()[:6]}"
            if st.checkbox(
                f"{icon} **{ev.requirement}** — _{ev.evidence_note}_",
                value=ev.status in {"matched", "partial"},
                key=key,
            ):
                selected.append(ev.requirement)
        st.session_state["selected_focus"] = selected
        st.session_state["user_notes"] = st.text_input(
            "Custom note (e.g. highlight thesis, confirm Munich relocation)",
            value=st.session_state.get("user_notes", ""),
        )
    st.info(
        "Next → Open **Tab 2 · Anschreiben Studio** to generate & preview your 1-page PDF."
    )


def _render_tab_workspace(llm_client: LLMClient | None) -> None:
    col_cv, col_jd = st.columns([1, 1.25], gap="large")
    with col_cv:
        _render_cv_panel(llm_client)
    with col_jd:
        _render_triage_panel(llm_client)


def _render_tab_studio(llm_client: LLMClient | None, lt_mode: LTMode) -> None:
    profile: CandidateProfile | None = st.session_state.get("profile")
    fit_report: FitReport | None = st.session_state.get("fit_report")

    if profile is None or fit_report is None:
        st.markdown(
            """
            <div class="bh-card">
              <div class="bh-card-title">Ready to craft your 1-page DIN 5008 Anschreiben</div>
              <p style="margin:0;color:#475569;">
                First load your CV (or a Demo Persona) and analyze a Job Description in
                <strong>Tab 1 · Profile &amp; Job Fit</strong>. Then return here for live streaming
                and real-time A4 DIN 5008 PDF preview.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    target_lang, target_tone = resolve_target_language_and_tone(fit_report)

    focus_list: list[str] = st.session_state.get("selected_focus") or []
    extra_notes = str(st.session_state.get("user_notes") or "").strip()
    combined_notes = ""
    if focus_list:
        combined_notes += "Prioritize these confirmed requirements: " + "; ".join(focus_list[:6])
    if extra_notes:
        combined_notes = f"{combined_notes}\n{extra_notes}".strip()

    left_col, right_col = st.columns([1.08, 0.92], gap="large")

    with left_col:
        gen_clicked = st.button(
            f"✨ Generate 1-Page DIN 5008 Letter ({target_lang.upper()} · {target_tone})",
            type="primary",
            use_container_width=True,
        )
        if gen_clicked:
            if llm_client is None:
                st.error("Select Local Ollama or enter a BYOK API key in the sidebar.")
            else:
                t0 = time.perf_counter()
                plan_exp = st.expander("Live Model Plan (<plan>)", expanded=False)
                plan_box = plan_exp.empty()
                letter_box = st.empty()
                plan_buf: list[str] = []
                letter_buf: list[str] = []

                def _on_event(channel: str, chunk: str) -> None:
                    if channel == "plan":
                        plan_buf.append(chunk)
                        plan_box.markdown("".join(plan_buf))
                    elif channel == "letter":
                        letter_buf.append(chunk)
                        letter_box.markdown("".join(letter_buf))

                try:
                    with st.spinner("Streaming Call 2 (<plan> + <letter>)..."):
                        plan_letter, routed_ids = stream_writer(
                            fit_report,
                            profile,
                            llm_client,
                            on_event=_on_event,
                            user_notes=combined_notes,
                        )
                    with st.spinner("Running Deterministic Gate + Offline Typst Compiler..."):
                        pkg = finalize_letter_with_gate(
                            fit_report=fit_report,
                            plan_text=plan_letter.plan_text,
                            raw_letter_body=plan_letter.letter_body,
                            profile=profile,
                            llm_client=llm_client,
                            routed_kb_ids=routed_ids,
                            lt_mode=lt_mode,
                            started_at=t0,
                        )
                    st.session_state["app_package"] = pkg
                    st.session_state["en_translation"] = ""
                    letter_box.empty()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")

        pkg: ApplicationPackage | None = st.session_state.get("app_package")
        if pkg is None:
            st.caption("Click **Generate** above to stream your draft and render a live A4 PDF.")
            return

        # Gate status pills
        gate_pill = _pill(
            "GATE: PASS" if pkg.gate_result.passed else "GATE: NEEDS REVIEW",
            "green" if pkg.gate_result.passed else "amber",
        )
        page_pill = _pill(
            f"Pages: {pkg.compiled_pdf.page_count}",
            "green" if pkg.compiled_pdf.page_count == 1 else "red",
        )
        stats_html = (
            f"{gate_pill}"
            f"{_pill(f'{pkg.gate_result.word_count} words', 'slate')}"
            f"{page_pill}"
            f"{_pill(f'{pkg.llm_calls_made} calls · {pkg.total_latency_s:.1f}s', 'slate')}"
        )
        st.markdown(f'<div class="bh-pills">{stats_html}</div>', unsafe_allow_html=True)

        if pkg.gate_result.issues:
            for issue in pkg.gate_result.issues:
                if issue.severity == "error":
                    st.error(f"**[{issue.code}]** {issue.message}")
                else:
                    st.warning(f"**[{issue.code}]** {issue.message}")

        view_modes = ["Fact-Check Audit", "Edit & Live Re-Compile", "ATS Copy"]
        if target_lang == "de":
            view_modes.append("English Verify")

        active_view = st.segmented_control(
            "Studio View",
            view_modes,
            default=view_modes[0],
            label_visibility="collapsed",
        )

        if active_view == "Fact-Check Audit" or active_view is None:
            st.caption(f"⚠️ **{PARTIAL_CHECK_DISCLAIMER}**")
            highlighted = highlight_grounding_html(
                pkg.compiled_pdf.plain_text_letter, pkg.grounding_report
            )
            st.markdown(f'<div class="bh-doc-canvas">{highlighted}</div>', unsafe_allow_html=True)

        elif active_view == "Edit & Live Re-Compile":
            st.caption(
                "Edit any sentence below — re-compiling updates the A4 PDF in <100 ms (0 LLM)."
            )
            edited_body = st.text_area(
                "Letter Body Paragraphs",
                value=pkg.letter_body,
                height=340,
                label_visibility="collapsed",
            )
            if st.button(
                "⚡ Re-Compile 1-Page DIN 5008 PDF (<100 ms)",
                type="primary",
                use_container_width=True,
            ):
                recompiled = compile_anschreiben_pdf(
                    profile=profile,
                    parsed_jd=fit_report.parsed_jd,
                    letter_body=edited_body,
                    target_language=target_lang,
                )
                re_lint = lint_letter(
                    edited_body,
                    language=target_lang,
                    tone=target_tone,
                    is_body_only=True,
                )
                re_ground = check_entity_grounding(edited_body, profile)
                pkg.letter_body = edited_body
                pkg.compiled_pdf = recompiled
                pkg.grounding_report = re_ground
                pkg.gate_result.word_count = re_lint.word_count
                pkg.gate_result.page_count = recompiled.page_count
                pkg.gate_result.issues = [*re_lint.issues, *re_ground.to_gate_issues()]
                pkg.gate_result.passed = recompiled.is_one_page and not any(
                    i.severity == "error" for i in pkg.gate_result.issues
                )
                st.session_state["app_package"] = pkg
                st.rerun()

        elif active_view == "ATS Copy":
            st.caption("Copy clean plain text for Personio / Workday / StepStone forms:")
            st.code(pkg.compiled_pdf.plain_text_letter, language=None)

        elif active_view == "English Verify":
            if st.button(
                "🌐 Translate German Letter → English",
                type="primary",
                use_container_width=True,
            ):
                if llm_client is None:
                    st.error("Select Local Ollama or BYOK API key first.")
                else:
                    with st.spinner("Translating faithfully to English..."):
                        st.session_state["en_translation"] = translate_letter_to_english(
                            pkg.compiled_pdf.plain_text_letter, llm_client
                        )
            if st.session_state.get("en_translation"):
                safe_tr = html.escape(st.session_state["en_translation"]).replace("\n", "<br>")
                st.markdown(f'<div class="bh-doc-canvas">{safe_tr}</div>', unsafe_allow_html=True)
            else:
                st.info("Click above to verify your German letter word-for-word in English.")

        with st.expander("🧠 Model Plan (<plan>) & Routed KB Norms", expanded=False):
            st.markdown(pkg.plan_text or "_No plan captured._")
            kb_pills = "".join(_pill(doc_id, "slate") for doc_id in pkg.routed_kb_ids)
            st.markdown(f'<div class="bh-skill-wrap">{kb_pills}</div>', unsafe_allow_html=True)

        with st.expander("✅ Pre-Send Checklist", expanded=True):
            checklist = build_presend_checklist(
                fit_report,
                profile,
                page_count=pkg.compiled_pdf.page_count,
                has_grounding_flags=not pkg.grounding_report.passed,
            )
            for ok, label in checklist:
                st.markdown(f"{'✅' if ok else '⚠️'} {label}")

    with right_col:
        pkg = st.session_state.get("app_package")
        if pkg is None:
            st.markdown(
                """
                <div class="bh-card" style="min-height:520px;display:flex;align-items:center;
                     justify-content:center;text-align:center;color:#64748B;">
                  <div>
                    <div style="font-size:2.4rem;margin-bottom:0.5rem;">📄</div>
                    <div style="font-weight:700;color:#1E3A5F;font-size:1rem;">
                      Live A4 DIN 5008 Preview
                    </div>
                    <div style="font-size:0.86rem;margin-top:0.3rem;">
                      Your rendered 1-page Typst PDF with bundled Inter typography &amp; fold marks
                      will appear right here.
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            dl1, dl2 = st.columns([1.4, 1])
            dl1.download_button(
                label="⬇️ Download 1-Page DIN 5008 PDF",
                data=pkg.compiled_pdf.pdf_bytes,
                file_name=pkg.compiled_pdf.filename,
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
            dl2.download_button(
                label="⬇️ Plain Text (.txt)",
                data=pkg.compiled_pdf.plain_text_letter.encode("utf-8"),
                file_name=f"{Path(pkg.compiled_pdf.filename).stem}.txt",
                mime="text/plain",
                use_container_width=True,
            )
            png_bytes = render_pdf_preview_png(pkg.compiled_pdf.pdf_bytes, dpi=150)
            if png_bytes:
                st.image(png_bytes, use_container_width=True)
                st.markdown(
                    f'<div class="bh-paper-caption">'
                    f"DIN 5008 Form B · A4 · Page 1 of {pkg.compiled_pdf.page_count} · "
                    f"{html.escape(pkg.compiled_pdf.filename)}</div>",
                    unsafe_allow_html=True,
                )


def _render_tab_check() -> None:
    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        h_l, h_r = st.columns([2.2, 1.3])
        h_l.markdown(
            '<div class="bh-card-title">Bewerbungs-Check · Instant 0-LLM Linter</div>',
            unsafe_allow_html=True,
        )
        if h_r.button("Load Sample Flawed Draft", use_container_width=True):
            st.session_state["check_draft"] = SAMPLE_FLAWED_LETTER
            st.rerun()

        c1, c2, c3 = st.columns([1, 1.3, 1.1])
        lang = c1.selectbox("Language", ["de", "en"], index=0)
        tone = c2.selectbox(
            "Register",
            ["sie", "du", "english_formal", "english_casual"],
            index=0 if lang == "de" else 2,
        )
        body_only = c3.checkbox("Body only", value=False)

        draft = st.text_area(
            "Paste any Anschreiben or Cover Letter",
            value=st.session_state.get("check_draft", ""),
            height=300,
            placeholder="Sehr geehrte Frau Professorin Schmidt,\n\ndie Stelle...",
            label_visibility="collapsed",
        )
        st.session_state["check_draft"] = draft

    with right_col:
        st.markdown(
            '<div class="bh-card-title">Live Audit Scorecard & Inline Highlights</div>',
            unsafe_allow_html=True,
        )
        if not draft.strip():
            st.markdown(
                """
                <div class="bh-card" style="color:#64748B;">
                  Paste any German or English cover letter on the left (or click
                  <strong>Load Sample Flawed Draft</strong>) for instant offline auditing —
                  zero API key or Ollama required.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        res = lint_letter(draft, language=lang, tone=tone, is_body_only=body_only)  # type: ignore[arg-type]
        err_n = sum(1 for i in res.issues if i.severity == "error")
        warn_n = sum(1 for i in res.issues if i.severity == "warning")

        status_label = "PASS ✅" if res.passed else f"{err_n} ERROR(S) ❌"
        status_var = "green" if res.passed else "red"
        pills = (
            _pill(status_label, status_var)
            + _pill(f"{warn_n} Warning(s)", "amber" if warn_n else "slate")
            + _pill(f"{res.word_count} words", "slate")
        )
        st.markdown(f'<div class="bh-pills">{pills}</div>', unsafe_allow_html=True)

        inline_html = highlight_linter_html(draft, res.issues)
        st.markdown(f'<div class="bh-doc-canvas">{inline_html}</div>', unsafe_allow_html=True)
        st.markdown("")

        if not res.issues:
            st.success("Zero norm, cliché, salutation, register, or outdated-law violations!")
        else:
            for issue in res.issues:
                if issue.severity == "error":
                    st.error(f"**[{issue.code}]** {issue.message}")
                else:
                    st.warning(f"**[{issue.code}]** {issue.message}")

        profile: CandidateProfile | None = st.session_state.get("profile")
        if profile is not None:
            g = check_entity_grounding(draft, profile)
            st.caption(f"⚠️ Partial Grounding vs {profile.full_name}: {g.disclaimer}")
            if g.passed:
                st.success(
                    "No ungrounded tech skills, percentages, or inflated CEFR levels detected."
                )
            else:
                for claim in g.unsupported_claims:
                    st.error(f"**[{claim.category.upper()}]** `{claim.claim}` — {claim.message}")


def _render_tab_lebenslauf(llm_client: LLMClient | None) -> None:
    profile: CandidateProfile | None = st.session_state.get("profile")
    if profile is None:
        st.markdown(
            """
            <div class="bh-card">
              <div class="bh-card-title">Lebenslauf &amp; ATS CV Studio</div>
              <p style="margin:0;color:#475569;">
                Load your CV (or a Demo Persona) in <strong>Tab 1 · Profile &amp; Job Fit</strong>
                to run the 0-LLM German Lebenslauf audit, tailor bullets to a JD with zero
                invented skills, export a single-column ATS Typst CV, and bundle
                <code>Bewerbungsmappe.pdf</code>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    fit_report: FitReport | None = st.session_state.get("fit_report")
    cv_ext = st.session_state.get("cv_extraction")
    raw_cv_text = cv_ext.raw_text if cv_ext is not None else ""
    photo_forbid = bool(fit_report and fit_report.parsed_jd.photo_explicitly_forbidden)

    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        # 1. Zero-LLM German Lebenslauf Norms Audit
        st.markdown(
            '<div class="bh-card-title">1 · German Lebenslauf Audit (0-LLM)</div>',
            unsafe_allow_html=True,
        )
        audit = audit_lebenslauf_deterministic(
            profile, raw_cv_text=raw_cv_text, photo_forbidden=photo_forbid
        )
        audit_pills = _pill(
            "AUDIT PASS ✅" if audit.passed else "ACTION NEEDED ⚠️",
            "green" if audit.passed else "amber",
        ) + _pill(f"{len(audit.findings)} Finding(s)", "slate")
        st.markdown(f'<div class="bh-pills">{audit_pills}</div>', unsafe_allow_html=True)

        if not audit.findings:
            st.success("No timeline gaps (>3 mo), home-country leaks, or missing portfolio links!")
        else:
            for f in audit.findings:
                msg = f"**[{f.code}]** {f.message} — _{f.suggested_fix}_"
                if f.severity == "high":
                    st.error(msg)
                elif f.severity == "medium":
                    st.warning(msg)
                else:
                    st.info(msg)

        st.divider()

        # 2. JD-Grounded Bullet Tailoring (Optional LLM + Deterministic Grounding Guard)
        st.markdown(
            '<div class="bh-card-title">2 · Grounded CV Bullet Tailoring (0 Invented Skills)</div>',
            unsafe_allow_html=True,
        )
        jd_text = str(st.session_state.get("jd_text") or "").strip()
        cv_lang = st.segmented_control(
            "CV Language",
            ["de", "en"],
            default="en" if (fit_report and fit_report.parsed_jd.language == "en") else "de",
            label_visibility="collapsed",
        )
        lang_val = "en" if cv_lang == "en" else "de"
        headline = st.text_input(
            "Optional 1-Line CV Headline",
            value="",
            placeholder="e.g. M.Sc. Computer Science · Python, FastAPI, Docker & Applied AI",
        )

        if st.button(
            "✨ Tailor Existing CV Bullets to Tab-1 JD",
            disabled=not jd_text,
            use_container_width=True,
        ):
            if llm_client is None:
                st.error("Select Local Ollama or enter a BYOK API key in the sidebar.")
            else:
                with st.spinner("Tailoring bullets with deterministic anti-hallucination guard..."):
                    try:
                        tailored, _ = tailor_cv_bullets(
                            profile=profile,
                            jd_text=jd_text,
                            llm_client=llm_client,
                            language=lang_val,
                        )
                        st.session_state["tailored_bullets"] = tailored
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Bullet tailoring failed: {exc}")

        tailored_list: list[TailoredBulletResult] = st.session_state.get("tailored_bullets") or []
        use_tailored = False
        if tailored_list:
            use_tailored = st.checkbox(
                "Apply grounded tailored bullets to compiled ATS CV PDF", value=True
            )
            with st.expander("Review Grounded Bullet Diff", expanded=True):
                for item in tailored_list:
                    st.markdown(f"**{item.item_id}**")
                    for b in item.tailored_bullets:
                        st.markdown(f"- {b}")
                    for blocked in item.rejected_for_grounding:
                        st.warning(f"Blocked ungrounded rewrite: {blocked}")

        tailored_map = (
            {item.item_id: item.tailored_bullets for item in tailored_list}
            if use_tailored
            else None
        )
        compiled_cv = compile_lebenslauf_pdf(
            profile=profile,
            language=lang_val,
            headline=headline,
            tailored_bullets_by_id=tailored_map,
        )

        st.divider()

        # 3. Bewerbungsmappe Bundler (Separate ATS ZIP vs Merged <5 MB PDF)
        st.markdown(
            '<div class="bh-card-title">3 · Export &amp; Bewerbungsmappe Bundler</div>',
            unsafe_allow_html=True,
        )
        export_choice = st.radio(
            "Portal Export Mode",
            [
                "Separate ATS PDFs (ZIP — recommended for Personio / Workday)",
                "Merged Bewerbungsmappe.pdf (<5 MB — email / Mittelstand / Chair)",
            ],
            index=0,
        )
        export_mode: ExportMode = "separate" if export_choice.startswith("Separate") else "merged"
        extra_files = st.file_uploader(
            "Optional Attachments (Immatrikulationsbescheinigung, Notenspiegel, Zeugnisse)",
            type=["pdf"],
            accept_multiple_files=True,
        )

        bundle_docs: list[tuple[str, bytes]] = []
        pkg: ApplicationPackage | None = st.session_state.get("app_package")
        if pkg is not None:
            bundle_docs.append((pkg.compiled_pdf.filename, pkg.compiled_pdf.pdf_bytes))
        bundle_docs.append((compiled_cv.filename, compiled_cv.pdf_bytes))
        for ef in extra_files or []:
            bundle_docs.append((ef.name, ef.getvalue()))

        role_title = fit_report.parsed_jd.role_title if fit_report else None
        bundled = bundle_application_pdfs(
            documents=bundle_docs,
            full_name=profile.full_name,
            mode=export_mode,
            role_title=role_title,
            language=lang_val,
        )
        size_pill = _pill(
            f"{bundled.size_mb:.2f} MB · {bundled.page_count}p",
            "green" if bundled.within_size_limit else "red",
        )
        inc_label = "Anschreiben + CV" if pkg is not None else "CV only (generate letter in Tab 2)"
        st.markdown(
            f'<div class="bh-pills">{size_pill}{_pill(inc_label, "slate")}</div>',
            unsafe_allow_html=True,
        )
        for warn in bundled.warnings:
            st.warning(warn)
        st.download_button(
            label=f"📦 Download {bundled.filename}",
            data=bundled.payload_bytes,
            file_name=bundled.filename,
            mime=bundled.mime_type,
            type="primary",
            use_container_width=True,
        )

    with right_col:
        ats_pill = _pill(
            f"100% ATS Single-Column · {compiled_cv.page_count}p",
            "green" if compiled_cv.page_count <= 2 else "amber",
        )
        st.markdown(
            f'<div class="bh-card-title">Live ATS Typst Lebenslauf Preview</div>'
            f'<div class="bh-pills">{ats_pill}{_pill(compiled_cv.filename, "slate")}</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            label=f"⬇️ Download ATS Lebenslauf ({compiled_cv.page_count}p PDF)",
            data=compiled_cv.pdf_bytes,
            file_name=compiled_cv.filename,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
        png_bytes = render_pdf_preview_png(compiled_cv.pdf_bytes, dpi=150)
        if png_bytes:
            st.image(png_bytes, use_container_width=True)
            st.markdown(
                f'<div class="bh-paper-caption">'
                f"Single-Column ATS Typst CV · Page 1 of {compiled_cv.page_count} · "
                f"Bundled OFL Inter</div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    _init_session_state()
    st.markdown(_STUDIO_CSS, unsafe_allow_html=True)
    llm_client, lt_mode, backend_label, is_local, is_external = _build_sidebar()
    _render_hero_header(backend_label, is_local, is_external)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1 · Profile & Job Fit",
            "2 · Anschreiben Studio & Live PDF",
            "3 · Bewerbungs-Check (0-LLM)",
            "4 · Lebenslauf & ATS Studio",
        ]
    )
    with tab1:
        _render_tab_workspace(llm_client)
    with tab2:
        _render_tab_studio(llm_client, lt_mode)
    with tab3:
        _render_tab_check()
    with tab4:
        _render_tab_lebenslauf(llm_client)


if __name__ == "__main__":
    main()
