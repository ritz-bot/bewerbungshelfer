"""Bewerbungshelfer — Local-First German Tech Job-Application Assistant (Streamlit UI).

3 Tabs + 2 Zero-LLM Sidebar Widgets:
- Sidebar: Local Ollama vs BYOK Endpoint selector (explicit privacy notice), ATS CV PDF Parse
  Preview + editable cached profile (+ plain-text fallback), Modified Bavarian Grade Calculator.
- Tab 1: Job Fit & Triage (0-LLM instant pre-scan + Call 1 Fit Report & focus checkboxes).
- Tab 2: Anschreiben Studio (live streamed <letter>, collapsible <plan>, partial local grounding
  highlights, 1-page DIN 5008 PDF download, instant 0-LLM re-compile, ATS plain-text copy,
  on-demand English translation, pre-send checklist).
- Tab 3: Bewerbungs-Check (0-LLM instant German/English norms, cliché & outdated-law linter).
"""

from __future__ import annotations

import hashlib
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
    highlight_grounding_html,
    load_starter_persona_choices,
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
from bewerbung.pipeline.orchestrator import ApplicationPackage, finalize_letter_with_gate
from bewerbung.pipeline.triage import run_triage
from bewerbung.pipeline.writer import (
    resolve_target_language_and_tone,
    stream_writer,
    translate_letter_to_english,
)
from bewerbung.render.compiler import compile_anschreiben_pdf
from bewerbung.utils.grade_conversion import GRADE_PRESETS, convert_bavarian_grade

st.set_page_config(
    page_title="Bewerbungshelfer — German Tech Application Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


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
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _build_sidebar() -> tuple[LLMClient | None, LTMode, bool]:
    """Render Backend Selector, CV Upload/ATS Preview, and Bavarian Grade Calculator."""
    st.sidebar.title("📄 Bewerbungshelfer")
    st.sidebar.caption(f"v{__version__} · Open-source · Apache-2.0 / CC-BY-4.0")

    # 1. Privacy-First Backend Selector
    st.sidebar.subheader("1. LLM Backend & Privacy")
    backend_mode = st.sidebar.radio(
        "Inference Mode",
        ["Local Ollama (Private)", "External BYOK API", "0-LLM Tools Only"],
        index=0,
        help="Use Local Ollama on your own laptop, or supply your own OpenAI-compatible API key.",
    )

    llm_client: LLMClient | None = None
    is_external = False

    if backend_mode == "Local Ollama (Private)":
        st.sidebar.success("100% Local & Private — your CV and JDs stay on this machine.")
        base_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434/v1")
        model_choice = st.sidebar.selectbox(
            "Local Model",
            ["qwen3.5:9b", "qwen3.5:4b", "gemma4:e4b", "Custom..."],
            index=0,
        )
        if model_choice == "Custom...":
            model_name = st.sidebar.text_input("Custom Ollama model", value="qwen3.5:9b")
        else:
            model_name = model_choice
        llm_client = LLMClient(LLMConfig(base_url=base_url, api_key="ollama", model=model_name))
    elif backend_mode == "External BYOK API":
        is_external = True
        st.sidebar.warning(
            "Privacy Notice: Your CV & JD will be sent to this external provider. "
            "API keys are kept in memory only and never saved."
        )
        base_url = st.sidebar.text_input("OpenAI-Compatible Base URL", value="https://openrouter.ai/api/v1")
        api_key = st.sidebar.text_input("API Key (BYOK)", type="password", value="")
        model_name = st.sidebar.text_input("Model ID", value="qwen/qwen3.5-9b")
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
                "Enter your API key above to enable AI tabs (0-LLM tools work without a key)."
            )
    else:
        st.sidebar.info(
            "0-LLM Mode: ATS CV Check, Grade Calculator, & Bewerbungs-Check work offline."
        )

    lt_mode: LTMode = st.sidebar.selectbox(
        "LanguageTool Grammar Check",
        ["off", "docker", "public_api"],
        index=0,
        help="off = private default; docker = localhost:8010; public_api = sends text externally.",
    )
    if lt_mode == "public_api":
        st.sidebar.warning("LanguageTool public API sends your draft text to api.languagetool.org.")

    st.sidebar.divider()

    # 2. CV Upload, ATS Parse Preview & Profile Loader (0-LLM instant check + optional Call 0)
    st.sidebar.subheader("2. Candidate CV & ATS Check")
    cv_source = st.sidebar.radio(
        "Profile Source",
        ["Upload CV (PDF/YAML/JSON)", "Paste CV Text", "Demo Starter Persona"],
        index=0,
        label_visibility="collapsed",
    )

    if cv_source == "Upload CV (PDF/YAML/JSON)":
        uploaded = st.sidebar.file_uploader(
            "Upload CV PDF or structured profile",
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
                    st.sidebar.success(f"Loaded structured profile: {profile.full_name}")
                except Exception as exc:
                    st.sidebar.error(f"Invalid structured profile: {exc}")
            else:
                ext = extract_cv_text(tmp_path)
                st.session_state["cv_extraction"] = ext
                if ext.ats_ok:
                    st.sidebar.success(
                        f"ATS Check: OK ({ext.page_count}p · {ext.char_count} chars)"
                    )
                else:
                    st.sidebar.warning(
                        f"ATS Warnings ({ext.page_count}p · {ext.char_count} chars)"
                    )
                    for warn in ext.ats_warnings:
                        st.sidebar.caption(f"• {warn}")
                with st.sidebar.expander("ATS Extracted Text Preview"):
                    st.text(ext.raw_text[:1500])

                if st.sidebar.button(
                    "Parse CV to Profile (Call 0 · cached)", use_container_width=True
                ):
                    if llm_client is None:
                        st.sidebar.error("Configure Local Ollama or BYOK API key first.")
                    else:
                        with st.spinner("Parsing CV into verified CandidateProfile JSON..."):
                            try:
                                profile, _, from_cache = parse_cv_to_profile(tmp_path, llm_client)
                                st.session_state["profile"] = profile
                                tag = "from SHA-256 cache" if from_cache else "via Call 0"
                                st.sidebar.success(f"Parsed {profile.full_name} ({tag})")
                            except Exception as exc:
                                st.sidebar.error(f"CV parse failed: {exc}")

    elif cv_source == "Paste CV Text":
        pasted_cv = st.sidebar.text_area("Paste plain CV text", height=120)
        if pasted_cv.strip() and st.sidebar.button(
            "Parse Pasted CV (Call 0)", use_container_width=True
        ):
            if llm_client is None:
                st.sidebar.error("Configure Local Ollama or BYOK API key first.")
            else:
                with tempfile.NamedTemporaryFile(
                    "w", delete=False, suffix=".txt", encoding="utf-8"
                ) as tmp:
                    tmp.write(pasted_cv)
                    tmp_path = Path(tmp.name)
                with st.spinner("Parsing pasted CV text..."):
                    try:
                        profile, ext, _ = parse_cv_to_profile(tmp_path, llm_client)
                        st.session_state["profile"] = profile
                        st.session_state["cv_extraction"] = ext
                        st.sidebar.success(f"Parsed {profile.full_name}")
                    except Exception as exc:
                        st.sidebar.error(f"Parse failed: {exc}")

    else:
        starters = load_starter_persona_choices()
        if starters:
            choice = st.sidebar.selectbox("Choose demo persona", list(starters.keys()))
            if st.sidebar.button("Load Demo Persona", use_container_width=True):
                st.session_state["profile"] = starters[choice]
                st.session_state["cv_extraction"] = None
                st.sidebar.success(f"Loaded {starters[choice].full_name}")

    # Show active profile summary + editable JSON verifier
    active_profile: CandidateProfile | None = st.session_state.get("profile")
    if active_profile is not None:
        st.sidebar.caption(
            f"**Active:** {active_profile.full_name} · {active_profile.city} · "
            f"DE={active_profile.german_level} · EN={active_profile.english_level} · "
            f"`{active_profile.permit_type}`"
        )
        with st.sidebar.expander("Verify / Edit Profile JSON"):
            edited_json = st.text_area(
                "CandidateProfile JSON (single source of truth)",
                value=active_profile.model_dump_json(indent=2),
                height=240,
                key="profile_json_editor",
            )
            if st.button("Save Edited Profile"):
                try:
                    st.session_state["profile"] = CandidateProfile.model_validate_json(edited_json)
                    st.success("Profile updated.")
                except Exception as exc:
                    st.error(f"Schema error: {exc}")

    st.sidebar.divider()

    # 3. Zero-LLM Modified Bavarian Grade Calculator
    with st.sidebar.expander("3. Bavarian Grade Calculator (0-LLM)"):
        presets_by_label = {p.label: p for p in GRADE_PRESETS}
        preset_names = ["Custom (enter N_min & N_max)", *presets_by_label.keys()]
        preset_key = st.selectbox("Grading System Preset", preset_names, index=0)
        if preset_key in presets_by_label:
            p_info = presets_by_label[preset_key]
            default_max = float(p_info.n_max)
            default_min = float(p_info.n_min_suggestion)
            st.caption(p_info.note)
        else:
            default_max = 10.0
            default_min = 5.0

        col_a, col_b = st.columns(2)
        n_max = col_a.number_input("Best grade (N_max)", value=default_max, step=0.1)
        n_min = col_b.number_input(
            "Min passing (N_min)",
            value=default_min,
            step=0.1,
            help="Check your transcript back page — N_min strongly changes the German grade!",
        )
        score = st.number_input("Your grade (N_d)", value=min(8.0, n_max), step=0.1)
        try:
            g_res = convert_bavarian_grade(score, n_max=n_max, n_min=n_min)
            st.metric(
                "Approx. German Grade",
                f"{g_res.german_formatted} ({g_res.classification_de})",
            )
            st.caption(g_res.disclaimer)
        except ValueError as exc:
            st.error(str(exc))

    return llm_client, lt_mode, is_external


def _render_tab_triage(llm_client: LLMClient | None) -> None:
    st.header("Tab 1 — Job Fit & Hard-Blocker Triage")
    st.caption(
        "Paste any German or English tech posting. Deterministic rules run instantly; "
        "Call 1 maps requirements to verified CV evidence before you write."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    if col_btn1.button("Load Sample KL JD"):
        st.session_state["jd_text"] = SAMPLE_DE_JD

    jd_text = st.text_area(
        "Job Description (DE or EN)",
        value=st.session_state.get("jd_text", ""),
        height=230,
        placeholder="Paste the full German or English job posting here...",
    )
    st.session_state["jd_text"] = jd_text

    active_profile: CandidateProfile | None = st.session_state.get("profile")

    # Instant 0-LLM Pre-Scan Strip
    if jd_text.strip():
        det_lang = detect_language(jd_text)
        det_tone = detect_tone(jd_text, det_lang)
        det_photo = detect_photo_forbidden(jd_text)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detected Language", det_lang.upper())
        c2.metric("Detected Register", det_tone)
        c3.metric("Photo Policy", "NO PHOTO" if det_photo else "Optional (AGG)")
        if active_profile is not None:
            det_blockers = scan_hard_blockers(jd_text, active_profile)
            c4.metric("Instant Blockers", str(len(det_blockers)))
            for b in det_blockers:
                if b.severity == "hard":
                    st.error(f"**[{b.code}]** {b.message}")
                else:
                    st.warning(f"**[{b.code}]** {b.message}")
        else:
            c4.metric("Instant Blockers", "Load CV →")

    if st.button("Run Full Fit & Triage (Call 1)", type="primary", disabled=not jd_text.strip()):
        if active_profile is None:
            st.error(
                "Load or parse your CV profile in the sidebar first (or click 'Load Demo Persona')."
            )
        elif llm_client is None:
            st.error("Select Local Ollama or enter a BYOK API key in the sidebar.")
        else:
            with st.spinner("Running Call 1 (structured JD parsing & requirement matching)..."):
                try:
                    fit_report, resp = run_triage(jd_text, active_profile, llm_client)
                    st.session_state["fit_report"] = fit_report
                    st.session_state["app_package"] = None
                    st.session_state["en_translation"] = ""
                    st.success(f"Triage complete in {resp.latency_s:.1f}s ({resp.model}).")
                except Exception as exc:
                    st.error(f"Triage failed: {exc}")

    fit_report: FitReport | None = st.session_state.get("fit_report")
    if fit_report is not None:
        jd = fit_report.parsed_jd
        st.divider()
        st.subheader(f"{jd.role_title} @ {jd.company}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Fit", fit_report.overall_fit.upper())
        m2.metric("Recommendation", fit_report.recommended_action)
        m3.metric("Role Type", jd.role_type)
        m4.metric("Location / Mode", f"{jd.location or 'n/a'} ({jd.work_mode})")

        if jd.hard_blockers:
            st.markdown("#### Hard Blockers & Warnings")
            for b in jd.hard_blockers:
                if b.severity == "hard":
                    st.error(f"**[{b.code}]** {b.message}")
                else:
                    st.warning(f"**[{b.code}]** {b.message}")

        st.markdown("#### Requirement → Verified Evidence Checkpoint")
        st.caption("Select which requirements you want prioritized in Tab 2 (Anschreiben Studio):")
        selected: list[str] = []
        for idx, ev in enumerate(fit_report.evidence_map):
            badge = {"matched": "🟢", "partial": "🟡", "gap": "🔴"}.get(ev.status, "⚪")
            checked = st.checkbox(
                f"{badge} **{ev.requirement}** — _{ev.evidence_note}_",
                value=ev.status in {"matched", "partial"},
                key=f"ev_chk_{idx}_{hashlib.md5(ev.requirement.encode()).hexdigest()[:6]}",
            )
            if checked:
                selected.append(ev.requirement)
        st.session_state["selected_focus"] = selected

        st.session_state["user_notes"] = st.text_area(
            "Optional Focus Notes for Tab 2 (e.g., highlight thesis, confirm relocation)",
            value=st.session_state.get("user_notes", ""),
            height=80,
        )
        st.info(
            "Ready! Open **Tab 2 — Anschreiben Studio** to stream and compile your 1-page PDF."
        )


def _render_tab_studio(llm_client: LLMClient | None, lt_mode: LTMode) -> None:
    st.header("Tab 2 — Anschreiben Studio (DIN 5008 1-Page PDF)")

    active_profile: CandidateProfile | None = st.session_state.get("profile")
    fit_report: FitReport | None = st.session_state.get("fit_report")

    if active_profile is None or fit_report is None:
        st.info("Load your CV profile in the sidebar and run **Tab 1 — Job Fit & Triage** first.")
        return

    jd = fit_report.parsed_jd
    target_lang, target_tone = resolve_target_language_and_tone(fit_report)
    st.caption(
        f"Target: **{jd.role_title}** @ **{jd.company}** | "
        f"Language: `{target_lang}` | Register: `{target_tone}` | "
        f"Applicant: **{active_profile.full_name}**"
    )

    focus_list: list[str] = st.session_state.get("selected_focus") or []
    extra_notes = str(st.session_state.get("user_notes") or "").strip()
    combined_notes = ""
    if focus_list:
        combined_notes += "Prioritize these confirmed requirements: " + "; ".join(focus_list[:6])
    if extra_notes:
        combined_notes = f"{combined_notes}\n{extra_notes}".strip()

    if st.button("Generate 1-Page DIN 5008 Anschreiben (Streamed)", type="primary"):
        if llm_client is None:
            st.error("Configure Local Ollama or BYOK API key in the sidebar.")
        else:
            t0 = time.perf_counter()
            plan_expander = st.expander(
                "Live Model Plan & Evidence Mapping (<plan>)", expanded=False
            )
            plan_box = plan_expander.empty()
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
                        active_profile,
                        llm_client,
                        on_event=_on_event,
                        user_notes=combined_notes,
                    )
                with st.spinner("Running Deterministic Gate + Typst DIN 5008 1-page compiler..."):
                    pkg = finalize_letter_with_gate(
                        fit_report=fit_report,
                        plan_text=plan_letter.plan_text,
                        raw_letter_body=plan_letter.letter_body,
                        profile=active_profile,
                        llm_client=llm_client,
                        routed_kb_ids=routed_ids,
                        lt_mode=lt_mode,
                        started_at=t0,
                    )
                st.session_state["app_package"] = pkg
                st.session_state["en_translation"] = ""
                letter_box.empty()
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

    pkg: ApplicationPackage | None = st.session_state.get("app_package")
    if pkg is None:
        return

    # Status metrics strip
    st.divider()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Deterministic Gate", "PASS" if pkg.gate_result.passed else "REVIEW")
    c2.metric("Body Words", str(pkg.gate_result.word_count))
    c3.metric("PDF Pages", str(pkg.compiled_pdf.page_count))
    c4.metric("LLM Calls", f"{pkg.llm_calls_made} (repair={pkg.repair_triggered})")
    c5.metric("Total Time", f"{pkg.total_latency_s:.1f}s")

    if pkg.gate_result.issues:
        for issue in pkg.gate_result.issues:
            if issue.severity == "error":
                st.error(f"**[{issue.code}]** {issue.message}")
            else:
                st.warning(f"**[{issue.code}]** {issue.message}")

    with st.expander("Model Plan (<plan>) & Routed KB Docs", expanded=False):
        st.markdown(pkg.plan_text or "_No plan captured._")
        st.caption("Routed KB docs: " + ", ".join(pkg.routed_kb_ids))

    # Grounding highlighted view with explicit scope disclosure
    st.subheader("Fact-Grounding Audit View")
    st.caption(f"⚠️ **{PARTIAL_CHECK_DISCLAIMER}**")
    highlighted_html = highlight_grounding_html(
        pkg.compiled_pdf.plain_text_letter, pkg.grounding_report
    )
    st.markdown(
        '<div style="border:1px solid #CBD5E1;border-radius:8px;padding:18px;'
        'background:#FFFFFF;color:#0F172A;line-height:1.6;">'
        f"{highlighted_html}</div>",
        unsafe_allow_html=True,
    )

    # Download & Action Row
    st.markdown("")
    act1, act2, act3 = st.columns(3)
    act1.download_button(
        label=f"⬇️ Download 1-Page DIN 5008 PDF ({pkg.compiled_pdf.page_count}p)",
        data=pkg.compiled_pdf.pdf_bytes,
        file_name=pkg.compiled_pdf.filename,
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
    act2.download_button(
        label="⬇️ Download Plain Text (.txt)",
        data=pkg.compiled_pdf.plain_text_letter.encode("utf-8"),
        file_name=f"{Path(pkg.compiled_pdf.filename).stem}.txt",
        mime="text/plain",
        use_container_width=True,
    )
    if target_lang == "de":
        if act3.button("🌐 Translate German → English (Verify Claims)", use_container_width=True):
            if llm_client is None:
                st.error("Configure Local Ollama or BYOK API key to translate.")
            else:
                with st.spinner("Translating German Anschreiben into faithful English..."):
                    st.session_state["en_translation"] = translate_letter_to_english(
                        pkg.compiled_pdf.plain_text_letter, llm_client
                    )

    if st.session_state.get("en_translation"):
        with st.expander("English Verification Translation", expanded=True):
            st.markdown(st.session_state["en_translation"])

    # Instant 0-LLM Edit & Re-compile to 1-Page DIN 5008 PDF
    with st.expander("✏️ Edit Body & Instant Re-Compile DIN 5008 PDF (0 LLM, <100 ms)"):
        edited_body = st.text_area("Letter Body Paragraphs", value=pkg.letter_body, height=260)
        if st.button("Re-compile Verified 1-Page PDF"):
            recompiled = compile_anschreiben_pdf(
                profile=active_profile,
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
            re_ground = check_entity_grounding(edited_body, active_profile)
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

    # Plain-Text ATS Copy Box & Pre-Send Checklist
    col_left, col_right = st.columns(2)
    with col_left:
        with st.expander("📋 Plain-Text ATS Portal Copy (Personio / Workday / StepStone)"):
            st.code(pkg.compiled_pdf.plain_text_letter, language=None)
    with col_right:
        with st.expander("✅ Pre-Send Checklist", expanded=True):
            checklist = build_presend_checklist(
                fit_report,
                active_profile,
                page_count=pkg.compiled_pdf.page_count,
                has_grounding_flags=not pkg.grounding_report.passed,
            )
            for ok, label in checklist:
                st.markdown(f"{'✅' if ok else '⚠️'} {label}")


def _render_tab_check() -> None:
    st.header("Tab 3 — Bewerbungs-Check (0-LLM Instant German Norms Linter)")
    st.caption(
        "100% deterministic & offline — works without Ollama or any API key. "
        "Catches clichés, `Prof. Dr.` Duden salutation errors, `Mit freundlichen Grüßen,` commas, "
        "`Sie`/`Du` mixing, outdated `120/240` § 16b law, XML/placeholder leaks, and length bounds."
    )

    c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1, 1.3, 1])
    if c_top1.button("Load Sample Flawed Draft"):
        st.session_state["check_draft"] = SAMPLE_FLAWED_LETTER
    lang = c_top2.selectbox("Language", ["de", "en"], index=0)
    tone = c_top3.selectbox(
        "Register",
        ["sie", "du", "english_formal", "english_casual"],
        index=0 if lang == "de" else 2,
    )
    body_only = c_top4.checkbox("Body-only (no salutation/closing)", value=False)

    draft = st.text_area(
        "Paste your Anschreiben / Cover Letter draft",
        value=st.session_state.get("check_draft", ""),
        height=240,
        placeholder="Sehr geehrte Frau Professorin Schmidt,\n\ndie Stelle...",
    )
    st.session_state["check_draft"] = draft

    if st.button("Run Instant Bewerbungs-Check", type="primary", disabled=not draft.strip()):
        res = lint_letter(draft, language=lang, tone=tone, is_body_only=body_only)  # type: ignore[arg-type]
        m1, m2, m3 = st.columns(3)
        m1.metric("Status", "PASS ✅" if res.passed else "ISSUES FOUND ❌")
        m2.metric("Word Count", str(res.word_count))
        m3.metric("Flags", str(len(res.issues)))

        if not res.issues:
            st.success("Zero deterministic norm, cliché, register, or legal violations detected!")
        else:
            for issue in res.issues:
                if issue.severity == "error":
                    st.error(f"**[{issue.code}]** {issue.message}")
                else:
                    st.warning(f"**[{issue.code}]** {issue.message}")

        active_profile: CandidateProfile | None = st.session_state.get("profile")
        if active_profile is not None:
            g = check_entity_grounding(draft, active_profile)
            st.markdown("#### Partial Fact-Grounding Check (against loaded sidebar profile)")
            st.caption(f"⚠️ {g.disclaimer}")
            if g.passed:
                st.success(
                    "No ungrounded tech skills, percentages, or inflated CEFR levels detected."
                )
            else:
                for claim in g.unsupported_claims:
                    st.error(f"**[{claim.category.upper()}]** `{claim.claim}` — {claim.message}")


def main() -> None:
    _init_session_state()
    llm_client, lt_mode, _ = _build_sidebar()

    st.title("Bewerbungshelfer")
    st.caption(
        "Local-first German tech job-application assistant for international students & "
        "non-EU graduates (Werkstudent · Praktikum · HiWi · Junior)."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Job Fit & Triage",
            "2. Anschreiben Studio",
            "3. Bewerbungs-Check (0-LLM)",
        ]
    )
    with tab1:
        _render_tab_triage(llm_client)
    with tab2:
        _render_tab_studio(llm_client, lt_mode)
    with tab3:
        _render_tab_check()


if __name__ == "__main__":
    main()
