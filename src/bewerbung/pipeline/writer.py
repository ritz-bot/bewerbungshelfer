"""Call 2: KB-routed Anschreiben planner & writer emitting strict `<plan>/<letter>` tags."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from bewerbung.kb.router import KnowledgeRouter
from bewerbung.llm.client import LLMClient, LLMResponse
from bewerbung.llm.structured import (
    PlanLetterResult,
    StatefulPlanLetterParser,
    parse_plan_and_letter,
)
from bewerbung.parsing.schemas import CandidateProfile, FitReport, ToneRegister

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
# Docs enforced deterministically by Typst / salutation.py / triage (omit from Call-2 body prompt)
_DETERMINISTIC_ONLY_DOC_IDS = {
    "anlagen-checklist",
    "photo-policy-agg",
    "formal-register-salutations",
    "cv-german-norms",
    "ats-portal-formatting",
    "arbeitszeugnis-and-references",
    "salary-expectation-framing",
    "non-cs-pivot-framing",
    "first-semester-no-exp-framing",
    "short-remaining-study-strategy",
    "github-portfolio-evidence",
}


def resolve_target_language_and_tone(fit_report: FitReport) -> tuple[str, ToneRegister]:
    """Deterministically enforce posting-language matching (DE -> DE, EN -> EN)."""
    jd = fit_report.parsed_jd
    if jd.language == "en":
        tone: ToneRegister = (
            jd.tone if jd.tone in {"english_formal", "english_casual"} else "english_formal"
        )
        return "en", tone
    tone = jd.tone if jd.tone in {"sie", "du"} else "sie"
    return "de", tone


def run_writer(
    fit_report: FitReport,
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    kb_router: KnowledgeRouter | None = None,
    user_notes: str = "",
    temperature: float = 0.3,
    include_exemplars: bool = False,
) -> tuple[PlanLetterResult, LLMResponse, list[str]]:
    """Call 2: Route KB norms and generate `<plan>...</plan><letter>...</letter>`.

    Full prose exemplars default to off during local 4B-9B inference to prevent
    cross-persona fact leakage (e.g. copying tools/majors from an exemplar);
    enable `include_exemplars=True` for ablations or frontier-teacher runs.
    """
    router = kb_router or KnowledgeRouter()
    target_lang, target_tone = resolve_target_language_and_tone(fit_report)

    norm_docs, exemplars = router.route(
        role_type=fit_report.parsed_jd.role_type,
        language=target_lang,
        applicant_type=profile.permit_type,
        tone=target_tone,
        max_exemplars=1 if include_exemplars else 0,
    )
    body_norms = [d for d in norm_docs if d.doc_id not in _DETERMINISTIC_ONLY_DOC_IDS]

    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("writer.jinja")
    prompt = template.render(
        target_language=target_lang,
        target_tone=target_tone,
        norm_docs=body_norms,
        exemplars=exemplars if include_exemplars else [],
        profile_json=profile.model_dump_json(indent=2),
        parsed_jd_json=fit_report.model_dump_json(indent=2),
        user_notes=user_notes.strip(),
    )

    resp = llm_client.complete(
        [
            {
                "role": "system",
                "content": (
                    "Follow the <plan>...</plan><letter>...</letter> format strictly. "
                    "Write ONLY the letter body inside <letter> with zero invented facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=1100,
        enable_thinking=False,
    )
    parsed = parse_plan_and_letter(resp.content)
    routed_ids = [d.doc_id for d in (*body_norms, *(exemplars if include_exemplars else []))]
    return parsed, resp, routed_ids


def stream_writer(
    fit_report: FitReport,
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    on_event: Callable[[str, str], None] | None = None,
    kb_router: KnowledgeRouter | None = None,
    user_notes: str = "",
    temperature: float = 0.3,
    include_exemplars: bool = False,
) -> tuple[PlanLetterResult, list[str]]:
    """Streaming variant of Call 2 emitting typed ('plan'|'letter', chunk) events for UI."""
    router = kb_router or KnowledgeRouter()
    target_lang, target_tone = resolve_target_language_and_tone(fit_report)

    norm_docs, exemplars = router.route(
        role_type=fit_report.parsed_jd.role_type,
        language=target_lang,
        applicant_type=profile.permit_type,
        tone=target_tone,
        max_exemplars=1 if include_exemplars else 0,
    )
    body_norms = [d for d in norm_docs if d.doc_id not in _DETERMINISTIC_ONLY_DOC_IDS]

    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("writer.jinja")
    prompt = template.render(
        target_language=target_lang,
        target_tone=target_tone,
        norm_docs=body_norms,
        exemplars=exemplars if include_exemplars else [],
        profile_json=profile.model_dump_json(indent=2),
        parsed_jd_json=fit_report.model_dump_json(indent=2),
        user_notes=user_notes.strip(),
    )

    parser = StatefulPlanLetterParser()
    raw_chunks: list[str] = []
    messages = [
        {
            "role": "system",
            "content": (
                "Follow the <plan>...</plan><letter>...</letter> format strictly. "
                "Write ONLY the letter body inside <letter> with zero invented facts."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    for delta in llm_client.complete_stream(
        messages,
        temperature=temperature,
        max_tokens=1100,
        enable_thinking=False,
    ):
        raw_chunks.append(delta)
        for channel, text in parser.feed(delta):
            if on_event is not None:
                on_event(channel, text)

    for channel, text in parser.flush():
        if on_event is not None:
            on_event(channel, text)

    parsed = parse_plan_and_letter("".join(raw_chunks))
    routed_ids = [d.doc_id for d in (*body_norms, *(exemplars if include_exemplars else []))]
    return parsed, routed_ids


def translate_letter_to_english(letter_text: str, llm_client: LLMClient) -> str:
    """On-demand faithful English translation of a German Anschreiben for international students."""
    resp = llm_client.complete(
        [
            {
                "role": "system",
                "content": (
                    "Translate this German cover letter faithfully into clear, natural English "
                    "so the applicant can verify every factual claim before sending. "
                    "Do not add, omit, or embellish any fact."
                ),
            },
            {"role": "user", "content": letter_text},
        ],
        temperature=0.0,
        max_tokens=900,
        enable_thinking=False,
    )
    return resp.content.strip()
