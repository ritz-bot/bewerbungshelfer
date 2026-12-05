"""Call 3 (Conditional): Targeted single-pass repair when the deterministic gate fails."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from bewerbung.llm.client import LLMClient, LLMResponse
from bewerbung.llm.structured import parse_plan_and_letter
from bewerbung.parsing.schemas import CandidateProfile, GateIssue, ToneRegister

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def run_repair(
    *,
    draft_letter: str,
    gate_issues: list[GateIssue],
    profile: CandidateProfile,
    llm_client: LLMClient,
    target_language: str,
    target_tone: ToneRegister,
) -> tuple[str, LLMResponse]:
    """Call 3: Fix exact deterministic gate failures in a single minimal pass."""
    blocking_issues = [i for i in gate_issues if i.severity == "error"] or gate_issues
    has_overflow = any(
        i.code in {"PDF_PAGE_OVERFLOW", "WORD_COUNT_HIGH"} for i in blocking_issues
    )
    max_words = 350 if has_overflow else 400

    env = Environment(loader=FileSystemLoader(str(PROMPTS_DIR)), autoescape=False)
    template = env.get_template("repair.jinja")
    prompt = template.render(
        target_language=target_language,
        target_tone=target_tone,
        max_words=max_words,
        gate_issues=blocking_issues,
        profile_json=profile.model_dump_json(indent=2),
        draft_letter=draft_letter,
    )

    resp = llm_client.complete(
        [
            {
                "role": "system",
                "content": (
                    "Return ONLY <letter>...</letter> containing the surgically repaired "
                    "letter body. Do not invent any facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.15,
        max_tokens=1000,
        enable_thinking=False,
    )
    parsed = parse_plan_and_letter(resp.content)
    return parsed.letter_body, resp
