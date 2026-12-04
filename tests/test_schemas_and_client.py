"""Unit tests for Pydantic schemas, thinking-tag stripping, and LLMClient JSON parsing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bewerbung.llm.client import (
    LLMClient,
    LLMConfig,
    extract_json_payload,
    strip_thinking_tags,
)
from bewerbung.parsing.schemas import CandidateProfile, ContactPerson, ParsedJD
from eval.bakeoff.run_bakeoff import load_personas


def _fake_completion(text: str, prompt_tokens: int = 100, completion_tokens: int = 50):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class _FakeOpenAI:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _fake_completion(self._responses.pop(0))


def test_strip_thinking_tags_handles_qwen_and_gemma() -> None:
    qwen_out = "<think>reasoning step</think>\n{\"company\": \"DFKI\"}"
    cleaned, thought = strip_thinking_tags(qwen_out)
    assert cleaned == '{"company": "DFKI"}'
    assert thought is not None and "reasoning step" in thought

    gemma_out = "<|think|>internal note<|/think|>Hallo Welt"
    cleaned2, thought2 = strip_thinking_tags(gemma_out)
    assert cleaned2 == "Hallo Welt"
    assert thought2 is not None and "internal note" in thought2


def test_extract_json_payload_handles_fences_and_prose() -> None:
    fenced = "```json\n{\"company\": \"SAP\", \"role_title\": \"Werkstudent\"}\n```"
    assert extract_json_payload(fenced) == '{"company": "SAP", "role_title": "Werkstudent"}'

    noisy = 'Sure, here is the JSON: {"company": "Bosch", "role_title": "ML Intern"} Thanks!'
    assert extract_json_payload(noisy) == '{"company": "Bosch", "role_title": "ML Intern"}'


def test_complete_json_first_try_and_retry() -> None:
    valid_json = '{"company": "DFKI", "role_title": "HiWi AI", "role_type": "hiwi"}'
    fake = _FakeOpenAI([valid_json])
    client = LLMClient(LLMConfig(model="qwen3.5:4b"), client=fake)  # type: ignore[arg-type]

    parsed, resp, first_ok = client.complete_json(
        [{"role": "user", "content": "parse"}], ParsedJD, retries=1
    )
    assert first_ok is True
    assert parsed.company == "DFKI"
    assert parsed.role_type == "hiwi"
    assert resp.completion_tokens == 50
    assert fake.calls[0]["extra_body"] == {"think": False}

    # Retry recovery path
    fake_retry = _FakeOpenAI(["not valid json", valid_json])
    client_retry = LLMClient(LLMConfig(model="qwen3.5:4b"), client=fake_retry)  # type: ignore[arg-type]
    parsed2, _, first_ok2 = client_retry.complete_json(
        [{"role": "user", "content": "parse"}], ParsedJD, retries=1
    )
    assert first_ok2 is False
    assert parsed2.company == "DFKI"
    assert len(fake_retry.calls) == 2


def test_complete_json_raises_after_exhausting_retries() -> None:
    fake = _FakeOpenAI(["still broken"])
    client = LLMClient(LLMConfig(model="qwen3.5:4b"), client=fake)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Failed to parse valid ParsedJD"):
        client.complete_json([{"role": "user", "content": "parse"}], ParsedJD, retries=0)


def test_contact_person_defaults_to_unknown_salutation() -> None:
    c = ContactPerson(full_name="Alex Schmidt", last_name="Schmidt", titles=["Prof.", "Dr."])
    assert c.stated_salutation == "unknown"


def test_starter_personas_validate_cleanly() -> None:
    personas = load_personas()
    assert len(personas) == 3
    assert all(isinstance(p, CandidateProfile) for p in personas)
    assert {p.german_level for p in personas} == {"A2", "B1", "B2"}
