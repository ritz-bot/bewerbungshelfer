"""OpenAI-compatible LLM client supporting Ollama, OpenRouter, vLLM, and HF Inference."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from openai import APIStatusError, BadRequestError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_THINK_TAG_RE = re.compile(
    r"(?:<think>.*?</think>|<\|think\|>.*?<\|/think\|>)",
    flags=re.DOTALL | re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


def strip_thinking_tags(text: str) -> tuple[str, str | None]:
    """Strip Qwen3.5 / Gemma 4 thinking blocks and return (clean_text, thinking_text)."""
    matches = _THINK_TAG_RE.findall(text)
    if not matches:
        return text.strip(), None
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    thinking = "\n".join(matches).strip()
    return cleaned, thinking


def extract_json_payload(text: str) -> str:
    """Extract a JSON object/array from raw model output (handling fences and stray prose)."""
    cleaned, _ = strip_thinking_tags(text)
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


@dataclass(slots=True)
class LLMConfig:
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3.5:9b"
    timeout_s: float = 120.0
    enable_thinking: bool = False

    @classmethod
    def from_env(cls) -> LLMConfig:
        return cls(
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LLM_API_KEY", "ollama"),
            model=os.getenv("LLM_MODEL", "qwen3.5:9b"),
            timeout_s=float(os.getenv("LLM_TIMEOUT_S", "120")),
            enable_thinking=os.getenv("LLM_ENABLE_THINKING", "false").lower() == "true",
        )

    @property
    def is_local_ollama(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in {"localhost", "127.0.0.1", "::1"}


@dataclass(slots=True)
class LLMResponse:
    content: str
    raw_content: str
    thinking: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float

    @property
    def tokens_per_sec(self) -> float:
        if self.latency_s <= 0 or self.completion_tokens <= 0:
            return 0.0
        return round(self.completion_tokens / self.latency_s, 2)


class LLMClient:
    """Thin OpenAI-compatible client with thinking-mode control and Pydantic JSON validation."""

    def __init__(self, config: LLMConfig | None = None, client: OpenAI | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        if client is not None:
            self._client = client
        else:
            # Loopback Ollama/local servers should not be routed through HTTP_PROXY
            # (university Wi-Fi / VPN proxies commonly return 403 for localhost:11434).
            http_client = (
                httpx.Client(trust_env=False, timeout=self.config.timeout_s)
                if self.config.is_local_ollama
                else None
            )
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_s,
                http_client=http_client,
            )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        json_mode: bool = False,
        enable_thinking: bool | None = None,
    ) -> LLMResponse:
        target_model = model or self.config.model
        use_thinking = (
            self.config.enable_thinking if enable_thinking is None else enable_thinking
        )

        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if not use_thinking:
            # Ollama /v1/chat/completions ignores native `think: false` and maps OpenAI's
            # `reasoning_effort: "none"` to thinking-off (works for Qwen3.5 & Gemma 4).
            kwargs["reasoning_effort"] = "none"

        t0 = time.perf_counter()
        backoff_schedule = (2.0, 5.0, 10.0)
        completion = None
        for attempt in range(len(backoff_schedule) + 1):
            try:
                try:
                    completion = self._client.chat.completions.create(**kwargs)
                except BadRequestError:
                    # Non-reasoning models or servers rejecting `reasoning_effort`: retry cleanly.
                    kwargs.pop("reasoning_effort", None)
                    kwargs.pop("extra_body", None)
                    completion = self._client.chat.completions.create(**kwargs)
                break
            except RateLimitError:
                if attempt >= len(backoff_schedule):
                    raise
                time.sleep(backoff_schedule[attempt])
            except APIStatusError as exc:
                if exc.status_code < 500 or attempt >= len(backoff_schedule):
                    raise
                time.sleep(backoff_schedule[attempt])
        assert completion is not None
        latency_s = time.perf_counter() - t0

        raw_content = (completion.choices[0].message.content or "").strip()
        cleaned, thinking = strip_thinking_tags(raw_content)
        usage = completion.usage
        return LLMResponse(
            content=cleaned,
            raw_content=raw_content,
            thinking=thinking,
            model=target_model,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_s=round(latency_s, 3),
        )

    def complete_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        """Stream raw text deltas from the OpenAI-compatible chat endpoint."""
        target_model = model or self.config.model
        use_thinking = (
            self.config.enable_thinking if enable_thinking is None else enable_thinking
        )
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if not use_thinking:
            kwargs["reasoning_effort"] = "none"

        try:
            stream = self._client.chat.completions.create(**kwargs)
        except BadRequestError:
            kwargs.pop("reasoning_effort", None)
            stream = self._client.chat.completions.create(**kwargs)

        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None) if delta is not None else None
            if content:
                yield str(content)

    def complete_json(
        self,
        messages: list[dict[str, str]],
        schema: type[T],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        retries: int = 1,
    ) -> tuple[T, LLMResponse, bool]:
        """Parse and validate structured JSON output. Returns (parsed, response, first_try_ok)."""
        conversation = list(messages)
        last_error: Exception | None = None

        for attempt in range(retries + 1):
            resp = self.complete(
                conversation,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                enable_thinking=False,
            )
            payload = extract_json_payload(resp.content)
            try:
                data = json.loads(payload)
                parsed = schema.model_validate(data)
                return parsed, resp, attempt == 0
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt < retries:
                    conversation.append({"role": "assistant", "content": resp.content})
                    conversation.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous output failed JSON schema validation with error:\n"
                                f"{exc}\n\n"
                                "Return ONLY a valid JSON object matching the required schema, "
                                "with no markdown fences or explanation."
                            ),
                        }
                    )

        raise ValueError(f"Failed to parse valid {schema.__name__} JSON: {last_error}")
