"""Pluggable LanguageTool adapter (`off` default / self-hosted `docker` / opt-in `public_api`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import httpx

from bewerbung.parsing.schemas import GateIssue

LTMode = Literal["off", "docker", "public_api"]

DOCKER_LT_URL = "http://localhost:8010/v2/check"
PUBLIC_LT_URL = "https://api.languagetool.org/v2/check"

DEFAULT_TECH_WHITELIST: frozenset[str] = frozenset(
    {
        "PyTorch",
        "TensorFlow",
        "FastAPI",
        "Docker",
        "Kubernetes",
        "PostgreSQL",
        "Redis",
        "FAISS",
        "LangChain",
        "LlamaIndex",
        "GitHub",
        "MLflow",
        "Hugging",
        "RoBERTa",
        "XLM-RoBERTa",
        "NumPy",
        "Pandas",
        "scikit-learn",
        "Werkstudent",
        "Werkstudentin",
        "Werkstudentenstelle",
        "Pflichtpraktikum",
        "RPTU",
        "DFKI",
        "Fraunhofer",
        "AufenthG",
        "Anabin",
        "Microservices",
        "Backend",
        "Frontend",
        "DevOps",
        "MLOps",
        "CI/CD",
        "ETL",
        "ROC-AUC",
        "Macro-F1",
        "P95",
    }
)


@dataclass(slots=True)
class LanguageToolReport:
    mode: LTMode
    errors_per_100w: float | None = None
    issues: list[GateIssue] = field(default_factory=list)
    available: bool = True
    note: str = ""


def check_languagetool(
    text: str,
    *,
    language: str = "de",
    mode: LTMode = "off",
    custom_url: str | None = None,
    whitelist: frozenset[str] = DEFAULT_TECH_WHITELIST,
    client: httpx.Client | None = None,
) -> LanguageToolReport:
    """Run optional LanguageTool grammar/spelling check with tech-term whitelisting."""
    if mode == "off":
        return LanguageToolReport(mode="off", note="LanguageTool disabled (zero-dep local mode).")

    url = custom_url or (DOCKER_LT_URL if mode == "docker" else PUBLIC_LT_URL)
    lt_lang = "en-US" if language == "en" else "de-DE"
    words = [w for w in text.split() if w.strip()]
    if not words:
        return LanguageToolReport(mode=mode, errors_per_100w=0.0)

    owns_client = client is None
    http = client or httpx.Client(timeout=20.0)
    try:
        resp = http.post(url, data={"text": text, "language": lt_lang})
        resp.raise_for_status()
        matches = resp.json().get("matches") or []
    except httpx.HTTPError as exc:
        return LanguageToolReport(
            mode=mode,
            available=False,
            note=f"LanguageTool unavailable at {url}: {exc}",
        )
    finally:
        if owns_client:
            http.close()

    issues: list[GateIssue] = []
    for match in matches:
        offset = int(match.get("offset") or 0)
        length = int(match.get("length") or 0)
        snippet = text[offset : offset + length].strip(".,;:()[]{}\"'")
        if snippet in whitelist:
            continue
        rule_id = str((match.get("rule") or {}).get("id") or "LT_RULE")
        message = str(match.get("message") or "LanguageTool grammar/spelling issue")
        issues.append(
            GateIssue(
                code=f"LT_{rule_id}",
                severity="warning",
                message=f"{message} ({snippet!r})",
                span=(offset, offset + length),
            )
        )

    rate = round((len(issues) / len(words)) * 100.0, 2)
    return LanguageToolReport(mode=mode, errors_per_100w=rate, issues=issues)
