"""Deterministic metadata router (+ optional BM25 lookup) for Markdown knowledge base docs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from rank_bm25 import BM25Okapi

DEFAULT_KB_ROOT = Path("knowledge")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", flags=re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9_§]+")


@dataclass(slots=True)
class KBDocument:
    doc_id: str
    path: Path
    kind: str  # "norm" | "exemplar"
    roles: tuple[str, ...]
    languages: tuple[str, ...]
    applicant_types: tuple[str, ...]
    tones: tuple[str, ...]
    last_verified: str
    sources: tuple[str, ...]
    content: str


def _parse_markdown_doc(path: Path) -> KBDocument:
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        raise ValueError(f"KB document missing YAML frontmatter: {path}")

    meta: dict[str, Any] = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()
    kind = str(meta.get("kind") or ("exemplar" if "exemplars" in path.parts else "norm"))
    return KBDocument(
        doc_id=str(meta["id"]),
        path=path,
        kind=kind,
        roles=tuple(str(x) for x in (meta.get("roles") or [])),
        languages=tuple(str(x) for x in (meta.get("languages") or [])),
        applicant_types=tuple(str(x) for x in (meta.get("applicant_types") or [])),
        tones=tuple(str(x) for x in (meta.get("tone") or meta.get("tones") or [])),
        last_verified=str(meta.get("last_verified") or ""),
        sources=tuple(str(x) for x in (meta.get("sources") or [])),
        content=body,
    )


def _matches_tag(allowed_values: tuple[str, ...], requested: str | None) -> bool:
    if not requested or not allowed_values:
        return True
    return requested in allowed_values


class KnowledgeRouter:
    """Loads Markdown KB docs once and selects matching norms + exemplars deterministically."""

    def __init__(self, kb_root: Path = DEFAULT_KB_ROOT) -> None:
        self.kb_root = kb_root
        self.docs: list[KBDocument] = self._load_all()
        self._bm25: BM25Okapi | None = None
        if self.docs:
            tokenized = [_TOKEN_RE.findall(d.content.lower()) for d in self.docs]
            self._bm25 = BM25Okapi(tokenized)

    def _load_all(self) -> list[KBDocument]:
        if not self.kb_root.exists():
            return []
        paths = sorted(self.kb_root.rglob("*.md"))
        return [_parse_markdown_doc(p) for p in paths]

    def route(
        self,
        *,
        role_type: str,
        language: str,
        applicant_type: str,
        tone: str | None = None,
        max_exemplars: int = 2,
    ) -> tuple[list[KBDocument], list[KBDocument]]:
        """Return (matched_norms, matched_exemplars) deterministically sorted by doc_id."""
        # Map mixed language postings to English if English tone is selected, else German.
        lang = language if language in {"de", "en"} else (
            "en" if tone in {"english_formal", "english_casual"} else "de"
        )

        norms: list[KBDocument] = []
        exemplars: list[KBDocument] = []
        for doc in self.docs:
            if not (
                _matches_tag(doc.roles, role_type)
                and _matches_tag(doc.languages, lang)
                and _matches_tag(doc.applicant_types, applicant_type)
                and _matches_tag(doc.tones, tone)
            ):
                continue
            if doc.kind == "exemplar":
                exemplars.append(doc)
            else:
                norms.append(doc)

        norms.sort(key=lambda d: d.doc_id)
        exemplars.sort(key=lambda d: d.doc_id)
        return norms, exemplars[:max_exemplars]

    def search_bm25(self, query: str, *, top_k: int = 3) -> list[KBDocument]:
        """Lightweight lexical search for free-text user Q&A over the Markdown KB."""
        if not self.docs or self._bm25 is None:
            return []
        tokens = _TOKEN_RE.findall(query.lower())
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(scores, self.docs, strict=True), key=lambda pair: pair[0], reverse=True)
        return [doc for score, doc in ranked[:top_k] if score > 0]
