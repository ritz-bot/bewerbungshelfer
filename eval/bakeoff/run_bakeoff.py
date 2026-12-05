"""Week-0 30-prompt model bake-off runner (10 JDs x 3 starter personas).

Measures per model:
- Call-1 JSON first-try Pydantic validation rate (%)
- Tokens/sec on local Ollama
- Peak RAM / Ollama model memory footprint (GB)
- LanguageTool errors per 100 words (via local Docker or explicit public API; optional)
- Generates shuffled blinded outputs (`blind_packet.json`) for manual 1-5 naturalness rating.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

from bewerbung.llm.client import LLMClient, LLMConfig
from bewerbung.parsing.schemas import CandidateProfile, ParsedJD

DEFAULT_PERSONAS_PATH = Path("eval/bakeoff/starter_personas.yaml")
DEFAULT_OUT_DIR = Path("eval/bakeoff")

TECH_WHITELIST = {
    "PyTorch",
    "FastAPI",
    "Docker",
    "Kubernetes",
    "PostgreSQL",
    "Redis",
    "FAISS",
    "LangChain",
    "Hugging",
    "RoBERTa",
    "GitHub",
    "MLflow",
    "Werkstudent",
    "RPTU",
    "DFKI",
    "AufenthG",
}


@dataclass(slots=True)
class ModelSummary:
    model: str
    prompts_run: int
    json_first_try_rate: float
    avg_tps: float
    peak_ram_gb: float
    avg_word_count: float
    avg_lt_errors_per_100w: float | None


def load_personas(path: Path = DEFAULT_PERSONAS_PATH) -> list[CandidateProfile]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [CandidateProfile.model_validate(item) for item in raw]


def load_jds(paths: list[Path], max_jds: int = 10) -> list[dict[str, Any]]:
    """Load JDs round-robin across input files so BA (DE) and Arbeitnow (EN/DACH) are balanced."""
    buckets: list[list[dict[str, Any]]] = []
    for path in paths:
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if rows:
            buckets.append(rows)

    records: list[dict[str, Any]] = []
    idx = 0
    while len(records) < max_jds and buckets:
        added_this_round = False
        for bucket in buckets:
            if idx < len(bucket) and len(records) < max_jds:
                records.append(bucket[idx])
                added_this_round = True
        if not added_this_round:
            break
        idx += 1
    return records


def query_ollama_vram_gb(ollama_origin: str = "http://localhost:11434") -> float:
    """Read active model memory footprint from Ollama /api/ps, falling back to system RSS."""
    try:
        resp = httpx.get(f"{ollama_origin}/api/ps", timeout=5.0)
        if resp.status_code == 200:
            models = resp.json().get("models") or []
            total_bytes = sum(int(m.get("size") or 0) for m in models)
            if total_bytes > 0:
                return round(total_bytes / (1024**3), 2)
    except httpx.HTTPError:
        pass
    vm = psutil.virtual_memory()
    return round(vm.used / (1024**3), 2)


def check_languagetool_errors_per_100w(
    text: str,
    *,
    lt_url: str | None,
    language: str = "de-DE",
) -> float | None:
    """Count non-whitelisted LanguageTool matches per 100 words."""
    if not lt_url or lt_url.lower() == "none":
        return None
    words = [w for w in text.split() if w.strip()]
    if not words:
        return None
    try:
        resp = httpx.post(
            lt_url,
            data={"text": text, "language": language},
            timeout=20.0,
        )
        resp.raise_for_status()
        matches = resp.json().get("matches") or []
    except httpx.HTTPError:
        return None

    real_errors = 0
    for match in matches:
        offset = int(match.get("offset") or 0)
        length = int(match.get("length") or 0)
        snippet = text[offset : offset + length].strip(".,;:()[]{}\"'")
        if snippet in TECH_WHITELIST:
            continue
        real_errors += 1
    return round((real_errors / len(words)) * 100.0, 2)


def build_triage_messages(jd_text: str, profile: CandidateProfile) -> list[dict[str, str]]:
    schema_hint = json.dumps(ParsedJD.model_json_schema(), ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": (
                "You are a precise German tech job-posting parser and eligibility triager. "
                "Return ONLY valid JSON matching the exact Pydantic schema below. "
                "Never infer a contact person's gender from a first name; set stated_salutation "
                "to 'unknown' unless 'Herr' or 'Frau' is explicitly written.\n"
                f"Schema:\n{schema_hint}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Candidate summary: city={profile.city}, german={profile.german_level}, "
                f"english={profile.english_level}, permit={profile.permit_type}, "
                f"hours={profile.available_hours_per_week}.\n\n"
                f"Job Posting:\n{jd_text[:3500]}"
            ),
        },
    ]


def build_letter_messages(jd_text: str, profile: CandidateProfile) -> list[dict[str, str]]:
    profile_json = profile.model_dump_json(indent=2)
    return [
        {
            "role": "system",
            "content": (
                "You write concise, formal, understated German job application cover letters "
                "(Anschreiben) — or formal English cover letters with German structure if the job "
                "posting is in English. STRICT RULES: 250-400 words, one page, zero invented "
                "skills or metrics, capitalize Sie/Ihnen/Ihr in German, avoid clichés like "
                "'Hiermit bewerbe ich mich' or 'leidenschaftlich'."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Candidate Profile (ONLY use facts listed here):\n{profile_json}\n\n"
                f"Job Posting:\n{jd_text[:3500]}\n\n"
                "Write the cover letter body now."
            ),
        },
    ]


def render_results_markdown(summaries: list[ModelSummary]) -> str:
    header = (
        "| Model | Prompts | Call-1 JSON 1st-Try | Avg tok/s | Peak Mem (GB) | "
        "Avg Words | LT Errors/100w | Blind Naturalness (1-5) | Kaggle LoRA->GGUF Smoke |"
    )
    lines = [
        "# Week-0 Model Bake-Off Results",
        "",
        "Inputs: up to 10 real JDs x 3 starter personas = 30 prompts per model.",
        "",
        header,
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in summaries:
        lt_str = (
            f"{s.avg_lt_errors_per_100w:.2f}"
            if s.avg_lt_errors_per_100w is not None
            else "n/a"
        )
        lines.append(
            f"| `{s.model}` | {s.prompts_run} | {s.json_first_try_rate:.1f}% | "
            f"{s.avg_tps:.1f} | {s.peak_ram_gb:.2f} | {s.avg_word_count:.0f} | "
            f"{lt_str} | _fill after blind rating_ | _TBD_ |"
        )
    lines.append("")
    return "\n".join(lines)


def run_bakeoff(
    *,
    models: list[str],
    jd_paths: list[Path],
    personas_path: Path = DEFAULT_PERSONAS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
    lt_url: str | None = None,
    max_jds: int = 10,
    seed: int = 42,
) -> list[ModelSummary]:
    personas = load_personas(personas_path)
    jds = load_jds(jd_paths, max_jds=max_jds)
    if not jds:
        raise FileNotFoundError(
            "No JD records found. Run `data_pipeline.ba_collector` / `arbeitnow_collector` first."
        )

    pairs = [(jd, persona) for jd in jds for persona in personas]
    summaries: list[ModelSummary] = []
    blind_entries: list[dict[str, Any]] = []

    for model_idx, model_name in enumerate(models, start=1):
        print(
            f"\n=== [{model_idx}/{len(models)}] Benchmarking {model_name} "
            f"({len(pairs)} prompts) ===",
            flush=True,
        )
        client = LLMClient(
            LLMConfig(base_url=base_url, api_key=api_key, model=model_name, enable_thinking=False)
        )
        json_ok = 0
        tps_values: list[float] = []
        word_counts: list[int] = []
        lt_scores: list[float] = []
        peak_gb = 0.0

        for idx, (jd, persona) in enumerate(pairs):
            title = jd.get("title", "")
            company = jd.get("company", "")
            desc = jd.get("description", "")
            jd_text = f"{title} — {company}\n\n{desc}"

            # 1. Call-1 JSON first-try test (retries=0)
            json_status = "FAIL"
            json_err_short = ""
            try:
                _, json_resp, first_ok = client.complete_json(
                    build_triage_messages(jd_text, persona),
                    ParsedJD,
                    temperature=0.0,
                    retries=0,
                )
                if first_ok:
                    json_ok += 1
                    json_status = "OK"
                if json_resp.tokens_per_sec > 0:
                    tps_values.append(json_resp.tokens_per_sec)
            except Exception as exc:
                json_err_short = f" ({str(exc).splitlines()[0][:60]})"

            # 2. Cover letter generation test
            letter_resp = client.complete(
                build_letter_messages(jd_text, persona),
                temperature=0.3,
                max_tokens=900,
                enable_thinking=False,
            )
            if letter_resp.tokens_per_sec > 0:
                tps_values.append(letter_resp.tokens_per_sec)

            peak_gb = max(peak_gb, query_ollama_vram_gb())
            wc = len(letter_resp.content.split())
            word_counts.append(wc)

            lt_err = check_languagetool_errors_per_100w(letter_resp.content, lt_url=lt_url)
            if lt_err is not None:
                lt_scores.append(lt_err)

            print(
                f"  [{idx + 1:02d}/{len(pairs)}] {persona.profile_id} x {title[:32]!r} | "
                f"JSON={json_status}{json_err_short} | {letter_resp.tokens_per_sec:.1f} tok/s | "
                f"{wc}w | mem={peak_gb:.2f}GB",
                flush=True,
            )

            blind_entries.append(
                {
                    "pair_index": idx,
                    "jd_title": jd.get("title", ""),
                    "persona_id": persona.profile_id,
                    "model": model_name,
                    "letter": letter_resp.content,
                    "word_count": wc,
                    "lt_errors_per_100w": lt_err,
                }
            )

        summaries.append(
            ModelSummary(
                model=model_name,
                prompts_run=len(pairs),
                json_first_try_rate=round((json_ok / len(pairs)) * 100.0, 1),
                avg_tps=round(sum(tps_values) / len(tps_values), 2) if tps_values else 0.0,
                peak_ram_gb=peak_gb,
                avg_word_count=(
                    round(sum(word_counts) / len(word_counts), 1) if word_counts else 0.0
                ),
                avg_lt_errors_per_100w=(
                    round(sum(lt_scores) / len(lt_scores), 2) if lt_scores else None
                ),
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rng.shuffle(blind_entries)

    blind_packet = []
    blind_key = []
    for blind_id, entry in enumerate(blind_entries, start=1):
        blind_packet.append(
            {
                "blind_id": f"B{blind_id:03d}",
                "jd_title": entry["jd_title"],
                "persona_id": entry["persona_id"],
                "letter": entry["letter"],
                "naturalness_1_to_5": None,
            }
        )
        blind_key.append({"blind_id": f"B{blind_id:03d}", "model": entry["model"]})

    (out_dir / "blind_packet.json").write_text(
        json.dumps(blind_packet, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "blind_key.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps([asdict(s) for s in summaries], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "results.md").write_text(render_results_markdown(summaries), encoding="utf-8")
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Week-0 30-prompt model bake-off")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3.5:9b", "qwen3.5:4b", "gemma4:e4b", "ministral-3:8b"],
    )
    parser.add_argument(
        "--jds",
        nargs="+",
        type=Path,
        default=[
            Path("data/raw/week0_sample/ba.jsonl"),
            Path("data/raw/week0_sample/arbeitnow.jsonl"),
        ],
    )
    parser.add_argument("--max-jds", type=int, default=10)
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--lt-url", default=None, help="Optional LanguageTool /v2/check URL")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    summaries = run_bakeoff(
        models=args.models,
        jd_paths=args.jds,
        out_dir=args.out_dir,
        base_url=args.base_url,
        api_key=args.api_key,
        lt_url=args.lt_url,
        max_jds=args.max_jds,
    )
    print(render_results_markdown(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
