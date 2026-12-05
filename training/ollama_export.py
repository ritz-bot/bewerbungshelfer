"""Generate Ollama Modelfiles for distilled Qwen3.5-4B GGUF weights and run local import checks."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path


def render_qwen35_modelfile(
    gguf_filename: str,
    *,
    temperature: float = 0.3,
    num_ctx: int = 4096,
) -> str:
    """Render the canonical Qwen3.5 ChatML Ollama Modelfile with thinking pre-closed.

    Matches the verified Week-0 Kaggle smoke test and runtime `reasoning_effort="none"` format.
    """
    return (
        f"FROM ./{gguf_filename}\n"
        'TEMPLATE """{{- if .System }}<|im_start|>system\n'
        "{{ .System }}<|im_end|>\n"
        "{{- end }}{{- range .Messages }}<|im_start|>{{ .Role }}\n"
        "{{ .Content }}<|im_end|>\n"
        "{{- end }}<|im_start|>assistant\n"
        "<think>\n"
        "\n"
        "</think>\n"
        "\n"
        '"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
    )


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 digest for large GGUF artifacts."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class OllamaBundle:
    gguf_path: Path
    modelfile_path: Path
    model_name: str
    size_gb: float
    sha256: str
    create_command: list[str]


def prepare_ollama_bundle(
    gguf_path: Path,
    *,
    model_name: str = "bewerbungshelfer-4b",
    temperature: float = 0.3,
    num_ctx: int = 4096,
) -> OllamaBundle:
    """Validate local GGUF file, write matching ChatML Modelfile, and return import command."""
    resolved = gguf_path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    if resolved.suffix.lower() != ".gguf":
        raise ValueError(f"Expected a .gguf file, got: {gguf_path.name}")

    modelfile_path = resolved.parent / "Modelfile"
    modelfile_text = render_qwen35_modelfile(
        resolved.name,
        temperature=temperature,
        num_ctx=num_ctx,
    )
    modelfile_path.write_text(modelfile_text, encoding="utf-8")

    size_gb = round(resolved.stat().st_size / (1024**3), 3)
    digest = sha256_file(resolved)
    cmd = ["ollama", "create", model_name, "-f", str(modelfile_path)]
    return OllamaBundle(
        gguf_path=resolved,
        modelfile_path=modelfile_path,
        model_name=model_name,
        size_gb=size_gb,
        sha256=digest,
        create_command=cmd,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package a distilled Qwen3.5-4B GGUF with ChatML Modelfile for local Ollama."
    )
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="bewerbungshelfer-4b")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument(
        "--run-create",
        action="store_true",
        help="Execute `ollama create` immediately after writing the Modelfile.",
    )
    args = parser.parse_args(argv)

    bundle = prepare_ollama_bundle(
        args.gguf,
        model_name=args.model_name,
        temperature=args.temperature,
        num_ctx=args.num_ctx,
    )
    print(f"GGUF verified: {bundle.gguf_path} ({bundle.size_gb:.3f} GB)")
    print(f"SHA-256:       {bundle.sha256}")
    print(f"Modelfile:     {bundle.modelfile_path}")
    print(f"Import cmd:    {' '.join(bundle.create_command)}")
    print(
        f"Eval cmd:      .venv/bin/python -m eval.auto_metrics --systems pipeline_4b "
        f"--small-model {bundle.model_name} --out-dir eval/runs/v1.0 --limit 100"
    )

    if args.run_create:
        subprocess.run(bundle.create_command, check=True, cwd=str(bundle.gguf_path.parent))
        print(f"Created local Ollama model '{bundle.model_name}' cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
