"""Delete raw scraped third-party job postings after TDM extraction (§44b Abs. 2 S. 2 UrhG)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

RAW_DATA_ROOT = Path("data/raw")


def purge_raw_directory(target: Path = RAW_DATA_ROOT, *, dry_run: bool = False) -> list[Path]:
    """Delete files under `data/raw/` only; refuses paths outside `data/raw` for safety."""
    resolved_root = RAW_DATA_ROOT.resolve()
    resolved_target = target.resolve()
    if resolved_target != resolved_root and resolved_root not in resolved_target.parents:
        raise ValueError(f"Refusing to purge path outside {RAW_DATA_ROOT}: {target}")

    if not target.exists():
        return []

    removed: list[Path] = []
    for item in sorted(target.rglob("*"), reverse=True):
        if item.is_file():
            removed.append(item)
            if not dry_run:
                item.unlink()
        elif item.is_dir() and not dry_run:
            shutil.rmtree(item, ignore_errors=True)

    if target.is_dir() and target != RAW_DATA_ROOT and not dry_run:
        shutil.rmtree(target, ignore_errors=True)

    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Purge raw scraped job postings per §44b Abs. 2 S. 2 UrhG"
    )
    parser.add_argument("--path", type=Path, default=RAW_DATA_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    removed = purge_raw_directory(args.path, dry_run=args.dry_run)
    verb = "Would remove" if args.dry_run else "Purged"
    print(f"{verb} {len(removed)} raw file(s) under {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
