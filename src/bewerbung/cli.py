"""CLI entry point for Bewerbungshelfer (expanded in Week 2)."""

from __future__ import annotations

import argparse
import sys

from bewerbung import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bewerbungshelfer",
        description="Open-source German tech job-application assistant",
    )
    parser.add_argument("--version", action="version", version=f"bewerbungshelfer {__version__}")
    parser.parse_args(argv)
    print(
        f"bewerbungshelfer {__version__} — Week 0 scaffold ready. "
        "Run `pytest` or bake-off scripts."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
