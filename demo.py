"""Run an end-to-end PCB alignment and defect detection demo on the bundled sample."""

from __future__ import annotations

import sys
from pathlib import Path

import detect_aligned

ROOT = Path(__file__).resolve().parent


def main() -> int:
    """Execute rotated-PCB defect detection on the bundled Missing_hole sample."""
    default_args = [
        "--data-root",
        str(ROOT / "examples" / "demo_data"),
        "--output-root",
        str(ROOT / "output" / "demo"),
    ]
    sys.argv = [sys.argv[0], *default_args, *sys.argv[1:]]
    return detect_aligned.main()


if __name__ == "__main__":
    raise SystemExit(main())
