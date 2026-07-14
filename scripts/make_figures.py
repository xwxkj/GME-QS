#!/usr/bin/env python3
"""Regenerate all manuscript figures from terminal-produced CSV results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gme_qs.plotting import generate_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    paths = generate_all(args.results, args.output)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
