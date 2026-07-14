#!/usr/bin/env python3
"""Run the complete GME-QS reproduction workflow with resumable jobs."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def call(arguments: list[str]) -> None:
    subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small functional test")
    parser.add_argument(
        "--development", action="store_true", help="moderate-count development run"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="resume without rerunning completed jobs",
    )
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument("--ablation-only", action="store_true")
    args = parser.parse_args()

    mode: list[str] = []
    if args.quick:
        mode = ["--quick"]
    elif args.development:
        mode = ["--development"]

    jobs = range(20)
    evaluation_dir = ROOT / "results" / "generated" / "evaluation"
    ablation_dir = ROOT / "results" / "generated" / "ablation"

    if not args.ablation_only:
        for job in jobs:
            output = evaluation_dir / f"job_{job:02d}.csv"
            if args.skip_existing and output.exists():
                print(f"[evaluation {job:02d}] skip existing")
                continue
            print(f"[evaluation {job:02d}/19]")
            call(["scripts/run_evaluation.py", "--job", str(job), *mode])
        call(["scripts/run_evaluation.py", "--combine"])

    if not args.evaluation_only:
        for job in jobs:
            output = ablation_dir / f"job_{job:02d}.csv"
            if args.skip_existing and output.exists():
                print(f"[ablation {job:02d}] skip existing")
                continue
            print(f"[ablation {job:02d}/19]")
            call(["scripts/run_ablation.py", "--job", str(job), *mode])
        call(["scripts/run_ablation.py", "--combine"])

    # Publication figures use whichever completed results were requested.
    if (evaluation_dir / "gme_qs_vs_external.csv").exists() and (
        ablation_dir / "gme_qs_ablation_summary.csv"
    ).exists():
        generated_root = ROOT / "results" / "generated"
        call(
            [
                "scripts/make_figures.py",
                "--results",
                str(generated_root),
                "--output",
                str(ROOT / "figures" / "generated"),
            ]
        )


if __name__ == "__main__":
    main()
