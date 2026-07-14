#!/usr/bin/env python3
"""Run the 20-regime GME-QS evaluation, one resumable job at a time."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gme_qs.experiments import (  # noqa: E402
    DEVELOPMENT_CONFIG,
    OFFICIAL_CONFIG,
    QUICK_CONFIG,
    MonteCarloConfig,
    combine_evaluation_jobs,
    run_evaluation_job,
    scenario_jobs,
)


def parse_config(args: argparse.Namespace) -> MonteCarloConfig:
    if args.quick:
        base = QUICK_CONFIG
    elif args.development:
        base = DEVELOPMENT_CONFIG
    else:
        base = OFFICIAL_CONFIG
    return MonteCarloConfig(
        args.mcal or base.calibration_trials,
        args.meval or base.detection_trials,
        args.mpfa or base.false_alarm_trials,
        args.chunk or base.chunk_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=int)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--mcal", type=int)
    parser.add_argument("--meval", type=int)
    parser.add_argument("--mpfa", type=int)
    parser.add_argument("--chunk", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "generated" / "evaluation"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.combine:
        summary = combine_evaluation_jobs(args.output.glob("job_*.csv"), args.output)
        print(summary.to_string(index=False))
        return
    if args.job is None:
        raise SystemExit("--job is required unless --combine is used")
    if not 0 <= args.job < len(scenario_jobs()):
        raise SystemExit(f"--job must be in [0, {len(scenario_jobs()) - 1}]")

    config = parse_config(args)
    frame = run_evaluation_job(args.job, config)
    path = args.output / f"job_{args.job:02d}.csv"
    frame.to_csv(path, index=False)
    proposed = frame[frame["Method"] == "Proposed GME-QS"].iloc[0]
    print(
        json.dumps(
            {
                "job": args.job,
                "scenario": proposed["Scenario"],
                "Pd": proposed["Pd"],
                "WorstPfa": proposed["WorstPfa"],
                "selected_branch": proposed["SelectedBranch"],
                "output": str(path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
