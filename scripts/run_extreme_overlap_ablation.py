#!/usr/bin/env python3
"""Targeted ablation for the near-collinear shifted-perpendicular branch."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gme_qs._core import methodology as core  # noqa: E402
from gme_qs.detector import construct_gme_qs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcal", type=int, default=2000)
    parser.add_argument("--meval", type=int, default=10000)
    parser.add_argument("--mpfa", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=5000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results"
        / "generated"
        / "ablation"
        / "targeted_extreme_overlap_ablation.csv",
    )
    args = parser.parse_args()

    job_index = 11  # overlap = 0.012 in the locked scenario list
    sweep, value, scenario_kwargs, evaluation_jnr = core.jobs()[job_index]
    seed = 202607 + (job_index + 1) * 1000
    scenario = core.r3.make_scenario(seed=seed, **scenario_kwargs)
    methods, _, _ = construct_gme_qs(scenario, seed)

    variants = {
        "With shifted-perpendicular branch": methods["Geometry-Shift-QC"],
        "Without shifted-perpendicular branch": methods["Geometry-Bridge-QC"],
    }
    names = list(variants)
    thresholds = core.calibrate(
        scenario,
        variants,
        names,
        args.mcal,
        seed,
        robust=True,
        chunk=args.chunk,
    )
    detection_probability, false_alarm_probability = core.evaluate(
        scenario,
        variants,
        names,
        thresholds,
        args.meval,
        args.mpfa,
        seed,
        evaluation_jnr,
        chunk=args.chunk,
    )
    rows = [
        {
            "Variant": name,
            "Branch": (
                "Geometry-Shift-QC"
                if name.startswith("With ")
                else "Geometry-Bridge-QC"
            ),
            "Pd": detection_probability[name],
            "MaxPfa": false_alarm_probability[name],
        }
        for name in names
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
