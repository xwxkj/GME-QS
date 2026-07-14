#!/usr/bin/env python3
"""Verify manuscript-facing numbers, algorithm names, and figure provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "ScenarioPoints": 20,
    "PositiveMargins": 17,
    "MeanPd": 0.60573,
    "WorstPfa": 0.0144,
    "MeanMargin": 0.10329,
    "MinMargin": -0.0154,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def close(a: float, b: float, tolerance: float = 5e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)


def compare_csv(
    reference: Path, generated: Path, tolerance: float = 1e-12
) -> list[str]:
    """Return human-readable differences between two reproducibility CSVs."""
    if not generated.exists():
        return [f"Missing generated result: {generated}"]
    left = pd.read_csv(reference)
    right = pd.read_csv(generated)
    if list(left.columns) != list(right.columns):
        return [
            f"Column mismatch for {reference.name}: "
            f"{list(left.columns)} != {list(right.columns)}"
        ]
    if left.shape != right.shape:
        return [f"Shape mismatch for {reference.name}: {left.shape} != {right.shape}"]

    differences: list[str] = []
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]):
            a = left[column].astype(float)
            b = right[column].astype(float)
            mismatch = ~((a - b).abs() <= tolerance) & ~(a.isna() & b.isna())
            if bool(mismatch.any()):
                differences.append(
                    f"Numeric mismatch in {reference.name}:{column}; "
                    f"max abs diff={(a - b).abs().max()}"
                )
        else:
            a = left[column].fillna("").astype(str)
            b = right[column].fillna("").astype(str)
            if not a.equals(b):
                differences.append(f"Text mismatch in {reference.name}:{column}")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument(
        "--compare-generated",
        action="store_true",
        help=(
            "compare a fresh terminal run under results/generated with "
            "locked manuscript CSVs"
        ),
    )
    args = parser.parse_args()

    summary_path = args.results / "evaluation" / "gme_qs_summary.csv"
    eval_path = args.results / "evaluation" / "gme_qs_vs_external.csv"
    ablation_path = args.results / "ablation" / "gme_qs_ablation_summary.csv"
    targeted_path = args.results / "ablation" / "targeted_extreme_overlap_ablation.csv"
    for path in (summary_path, eval_path, ablation_path, targeted_path):
        if not path.exists():
            raise SystemExit(f"Missing required file: {path}")

    summary = pd.read_csv(summary_path).iloc[0]
    errors: list[str] = []
    for key, expected in EXPECTED.items():
        actual = summary[key]
        if isinstance(expected, int):
            if int(actual) != expected:
                errors.append(f"{key}: expected {expected}, got {actual}")
        elif not close(actual, expected):
            errors.append(f"{key}: expected {expected}, got {actual}")

    evaluation = pd.read_csv(eval_path)
    if set(evaluation["Method"]) != {"Proposed GME-QS"}:
        errors.append("Evaluation method name is not consistently 'Proposed GME-QS'.")
    stale_tokens = ("SAGE-BOSS", "v2F", "Round 8", "ME-SAGE-QS")
    text_blob = evaluation.to_csv(index=False) + pd.read_csv(ablation_path).to_csv(
        index=False
    )
    for token in stale_tokens:
        if token in text_blob:
            errors.append(f"Stale development name found in results: {token}")

    figure_paths = sorted(args.figures.glob("fig[1-6]_*.png"))
    if len(figure_paths) != 6:
        errors.append(f"Expected 6 PNG figures, found {len(figure_paths)}")

    # Verify immutable release artifacts. Regenerated figures are written to
    # subdirectories and therefore do not alter these locked files.
    manifest_path = ROOT / "release_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for relative, expected_hash in manifest.get("files", {}).items():
            path = ROOT / relative
            if not path.exists():
                errors.append(f"Missing manifest file: {relative}")
            elif sha256(path) != expected_hash:
                errors.append(f"Hash mismatch for locked artifact: {relative}")

    if args.compare_generated:
        pairs = [
            (
                args.results / "evaluation" / "gme_qs_all_results.csv",
                args.results / "generated" / "evaluation" / "gme_qs_all_results.csv",
            ),
            (
                args.results / "evaluation" / "gme_qs_summary.csv",
                args.results / "generated" / "evaluation" / "gme_qs_summary.csv",
            ),
            (
                args.results / "evaluation" / "gme_qs_vs_external.csv",
                args.results / "generated" / "evaluation" / "gme_qs_vs_external.csv",
            ),
            (
                args.results / "ablation" / "gme_qs_ablation_all.csv",
                args.results / "generated" / "ablation" / "gme_qs_ablation_all.csv",
            ),
            (
                args.results / "ablation" / "gme_qs_ablation_by_sweep.csv",
                args.results
                / "generated"
                / "ablation"
                / "gme_qs_ablation_by_sweep.csv",
            ),
            (
                args.results / "ablation" / "gme_qs_ablation_summary.csv",
                args.results / "generated" / "ablation" / "gme_qs_ablation_summary.csv",
            ),
            (
                args.results / "ablation" / "targeted_extreme_overlap_ablation.csv",
                args.results
                / "generated"
                / "ablation"
                / "targeted_extreme_overlap_ablation.csv",
            ),
        ]
        for reference, generated in pairs:
            errors.extend(compare_csv(reference, generated))

    report = {
        "status": "PASS" if not errors else "FAIL",
        "summary": {key: float(summary[key]) for key in EXPECTED},
        "files": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                summary_path,
                eval_path,
                ablation_path,
                targeted_path,
                *figure_paths,
            ]
        },
        "errors": errors,
    }
    output = ROOT / "results" / "release_verification.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
